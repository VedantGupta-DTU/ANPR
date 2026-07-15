"""
parseq_gcd.py — Grammar-constrained autoregressive beam decoding for PARSeq.

Implements the AR instantiation of GCLD: PARSeq's forward-AR decoding is
driven step by step with the plate-grammar DFA tracked per beam; next-token
logits are masked to the DFA-admissible characters (EOS only in accepting
states) and shallow-fused with the grammar arc weights:

    score(y) = log P(y | x_1..x_V) + lambda_g * w_G(y)

TTA fusion happens *inside* the decoder: the V preprocessing variants of a
crop are encoded once, and at every step the per-variant next-token
log-posteriors are averaged before masking — the principled replacement for
post-hoc string voting.

Beams share a common length until they emit EOS, so all live beams (x all
variants) are decoded as one batch per step.
"""
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcd.plate_dfa import PlateDFA, GrammarConfig  # noqa: E402

MAX_PLATE_LEN = 11  # standard series max (2+2+3+4); BH is 10


@dataclass
class GCDHypothesis:
    text: str
    score: float
    am_score: float
    g_score: float


class _Beam:
    __slots__ = ("ids", "state", "am", "g")

    def __init__(self, ids, state, am, g):
        self.ids = ids      # token ids incl. leading BOS
        self.state = state  # DFA state (None = unconstrained)
        self.am = am        # sum of log P
        self.g = g          # sum of grammar arc weights


class GCDParseq:
    def __init__(self, arch: str = "parseq_tiny", ckpt: str = None,
                 device: str = None, grammar: GrammarConfig = None,
                 lambda_g: float = 1.0, beam_width: int = 8,
                 length_norm: bool = True):
        # length_norm: rank finished hypotheses by per-character score.
        # AR joint probabilities shrink with sequence length, so unnormalised
        # ranking systematically prefers truncated (but grammatical) strings —
        # e.g. 'DL3CB0497' over the correct 'DL3CBQ4973'. Normalising by |y|
        # compares average per-character confidence instead.
        self.length_norm = length_norm
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.system = torch.hub.load("baudm/parseq", arch, pretrained=True,
                                     trust_repo=True)
        if ckpt:
            state = torch.load(ckpt, map_location="cpu")
            self.system.load_state_dict(state["state_dict"])
        self.system = self.system.to(self.device).eval()
        self.model = self.system.model
        self.tok = self.system.tokenizer
        self.lambda_g = lambda_g
        self.beam_width = beam_width
        self.dfa = PlateDFA(grammar or GrammarConfig())

        # DFA works on uppercase; PARSeq charset is lowercase.
        self.char_to_id = {c.upper(): self.tok._stoi[c]
                           for c in self.tok._itos
                           if len(c) == 1 and c.isalnum()}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.eos_id = self.tok.eos_id
        self.bos_id = self.tok.bos_id

        self.tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _next_logprobs(self, beams: List[_Beam], memory: torch.Tensor,
                       step: int, masks) -> torch.Tensor:
        """Average next-token log-probs over variants. Returns [B, C]."""
        B, V = len(beams), memory.shape[0]
        tgt_mask, query_mask, pos_queries = masks
        j = step + 1
        ctx = torch.tensor([b.ids for b in beams], dtype=torch.long,
                           device=self.device)                       # [B, j]
        ctx = ctx.repeat_interleave(V, dim=0)                        # [B*V, j]
        mem = memory.repeat(B, 1, 1)                                 # [B*V, S, D]
        out = self.model.decode(ctx, mem, tgt_mask[:j, :j],
                                tgt_query=pos_queries[:, step:j].expand(B * V, -1, -1),
                                tgt_query_mask=query_mask[step:j, :j])
        logits = self.model.head(out)[:, 0, :]                       # [B*V, C]
        logp = torch.log_softmax(logits.float(), dim=-1)
        return logp.view(B, V, -1).mean(dim=1)                       # [B, C]

    @torch.no_grad()
    def read(self, variants: List[Image.Image], nbest: int = 5,
             constrained: bool = True) -> List[GCDHypothesis]:
        """Decode one plate crop given its TTA variants (>=1 image)."""
        x = torch.stack([self.tf(v.convert("RGB")) for v in variants]).to(self.device)
        memory = self.model.encode(x)                                # [V, S, D]

        num_steps = MAX_PLATE_LEN + 1
        tgt_mask = torch.triu(
            torch.ones((num_steps, num_steps), dtype=torch.bool,
                       device=self.device), 1)
        query_mask = tgt_mask
        pos_queries = self.model.pos_queries[:, :num_steps]
        masks = (tgt_mask, query_mask, pos_queries)

        start_state = self.dfa.start() if constrained else None
        beams = [_Beam([self.bos_id], start_state, 0.0, 0.0)]
        finished: List[GCDHypothesis] = []

        for step in range(num_steps):
            if not beams:
                break
            logp = self._next_logprobs(beams, memory, step, masks)

            candidates = []
            for bi, b in enumerate(beams):
                if constrained:
                    allowed = self.dfa.allowed(b.state)
                    for ch, (st, w) in allowed.items():
                        tid = self.char_to_id.get(ch)
                        if tid is None:
                            continue
                        candidates.append((
                            b.am + float(logp[bi, tid]), b.g + w,
                            b.ids + [tid], st, False))
                    fw = self.dfa.final_weight(b.state)
                    if fw is not None:
                        candidates.append((
                            b.am + float(logp[bi, self.eos_id]), b.g + fw,
                            b.ids, None, True))
                else:
                    top = torch.topk(logp[bi], k=min(self.beam_width + 1,
                                                     logp.shape[1]))
                    for val, tid in zip(top.values.tolist(),
                                        top.indices.tolist()):
                        if tid == self.eos_id:
                            candidates.append((b.am + val, 0.0, b.ids, None, True))
                        else:
                            candidates.append((b.am + val, 0.0,
                                               b.ids + [tid], None, False))

            candidates.sort(key=lambda c: c[0] + self.lambda_g * c[1],
                            reverse=True)
            new_beams = []
            for am, g, ids, st, done in candidates:
                if done:
                    text = "".join(self.id_to_char.get(i, "")
                                   for i in ids[1:])
                    finished.append(GCDHypothesis(
                        text=text, score=am + self.lambda_g * g,
                        am_score=am, g_score=g))
                elif len(new_beams) < self.beam_width:
                    new_beams.append(_Beam(ids, st, am, g))
                if len(new_beams) >= self.beam_width and len(finished) >= 3 * nbest:
                    break
            beams = new_beams

        if self.length_norm:
            key = lambda h: h.score / max(1, len(h.text))  # noqa: E731
        else:
            key = lambda h: h.score  # noqa: E731
        finished.sort(key=key, reverse=True)
        # deduplicate by text, keep best-scoring instance
        seen, out = set(), []
        for h in finished:
            if h.text not in seen:
                seen.add(h.text)
                out.append(h)
        return out[:nbest]
