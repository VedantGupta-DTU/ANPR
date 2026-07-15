"""
ctc_decoder.py — Grammar-constrained CTC prefix beam search.

Decodes per-timestep CTC posteriors under the weighted plate grammar
(shallow fusion):

    y* = argmax_{y in L(G)}  log P(y | x) + lambda_g * w_G(y)

Compared with post-hoc string repair, the search runs *inside* L(G) with the
recognizer's full probability mass, so second-best characters at
grammar-critical positions remain recoverable.

Works with any CTC recognizer that exposes [T, C] posteriors
(PaddleOCR rec model via ONNX, EasyOCR CRNN, custom models).
Pure numpy; adds negligible latency next to network inference.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .plate_dfa import PlateDFA

NEG_INF = float("-inf")


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    return float(np.logaddexp(a, b))


@dataclass
class Hypothesis:
    text: str
    score: float        # total: acoustic + lambda_g * grammar (incl. final weight)
    am_score: float     # log P(y|x) part
    g_score: float      # grammar weight part (incl. final weight)


class _Beam:
    __slots__ = ("p_b", "p_nb", "g", "state")

    def __init__(self, p_b=NEG_INF, p_nb=NEG_INF, g=0.0, state=None):
        self.p_b = p_b      # log prob of prefix ending in blank
        self.p_nb = p_nb    # log prob of prefix ending in non-blank
        self.g = g          # accumulated grammar arc weight
        self.state = state  # DFA state (None in unconstrained mode)

    def total_am(self) -> float:
        return _logaddexp(self.p_b, self.p_nb)


def ctc_gcd_beam_search(
    log_probs: np.ndarray,
    charset: Sequence[str],
    blank: int = 0,
    dfa: Optional[PlateDFA] = None,
    lambda_g: float = 1.0,
    beam_width: int = 24,
    nbest: int = 5,
) -> List[Hypothesis]:
    """
    Args:
        log_probs: [T, C] log-posteriors (log-softmax over charset incl. blank).
        charset:   index -> character; charset[blank] is the CTC blank.
        dfa:       PlateDFA for constrained decoding; None = unconstrained.
        lambda_g:  grammar weight for shallow fusion.
        beam_width: beams kept per step.
        nbest:     hypotheses returned.

    Returns:
        Hypotheses sorted by total score, descending. In constrained mode all
        returned texts are accepted by the grammar (accepting final state).
    """
    T, C = log_probs.shape
    start_state = dfa.start() if dfa is not None else None
    beams = {"": _Beam(p_b=0.0, p_nb=NEG_INF, g=0.0, state=start_state)}

    for t in range(T):
        lp = log_probs[t]
        nxt: dict = {}

        def get(prefix: str) -> _Beam:
            b = nxt.get(prefix)
            if b is None:
                b = _Beam()
                nxt[prefix] = b
            return b

        for prefix, b in beams.items():
            total = b.total_am()

            # 1) extend with blank: prefix unchanged
            nb = get(prefix)
            nb.p_b = _logaddexp(nb.p_b, total + lp[blank])
            if nb.state is None:
                nb.state, nb.g = b.state, b.g

            # 2) repeat last character (collapses): prefix unchanged
            if prefix:
                last_idx = charset.index(prefix[-1])
                nb.p_nb = _logaddexp(nb.p_nb, b.p_nb + lp[last_idx])

            # 3) extend with a new character
            if dfa is not None:
                # only characters admissible from the current DFA state
                candidates = [
                    (charset.index(ch), ch, st, w)
                    for ch, (st, w) in dfa.allowed(b.state).items()
                    if ch in charset
                ]
            else:
                candidates = [
                    (i, charset[i], None, 0.0)
                    for i in range(C) if i != blank
                ]

            for idx, ch, st, w in candidates:
                new_prefix = prefix + ch
                if prefix and ch == prefix[-1]:
                    # same char as last: must come via a blank gap
                    contrib = b.p_b + lp[idx]
                else:
                    contrib = total + lp[idx]
                if contrib == NEG_INF:
                    continue
                e = get(new_prefix)
                e.p_nb = _logaddexp(e.p_nb, contrib)
                if e.state is None and st is not None:
                    e.state, e.g = st, b.g + w
                elif e.state is None and dfa is None:
                    e.g = 0.0

        # prune
        ranked = sorted(
            nxt.items(),
            key=lambda kv: kv[1].total_am() + lambda_g * kv[1].g,
            reverse=True,
        )
        beams = dict(ranked[:beam_width])

    # finalize: constrained mode requires accepting DFA state
    out: List[Hypothesis] = []
    for prefix, b in beams.items():
        if not prefix:
            continue
        am = b.total_am()
        if am == NEG_INF:
            continue
        if dfa is not None:
            fw = dfa.final_weight(b.state)
            if fw is None:
                continue
            g_total = b.g + fw
        else:
            g_total = 0.0
        out.append(Hypothesis(
            text=prefix,
            score=am + lambda_g * g_total,
            am_score=am,
            g_score=g_total,
        ))
    out.sort(key=lambda h: h.score, reverse=True)
    return out[:nbest]


def ctc_greedy(log_probs: np.ndarray, charset: Sequence[str], blank: int = 0) -> str:
    """Unconstrained CTC argmax decode (baseline / current-system behaviour)."""
    best = log_probs.argmax(axis=1)
    out, prev = [], -1
    for i in best:
        if i != prev and i != blank:
            out.append(charset[i])
        prev = i
    return "".join(out)


def merge_variant_nbest(
    nbest_lists: List[List[Hypothesis]],
    dfa: Optional[PlateDFA] = None,
    lambda_g: float = 1.0,
) -> List[Hypothesis]:
    """
    TTA fusion for CTC engines: merge N-best lists decoded from different
    preprocessing variants of the same crop. Identical texts sum their
    (linear-domain) acoustic evidence; grammar weight is text-intrinsic.
    """
    pool: dict = {}
    for lst in nbest_lists:
        for h in lst:
            if h.text in pool:
                prev = pool[h.text]
                am = _logaddexp(prev.am_score, h.am_score)
                pool[h.text] = Hypothesis(h.text, 0.0, am, prev.g_score)
            else:
                g = h.g_score
                if dfa is not None:
                    ok, g = dfa.score(h.text)
                    if not ok:
                        continue
                pool[h.text] = Hypothesis(h.text, 0.0, h.am_score, g)
    merged = [
        Hypothesis(h.text, h.am_score + lambda_g * h.g_score, h.am_score, h.g_score)
        for h in pool.values()
    ]
    merged.sort(key=lambda h: h.score, reverse=True)
    return merged
