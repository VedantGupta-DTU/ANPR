"""
plate_dfa.py — Weighted deterministic finite automaton of the Indian
license-plate registration grammar.

The DFA defines the weighted regular language L(G) used by all
grammar-constrained decoders (CTC prefix beam search, AR logit masking):

  Standard series:  CODE(2 letters, 38 RTO codes)
                    DISTRICT(1-2 digits, value 1-99, leading zero allowed)
                    SERIES(1-3 letters)
                    NUMBER(1-4 digits, value >= 1)
  Bharat series:    YY(2 digits) "BH" NNNN(4 digits, value >= 1) L(1-2 letters)

Arc weights are log-domain soft priors (never hard filters beyond character
class / code membership): RTO district-range prior, series/number length
priors, BH-series prior. Default weights are structural heuristics; they are
meant to be re-estimated from training-domain label statistics (pseudo-labeled
crops + public ILPD), never from the CSD-747 evaluation set.

States are plain hashable tuples; transitions are computed lazily, so the
automaton needs no materialisation.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcd.rto_data import STATE_CODES as INDIAN_STATE_CODES  # noqa: E402
from gcd.rto_data import RTO_MAX_DISTRICTS  # noqa: E402

State = Tuple
LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = set("0123456789")


def _default_serlen() -> Dict[int, float]:
    # 2-letter series dominates modern Indian plates; 1 and 3 are valid but rarer.
    return {1: -0.8, 2: 0.0, 3: -0.6}


def _default_numlen() -> Dict[int, float]:
    # 4-digit numbers dominate (often zero-padded); shorter numbers are legal.
    return {1: -1.5, 2: -1.0, 3: -0.5, 4: 0.0}


@dataclass
class GrammarConfig:
    """Log-domain weights for the soft components of the grammar."""
    w_bh: float = -4.0                 # prior penalty for the rare BH series
    w_rto_invalid: float = -2.5        # district outside known RTO range (soft)
    w_serlen: Dict[int, float] = field(default_factory=_default_serlen)
    w_numlen: Dict[int, float] = field(default_factory=_default_numlen)
    code_priors: Optional[Dict[str, float]] = None  # optional empirical log-priors
    # Hard modern-format constraints (RTO standard series):
    #   - last 4 characters must be digits (number field exactly 4 digits)
    #   - first 2 characters must be letters forming a valid state code
    #     (always enforced structurally)
    #   - 5th-last character must be a letter (follows from the above: the
    #     character before a 4-digit number is the final series letter)
    # Note: excludes legitimate legacy plates with 1-3 digit numbers
    # (e.g. KL01AU585) and the BH series (ends in letters), so this is a
    # config choice, not the default.
    strict_modern: bool = False


class PlateDFA:
    """Lazy weighted DFA over Σ = A-Z ∪ 0-9 for Indian registration plates."""

    def __init__(self, config: GrammarConfig = None):
        self.cfg = config or GrammarConfig()
        self.codes = set(INDIAN_STATE_CODES)
        self.first_letters = {c[0] for c in self.codes}
        self.rto_max = RTO_MAX_DISTRICTS

    # ------------------------------------------------------------------
    def start(self) -> State:
        return ("S0",)

    def _w_code(self, code: str) -> float:
        if self.cfg.code_priors:
            return self.cfg.code_priors.get(code, min(self.cfg.code_priors.values()))
        return 0.0

    def _w_rto(self, code: str, value: int) -> float:
        max_d = self.rto_max.get(code, 99)
        return 0.0 if 1 <= value <= max_d else self.cfg.w_rto_invalid

    # ------------------------------------------------------------------
    def step(self, state: State, ch: str) -> Optional[Tuple[State, float]]:
        """Transition on character `ch`. Returns (next_state, arc_weight) or None."""
        tag = state[0]
        is_letter = ch in LETTERS
        is_digit = ch in DIGITS
        if not (is_letter or is_digit):
            return None

        if tag == "S0":
            if is_letter and ch in self.first_letters:
                return ("S1", ch), 0.0
            if is_digit and not self.cfg.strict_modern:
                # BH series starts with digits and ends with letters —
                # incompatible with the strict last-4-digits constraint.
                return ("B1",), self.cfg.w_bh
            return None

        if tag == "S1":
            if is_letter and (state[1] + ch) in self.codes:
                code = state[1] + ch
                return ("CODE", code), self._w_code(code)
            return None

        if tag == "CODE":
            if is_digit:  # leading zero allowed; value checked before SERIES
                return ("DIST", state[1], int(ch), 1), 0.0
            return None

        if tag == "DIST":
            _, code, value, ndig = state
            if is_digit and ndig == 1:
                v2 = value * 10 + int(ch)
                if v2 >= 1:
                    return ("DIST", code, v2, 2), 0.0
                return None
            if is_letter and value >= 1:
                return ("SER", 1), self._w_rto(code, value)
            return None

        if tag == "SER":
            k = state[1]
            if is_letter and k < 3:
                return ("SER", k + 1), 0.0
            if is_digit:
                return ("NUM", 1, ch != "0"), self.cfg.w_serlen[k]
            return None

        if tag == "NUM":
            _, k, nz = state
            if is_digit and k < 4:
                return ("NUM", k + 1, nz or ch != "0"), 0.0
            return None

        # ---- Bharat (BH) series ----------------------------------------
        if tag == "B1":
            return (("B2",), 0.0) if is_digit else None
        if tag == "B2":
            return (("B3",), 0.0) if ch == "B" else None
        if tag == "B3":
            return (("B4",), 0.0) if ch == "H" else None
        if tag == "B4":
            return (("BN", 1, ch != "0"), 0.0) if is_digit else None
        if tag == "BN":
            _, k, nz = state
            if is_digit and k < 4:
                return ("BN", k + 1, nz or ch != "0"), 0.0
            if is_letter and k == 4 and nz:
                return ("BL", 1), 0.0
            return None
        if tag == "BL":
            if is_letter and state[1] == 1:
                return ("BL", 2), 0.0
            return None

        return None

    # ------------------------------------------------------------------
    def allowed(self, state: State) -> Dict[str, Tuple[State, float]]:
        """All admissible next characters with their (next_state, weight)."""
        out = {}
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            nxt = self.step(state, ch)
            if nxt is not None:
                out[ch] = nxt
        return out

    def final_weight(self, state: State) -> Optional[float]:
        """Terminal weight if `state` is accepting, else None."""
        tag = state[0]
        if tag == "NUM":
            _, k, nz = state
            if self.cfg.strict_modern and k != 4:
                # hard constraint: last 4 characters must be digits,
                # i.e. the number field is exactly 4 digits long
                return None
            return self.cfg.w_numlen[k] if nz else None
        if tag == "BL":
            return None if self.cfg.strict_modern else 0.0
        return None

    # ------------------------------------------------------------------
    def score(self, text: str) -> Tuple[bool, float]:
        """(accepted, total grammar weight) for a compact plate string."""
        state = self.start()
        total = 0.0
        for ch in text.upper().replace(" ", ""):
            nxt = self.step(state, ch)
            if nxt is None:
                return False, float("-inf")
            state, w = nxt
            total += w
        fw = self.final_weight(state)
        if fw is None:
            return False, float("-inf")
        return True, total + fw

    def accepts(self, text: str) -> bool:
        return self.score(text)[0]
