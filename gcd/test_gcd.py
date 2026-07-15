"""
test_gcd.py — Unit tests for the plate grammar DFA and the
grammar-constrained CTC decoder.

Run:  python -m gcd.test_gcd     (from the repo root)
"""
import numpy as np

from .plate_dfa import PlateDFA, GrammarConfig
from .ctc_decoder import ctc_gcd_beam_search, ctc_greedy

CHARSET = ["-"] + list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")  # 0 = blank
BLANK = 0


# ----------------------------------------------------------------------
# DFA acceptance
# ----------------------------------------------------------------------

def test_dfa_accepts():
    dfa = PlateDFA()
    positives = [
        "DL8CBA4316",    # 1-digit district, 3-letter series
        "HR10U2288",     # 1-letter series
        "KA51N0099",     # zero-padded number
        "DL11CF6690",
        "KL01AU585",     # leading-zero district, 3-digit number
        "UP81CZ693",
        "22BH1234AB",    # Bharat series
        "21BH5678A",     # Bharat, 1 suffix letter
    ]
    for p in positives:
        assert dfa.accepts(p), f"should accept {p}"

    negatives = [
        "XX12AB1234",    # invalid state code
        "DL0AB1234",     # district value 0
        "DL00AB1234",    # district value 00
        "DLAB1234",      # missing district
        "DL12ABCD1234",  # 4-letter series
        "DL12AB12345",   # 5-digit number
        "DL12AB0000",    # zero number
        "DL12AB",        # no number
        "D1AB1234",      # digit inside state code
        "22BH123AB",     # BH with 3-digit number
        "22BX1234AB",    # BH marker wrong
    ]
    for p in negatives:
        assert not dfa.accepts(p), f"should reject {p}"
    print("ok  test_dfa_accepts")


def test_strict_modern_mode():
    dfa = PlateDFA(GrammarConfig(strict_modern=True))
    # modern standard plates: valid state code + 4-digit number tail
    for p in ["MH12AB3456", "DL8CY8698", "HR71M0029", "TG07AB1234",
              "DN9A1234", "PB91Q4963"]:
        assert dfa.accepts(p), f"strict should accept {p}"
    # violations of the hard constraints
    for p in ["UP81CZ693",     # 3-digit number (last 4 not all digits)
              "KL01AU585",     # 3-digit number (legacy format)
              "22BH1234AB",    # BH series ends in letters
              "XX12AB1234",    # invalid state code
              "DL12AB123"]:    # 3-digit number
        assert not dfa.accepts(p), f"strict should reject {p}"
    # non-strict default still accepts the legacy formats
    loose = PlateDFA()
    assert loose.accepts("KL01AU585") and loose.accepts("22BH1234AB")
    print("ok  test_strict_modern_mode")


def test_rto_soft_prior():
    cfg = GrammarConfig()
    dfa = PlateDFA(cfg)
    ok16, w16 = dfa.score("DL16AB1234")   # DL districts go up to 16
    ok17, w17 = dfa.score("DL17AB1234")   # outside known range -> soft penalty
    assert ok16 and ok17, "both must remain decodable (soft prior, not filter)"
    assert abs((w16 - w17) - (-cfg.w_rto_invalid)) < 1e-9
    print("ok  test_rto_soft_prior")


# ----------------------------------------------------------------------
# CTC decoding
# ----------------------------------------------------------------------

def _synthetic_posteriors(target: str, swaps: dict) -> np.ndarray:
    """
    Build a [T, C] log-posterior grid that peaks on `target`
    (blank-separated), with per-position ambiguity injected via `swaps`:
    swaps[i] = (wrong_char, p_wrong) puts p_wrong on wrong_char and
    (0.98 - p_wrong) on the true char at target position i.
    """
    T = 2 * len(target) + 1
    C = len(CHARSET)
    probs = np.full((T, C), 1e-4)
    for t in range(T):
        if t % 2 == 0:
            probs[t, BLANK] = 0.98
        else:
            i = t // 2
            true_idx = CHARSET.index(target[i])
            if i in swaps:
                wrong_ch, p_wrong = swaps[i]
                probs[t, CHARSET.index(wrong_ch)] = p_wrong
                probs[t, true_idx] = 0.98 - p_wrong
            else:
                probs[t, true_idx] = 0.98
        probs[t] /= probs[t].sum()
    return np.log(probs)


def test_constrained_beats_greedy_on_class_error():
    """'8' vs 'B' in a series (letter) slot: greedy commits the digit and the
    string repair baseline must guess; the constrained decoder cannot leave
    the grammar, so it recovers the letter from the posterior directly."""
    target = "DL8CBA4316"
    lp = _synthetic_posteriors(target, swaps={4: ("8", 0.55)})  # 'B' -> '8'

    greedy = ctc_greedy(lp, CHARSET, BLANK)
    assert greedy == "DL8C8A4316", f"greedy produced {greedy}"

    dfa = PlateDFA()
    hyps = ctc_gcd_beam_search(lp, CHARSET, BLANK, dfa=dfa, lambda_g=1.0)
    assert hyps and hyps[0].text == target, f"GCD top-1 = {hyps[0].text if hyps else None}"
    assert all(dfa.accepts(h.text) for h in hyps)
    print(f"ok  test_constrained_beats_greedy_on_class_error "
          f"(greedy={greedy} -> gcd={hyps[0].text})")


def test_weighted_prior_breaks_in_grammar_tie():
    """District '17' vs '16' for DL (known range <= 16): both are in-grammar,
    so only the *weighted* RTO prior can flip the small acoustic preference
    for the wrong digit. This is the case hard format checking cannot fix."""
    target = "DL16AB1234"
    lp = _synthetic_posteriors(target, swaps={3: ("7", 0.51)})  # '6' -> '7'

    dfa = PlateDFA()
    unweighted = ctc_gcd_beam_search(lp, CHARSET, BLANK, dfa=dfa, lambda_g=0.0)
    weighted = ctc_gcd_beam_search(lp, CHARSET, BLANK, dfa=dfa, lambda_g=1.0)

    assert unweighted[0].text == "DL17AB1234", unweighted[0].text
    assert weighted[0].text == "DL16AB1234", weighted[0].text
    print(f"ok  test_weighted_prior_breaks_in_grammar_tie "
          f"(lam=0: {unweighted[0].text} -> lam=1: {weighted[0].text})")


def test_nbest_are_all_grammatical():
    target = "HR26DK8337"
    lp = _synthetic_posteriors(target, swaps={5: ("0", 0.5), 8: ("B", 0.4)})
    dfa = PlateDFA()
    hyps = ctc_gcd_beam_search(lp, CHARSET, BLANK, dfa=dfa, nbest=8)
    assert len(hyps) >= 2
    for h in hyps:
        assert dfa.accepts(h.text), h.text
    assert hyps[0].text == target
    print(f"ok  test_nbest_are_all_grammatical (top={hyps[0].text}, n={len(hyps)})")


if __name__ == "__main__":
    test_dfa_accepts()
    test_strict_modern_mode()
    test_rto_soft_prior()
    test_constrained_beats_greedy_on_class_error()
    test_weighted_prior_breaks_in_grammar_tie()
    test_nbest_are_all_grammatical()
    print("\nAll GCD tests passed.")
