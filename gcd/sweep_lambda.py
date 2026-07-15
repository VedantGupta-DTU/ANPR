"""
sweep_lambda.py — Sensitivity and prior-ablation sweep for GCLD (CTC path).

Answers the reviewer question the original paper left open ("why these
constants?") with data: exact-match on the CSD crops as a function of the
grammar weight lambda, plus ablations isolating each weighted prior:

  lambda = 0                  -> hard grammar mask only (no weights)
  lambda sweep                -> shallow-fusion strength curve
  full minus RTO prior        -> contribution of district-range knowledge
  full minus length priors    -> contribution of series/number length stats

Lattices are computed once per crop/variant and cached; only the beam search
is repeated, so the whole sweep runs in minutes.

Usage:
    python -m gcd.sweep_lambda
"""
import csv
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcd.paddle_lattice import PaddleRecLattice, GCD_CHARSET   # noqa: E402
from gcd.plate_dfa import PlateDFA, GrammarConfig              # noqa: E402
from gcd.ctc_decoder import ctc_gcd_beam_search, merge_variant_nbest  # noqa: E402
from gcd.eval_paddle_gcd import enhance_variants_bgr, crop_lattice    # noqa: E402

GT_CSV = "ANPR DATASET - Sheet1 (1).csv"
CROPS = "gcd/eval_crops"
PAD = 6


def main():
    gt = {}
    for r in csv.DictReader(open(GT_CSV)):
        gt[int(r["image_id"])] = r["ground_truth_plate"].strip().upper().replace(" ", "")

    lat = PaddleRecLattice()
    print("caching lattices …", flush=True)
    cache = {}
    for iid in sorted(gt):
        path = os.path.join(CROPS, f"{iid:03d}.jpg")
        if not os.path.exists(path):
            continue
        bgr = cv2.imread(path)
        bgr = cv2.copyMakeBorder(bgr, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        cache[iid] = [crop_lattice(lat, v) for v in enhance_variants_bgr(bgr)]
    print(f"cached {len(cache)} crops", flush=True)

    def run(dfa: PlateDFA, lam: float) -> float:
        correct = 0
        for iid, lattices in cache.items():
            nb = [ctc_gcd_beam_search(lp, GCD_CHARSET, 0, dfa=dfa,
                                      lambda_g=lam, beam_width=24, nbest=8)
                  for lp in lattices]
            merged = merge_variant_nbest(nb, dfa=dfa, lambda_g=lam)
            pred = merged[0].text if merged else ""
            correct += (pred == gt[iid])
        return 100.0 * correct / len(cache)

    rows = []
    full = GrammarConfig()
    for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        acc = run(PlateDFA(full), lam)
        rows.append(("lambda", lam, acc))
        print(f"lambda={lam:<5} acc={acc:.2f}%", flush=True)

    no_rto = GrammarConfig(w_rto_invalid=0.0)
    acc = run(PlateDFA(no_rto), 1.0)
    rows.append(("no_rto_prior", 1.0, acc))
    print(f"no RTO prior (lam=1)     acc={acc:.2f}%", flush=True)

    no_len = GrammarConfig(w_serlen={1: 0, 2: 0, 3: 0},
                           w_numlen={1: 0, 2: 0, 3: 0, 4: 0})
    acc = run(PlateDFA(no_len), 1.0)
    rows.append(("no_length_priors", 1.0, acc))
    print(f"no length priors (lam=1) acc={acc:.2f}%", flush=True)

    out = os.path.join(CROPS, "sweep_lambda.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "lambda", "accuracy"])
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
