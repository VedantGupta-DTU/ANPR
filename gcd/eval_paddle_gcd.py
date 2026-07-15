"""
eval_paddle_gcd.py — Repair-vs-decoding for the PaddleOCR (PP-OCRv5) engine.

Same protocol as eval_gcd.py (identical crops, identical TTA variants), with
the CTC instantiation of GCLD:

  A. greedy        — CTC argmax of the best variant (confidence-selected)
  B. greedy+repair — A + IndianPlateFormatter (deployed-system strategy)
  C. GCLD          — grammar-constrained CTC prefix beam search per variant,
                     variant N-bests merged under the joint objective

Two-line (tall) crops: the top/bottom strip lattices are concatenated along
the time axis and decoded jointly, so the registration grammar spans the
line break — no string stitching heuristics.

Usage:
    python -m gcd.eval_paddle_gcd
"""
import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indian_plate_formatter import IndianPlateFormatter        # noqa: E402
from gcd.paddle_lattice import PaddleRecLattice, GCD_CHARSET   # noqa: E402
from gcd.plate_dfa import PlateDFA                             # noqa: E402
from gcd.ctc_decoder import ctc_gcd_beam_search, ctc_greedy, merge_variant_nbest  # noqa: E402
from gcd.eval_recognizer import edit_distance, wilson_ci       # noqa: E402
from gcd.eval_gcd import mcnemar_exact                         # noqa: E402


def enhance_variants_bgr(bgr: np.ndarray):
    # Adaptive upscale first (deployed pipeline step 1): the rec model's
    # internal h=48 resize destroys ~20px-high CCTV crops; cubic pre-upscale
    # preserves stroke structure for every variant downstream.
    h, w = bgr.shape[:2]
    if h < 48:
        s = max(48.0 / max(h, 1), 2.0)
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    out = [bgr]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out.append(cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR))
    table = ((np.arange(256) / 255.0) ** 0.4 * 255).astype("uint8")
    out.append(cv2.LUT(bgr, table))
    return out


def crop_lattice(lat: PaddleRecLattice, bgr: np.ndarray, aspect_thr=0.7):
    """[T, C] log-posteriors; tall crops = concatenated strip lattices."""
    h, w = bgr.shape[:2]
    if w > 0 and h / w > aspect_thr:
        overlap = max(int(h * 0.25), 8)
        mid = h // 2
        top, _ = lat.posteriors(bgr[: mid + overlap])
        bot, _ = lat.posteriors(bgr[max(0, mid - overlap):])
        return np.vstack([top, bot])
    lp, _ = lat.posteriors(bgr)
    return lp


def greedy_conf(lp: np.ndarray) -> float:
    """Confidence proxy: mean max-prob over emitted (non-blank) frames."""
    mx = lp.argmax(axis=1)
    emit = mx != 0
    if not emit.any():
        return 0.0
    return float(np.exp(lp[emit, :].max(axis=1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="ANPR DATASET - Sheet1 (1).csv")
    ap.add_argument("--crops", default="gcd/eval_crops")
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--lambda-g", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=24)
    args = ap.parse_args()

    gt, cond = {}, {}
    for r in csv.DictReader(open(args.gt)):
        iid = int(r["image_id"])
        gt[iid] = r["ground_truth_plate"].strip().upper().replace(" ", "")
        cond[iid] = r["condition"].strip().upper()

    lat = PaddleRecLattice()
    dfa = PlateDFA()
    fmt = IndianPlateFormatter()

    rows = []
    for iid in sorted(gt):
        path = os.path.join(args.crops, f"{iid:03d}.jpg")
        if not os.path.exists(path):
            continue
        bgr = cv2.imread(path)
        if args.pad:
            bgr = cv2.copyMakeBorder(bgr, args.pad, args.pad, args.pad,
                                     args.pad, cv2.BORDER_REPLICATE)

        lattices = [crop_lattice(lat, v) for v in enhance_variants_bgr(bgr)]

        # A. greedy on the most confident variant
        confs = [greedy_conf(lp) for lp in lattices]
        best_lp = lattices[int(np.argmax(confs))]
        pred_a = ctc_greedy(best_lp, GCD_CHARSET, blank=0)

        # B. post-hoc repair of A
        _, repaired = fmt.validate_plate(pred_a)
        pred_b = repaired.upper().replace(" ", "")

        # C. constrained beam per variant, merged N-best
        nbests = [ctc_gcd_beam_search(lp, GCD_CHARSET, blank=0, dfa=dfa,
                                      lambda_g=args.lambda_g,
                                      beam_width=args.beam, nbest=8)
                  for lp in lattices]
        merged = merge_variant_nbest(nbests, dfa=dfa, lambda_g=args.lambda_g)
        pred_c = merged[0].text if merged else pred_a

        g = gt[iid]
        rows.append({
            "image_id": iid, "gt": g, "condition": cond[iid],
            "greedy": pred_a, "repair": pred_b, "gcld": pred_c,
            "ok_greedy": int(pred_a == g),
            "ok_repair": int(pred_b == g),
            "ok_gcld": int(pred_c == g),
        })
        if len(rows) % 100 == 0:
            n = len(rows)
            print(f"  [{n}] greedy={100*sum(r['ok_greedy'] for r in rows)/n:.1f}% "
                  f"repair={100*sum(r['ok_repair'] for r in rows)/n:.1f}% "
                  f"gcld={100*sum(r['ok_gcld'] for r in rows)/n:.1f}%", flush=True)

    n = len(rows)
    print(f"\n=== PP-OCRv5 lattice: repair vs decoding (n={n}) ===")
    for key, pk, label in [("ok_greedy", "greedy", "A greedy"),
                           ("ok_repair", "repair", "B greedy+repair"),
                           ("ok_gcld", "gcld", "C GCLD")]:
        k = sum(r[key] for r in rows)
        lo, hi = wilson_ci(k, n)
        cer = sum(edit_distance(r["gt"], r[pk]) for r in rows) / \
            sum(max(len(r["gt"]), 1) for r in rows)
        print(f"{label:18s} {k:4d}/{n} = {100*k/n:6.2f}%  "
              f"CI [{100*lo:.1f}, {100*hi:.1f}]  CER {100*cer:.2f}%")

    for x, ykey, yname in [("ok_repair", "ok_gcld", "repair vs gcld"),
                           ("ok_greedy", "ok_repair", "greedy vs repair")]:
        b = sum(1 for r in rows if r[x] and not r[ykey])
        c = sum(1 for r in rows if r[ykey] and not r[x])
        print(f"McNemar {yname}: first-only={b} second-only={c} "
              f"p={mcnemar_exact(b, c):.2e}")

    for grp, flt in [("DAY", lambda x: x == "DAY"),
                     ("NIGHT", lambda x: "NIGHT" in x),
                     ("BLUR", lambda x: "BLUR" in x)]:
        sub = [r for r in rows if flt(r["condition"])]
        if not sub:
            continue
        m = len(sub)
        print(f"{grp:6s} n={m:3d}  "
              f"greedy {100*sum(r['ok_greedy'] for r in sub)/m:5.1f}%  "
              f"repair {100*sum(r['ok_repair'] for r in sub)/m:5.1f}%  "
              f"gcld {100*sum(r['ok_gcld'] for r in sub)/m:5.1f}%")

    out = os.path.join(args.crops, "gcd_compare_paddle.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nper-image results -> {out}")


if __name__ == "__main__":
    main()
