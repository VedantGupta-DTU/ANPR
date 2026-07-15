"""
eval_gcd.py — The repair-vs-decoding experiment on CSD-747.

For one fixed recognizer (fine-tuned PARSeq) and identical TTA variants of
identical crops, compares:

  A. greedy        — official PARSeq decode, best variant by confidence
  B. greedy+repair — A followed by IndianPlateFormatter (post-hoc projection;
                     how the deployed system uses grammar knowledge)
  C. GCLD          — grammar-constrained beam decoding with TTA logit fusion
                     (searching L(G) with the posterior; our method)

B vs C isolates the paper's central claim: same recognizer, same grammar
knowledge — only the *place* where the grammar is applied differs.
Significance: exact McNemar test (binomial) on paired correctness.

Usage:
    python -m gcd.eval_gcd --ckpt gcd/checkpoints/parseq_tiny_plates.pt
"""
import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indian_plate_formatter import IndianPlateFormatter          # noqa: E402
from gcd.eval_recognizer import (ParseqRecognizer, _enhance_variants,  # noqa: E402
                                 edit_distance, wilson_ci)
from gcd.parseq_gcd import GCDParseq                              # noqa: E402


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="ANPR DATASET - Sheet1 (1).csv")
    ap.add_argument("--crops", default="gcd/eval_crops")
    ap.add_argument("--arch", default="parseq_tiny")
    ap.add_argument("--ckpt", default="gcd/checkpoints/parseq_tiny_plates.pt")
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--lambda-g", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=8)
    args = ap.parse_args()

    gt, cond = {}, {}
    for r in csv.DictReader(open(args.gt)):
        iid = int(r["image_id"])
        gt[iid] = r["ground_truth_plate"].strip().upper().replace(" ", "")
        cond[iid] = r["condition"].strip().upper()

    greedy_rec = ParseqRecognizer(args.arch, args.ckpt, pad=0, tta=False)
    gcd_dec = GCDParseq(args.arch, args.ckpt, lambda_g=args.lambda_g,
                        beam_width=args.beam)
    fmt = IndianPlateFormatter()

    rows = []
    for iid in sorted(gt):
        path = os.path.join(args.crops, f"{iid:03d}.jpg")
        if not os.path.exists(path):
            continue
        img = Image.open(path).convert("RGB")
        if args.pad:
            img = Image.fromarray(cv2.copyMakeBorder(
                np.array(img), args.pad, args.pad, args.pad, args.pad,
                cv2.BORDER_REPLICATE))
        variants = _enhance_variants(img)

        # A. greedy: best variant by model confidence (official decode)
        best_t, best_c = "", -1.0
        for v in variants:
            t, c = greedy_rec._read_one(v)
            if c > best_c:
                best_t, best_c = t, c
        pred_a = best_t.replace(" ", "")

        # B. greedy + post-hoc repair
        _, repaired = fmt.validate_plate(pred_a)
        pred_b = repaired.upper().replace(" ", "")

        # C. GCLD
        hyps = gcd_dec.read(variants, constrained=True)
        pred_c = hyps[0].text if hyps else pred_a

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
    print(f"\n=== Repair vs Decoding on CSD crops (n={n}, {args.arch}) ===")
    for key, label in [("ok_greedy", "A greedy"),
                       ("ok_repair", "B greedy+repair"),
                       ("ok_gcld", "C GCLD")]:
        k = sum(r[key] for r in rows)
        lo, hi = wilson_ci(k, n)
        pk = "greedy" if key == "ok_greedy" else ("repair" if key == "ok_repair" else "gcld")
        cer = sum(edit_distance(r["gt"], r[pk]) for r in rows) / \
            sum(max(len(r["gt"]), 1) for r in rows)
        print(f"{label:18s} {k:4d}/{n} = {100*k/n:6.2f}%  "
              f"CI [{100*lo:.1f}, {100*hi:.1f}]  CER {100*cer:.2f}%")

    b = sum(1 for r in rows if r["ok_repair"] and not r["ok_gcld"])
    c = sum(1 for r in rows if r["ok_gcld"] and not r["ok_repair"])
    print(f"\nMcNemar B vs C: repair-only wins={b}  gcld-only wins={c}  "
          f"p={mcnemar_exact(b, c):.2e}")

    # per condition
    for grp, flt in [("DAY", lambda x: x == "DAY"),
                     ("NIGHT", lambda x: "NIGHT" in x)]:
        sub = [r for r in rows if flt(r["condition"])]
        if not sub:
            continue
        m = len(sub)
        print(f"{grp:6s} n={m:3d}  "
              f"greedy {100*sum(r['ok_greedy'] for r in sub)/m:5.1f}%  "
              f"repair {100*sum(r['ok_repair'] for r in sub)/m:5.1f}%  "
              f"gcld {100*sum(r['ok_gcld'] for r in sub)/m:5.1f}%")

    out = os.path.join(args.crops, f"gcd_compare_{args.arch}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nper-image results -> {out}")


if __name__ == "__main__":
    main()
