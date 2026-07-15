"""
netra_eval_final.py
===================
Computes the ablation table from 6 config CSVs + ground truth CSV.

Usage:
    python netra_eval_final.py \
        --ablation-dir ablation/ \
        --gt "ANPR DATASET - Sheet1.csv"

Output: prints Table 1 (ablation) and Table 2 (comparison baseline) to stdout.
        Saves ablation_table.csv to --ablation-dir.
"""

import os, sys, csv, argparse
from pathlib import Path


def load_gt(gt_csv: str):
    gt = {}
    with open(gt_csv, newline="") as f:
        for row in csv.DictReader(f):
            iid = int(row["image_id"])
            gt[iid] = row["ground_truth_plate"].strip().upper().replace(" ", "")
    return gt


def load_predictions(pred_csv: str):
    preds = {}
    with open(pred_csv, newline="") as f:
        for row in csv.DictReader(f):
            iid = int(row["image_id"])
            preds[iid] = {
                "predicted_plate": row.get("predicted_plate","").strip().upper(),
                "detection_conf":  float(row.get("detection_conf", 0)),
                "ocr_conf":        float(row.get("ocr_conf", 0)),
                "tier_used":       row.get("tier_used",""),
                "latency_ms":      float(row.get("latency_ms", 0)),
            }
    return preds


def edit_distance(s1: str, s2: str) -> int:
    """Levenshtein distance between two strings."""
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i-1] == s2[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[n]


def evaluate(gt: dict, preds: dict):
    """Compute accuracy, CER, avg latency over matched image IDs."""
    common_ids = sorted(set(gt.keys()) & set(preds.keys()))
    if not common_ids:
        return {"n": 0, "accuracy": 0.0, "cer": 0.0, "latency_ms": 0.0}

    correct = 0
    total_edit = 0
    total_gt_len = 0
    total_lat = 0.0

    for iid in common_ids:
        g = gt[iid]
        p = preds[iid]["predicted_plate"]
        if g == p:
            correct += 1
        ed = edit_distance(g, p)
        total_edit += ed
        total_gt_len += max(len(g), 1)
        total_lat += preds[iid]["latency_ms"]

    n = len(common_ids)
    return {
        "n": n,
        "accuracy": round(100.0 * correct / n, 2),
        "cer": round(100.0 * total_edit / total_gt_len, 2),
        "latency_ms": round(total_lat / n, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-dir", default="ablation/")
    parser.add_argument("--gt", default="ANPR DATASET - Sheet1.csv")
    args = parser.parse_args()

    gt = load_gt(args.gt)
    print(f"Ground truth loaded: {len(gt)} plates")

    configs = [
        ("i",   "YOLO Detection Only"),
        ("ii",  "YOLO + PaddleOCR (no formatter)"),
        ("iii", "YOLO + EasyOCR (no formatter)"),
        ("iv",  "Tier-1 Ensemble (no formatter)"),
        ("v",   "Tier-1 + Tier-2 cascade (no formatter)"),
        ("vi",  "Full Netra AI (proposed)"),
    ]

    results = []
    for cfg_id, cfg_name in configs:
        csv_path = os.path.join(args.ablation_dir, f"results_config_{cfg_id}.csv")
        if not os.path.isfile(csv_path):
            print(f"  [MISSING] {csv_path} — skipping config {cfg_id}")
            results.append({"config": cfg_id, "name": cfg_name,
                            "n": 0, "accuracy": "N/A", "cer": "N/A", "latency_ms": "N/A"})
            continue
        preds = load_predictions(csv_path)
        stats = evaluate(gt, preds)
        results.append({"config": cfg_id, "name": cfg_name, **stats})

    # Print ablation table
    print(f"\n{'='*72}")
    print(f"  TABLE 1 — ABLATION STUDY (DTU dataset, n=402)")
    print(f"{'='*72}")
    print(f"  {'Config':<6} {'Method':<38} {'Acc%':>7} {'CER%':>7} {'ms/img':>8}")
    print(f"  {'-'*66}")
    for r in results:
        acc = f"{r['accuracy']}" if isinstance(r['accuracy'], str) else f"{r['accuracy']:.2f}"
        cer = f"{r['cer']}"      if isinstance(r['cer'], str)      else f"{r['cer']:.2f}"
        lat = f"{r['latency_ms']}" if isinstance(r['latency_ms'], str) else f"{r['latency_ms']:.1f}"
        print(f"  ({r['config']:<5}) {r['name']:<38} {acc:>7} {cer:>7} {lat:>8}")
    print(f"{'='*72}\n")

    # Save
    out_path = os.path.join(args.ablation_dir, "ablation_table.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config","name","n","accuracy","cer","latency_ms"])
        w.writeheader()
        w.writerows(results)
    print(f"  ✓ Saved → {out_path}")


if __name__ == "__main__":
    main()
