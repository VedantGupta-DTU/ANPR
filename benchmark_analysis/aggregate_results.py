"""
aggregate_results.py — compute controlled-benchmark metrics for the live runs
(benchmark_analysis/runs/preds_*.csv), add "+repair" (IndianPlateFormatter)
rows post-hoc, emit a machine-readable CSV + latency plots.

Run with the py3.12 env from the ANPR repo root:
    python benchmark_analysis/aggregate_results.py
"""
import csv
import glob
import json
import math
import os
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

RUNS = os.path.join("benchmark_analysis", "runs")
PLOTS = os.path.join("benchmark_analysis", "plots")
os.makedirs(PLOTS, exist_ok=True)


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def edit_distance(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            t = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = t
    return dp[n]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def metrics(rows, name):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    ed_sum = sum(r["edit"] for r in rows)
    len_sum = sum(max(len(r["gt"]), 1) for r in rows)
    ed1 = sum(1 for r in rows if r["edit"] <= 1)
    state = sum(1 for r in rows if r["pred"][:2] == r["gt"][:2])
    day = [r for r in rows if r["condition"] == "DAY"]
    night = [r for r in rows if r["condition"] == "NIGHT"]
    lo, hi = wilson(correct, n)
    acc = lambda rs: (100 * sum(x["correct"] for x in rs) / len(rs)) if rs else float("nan")
    return {
        "model": name, "n": n,
        "exact_acc_pct": round(100 * correct / n, 2),
        "wilson_lo": round(100 * lo, 1), "wilson_hi": round(100 * hi, 1),
        "char_acc_pct": round(100 * (1 - ed_sum / len_sum), 2),
        "CER_pct": round(100 * ed_sum / len_sum, 2),
        "mean_edit": round(ed_sum / n, 3),
        "ed1_pct": round(100 * ed1 / n, 2),
        "state_acc_pct": round(100 * state / n, 2),
        "day_acc_pct": round(acc(day), 2), "night_acc_pct": round(acc(night), 2),
    }


def load_preds(path):
    with open(path, newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({"image_id": int(r["image_id"]), "gt": r["gt"],
                         "pred_raw": r.get("pred_raw", r["pred"]),
                         "pred": r["pred"], "correct": int(r["correct"]),
                         "edit": int(r["edit"]), "condition": r["condition"]})
        return rows


def main():
    from indian_plate_formatter import IndianPlateFormatter
    fmt = IndianPlateFormatter()

    out_rows = []
    repair_lat = []
    for path in sorted(glob.glob(os.path.join(RUNS, "preds_*.csv"))):
        name = os.path.basename(path)[len("preds_"):-len(".csv")]
        if name.endswith("_repair"):  # derived file, not a base engine run
            continue
        rows = load_preds(path)
        out_rows.append(metrics(rows, name))

        # +repair row (IndianPlateFormatter applied to raw engine output)
        rep = []
        for r in rows:
            t0 = time.perf_counter()
            _, formatted = fmt.validate_plate(r["pred_raw"])
            repair_lat.append((time.perf_counter() - t0) * 1000)
            p = norm(formatted)
            ed = edit_distance(r["gt"], p)
            rep.append({**r, "pred": p, "correct": int(p == r["gt"]), "edit": ed})
        out_rows.append(metrics(rep, name + "+repair"))
        rep_path = os.path.join(RUNS, f"preds_{name}_repair.csv")
        with open(rep_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rep[0].keys()))
            w.writeheader()
            w.writerows(rep)

    with open(os.path.join(RUNS, "live_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    for r in out_rows:
        print(r)
    if repair_lat:
        print(f"\nformatter repair latency: mean {statistics.fmean(repair_lat):.3f} ms "
              f"p99 {sorted(repair_lat)[int(0.99*(len(repair_lat)-1))]:.3f} ms "
              f"over {len(repair_lat)} calls")

    # ---- latency plots ----
    lat = []
    for path in sorted(glob.glob(os.path.join(RUNS, "latency_*.json"))):
        with open(path) as f:
            lat.append(json.load(f))
    if lat:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [l["engine"] for l in lat]
        means = [l["mean_ms"] for l in lat]
        p90 = [l.get("p90_ms", 0) for l in lat]
        p99 = [l.get("p99_ms", 0) for l in lat]

        fig, ax = plt.subplots(figsize=(9, 4.5))
        xs = range(len(names))
        ax.bar([x - 0.25 for x in xs], means, 0.25, label="mean")
        ax.bar(xs, p90, 0.25, label="P90")
        ax.bar([x + 0.25 for x in xs], p99, 0.25, label="P99")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("latency (ms / crop)")
        ax.set_title("Per-crop OCR latency on laptop CPU (Ryzen 7 5700U)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "latency_bars.png"), dpi=150)

        # accuracy vs latency scatter
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        for l in lat:
            if "exact_acc_pct" in l:
                ax2.scatter(l["mean_ms"], l["exact_acc_pct"])
                ax2.annotate(l["engine"], (l["mean_ms"], l["exact_acc_pct"]),
                             fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax2.set_xlabel("mean latency (ms / crop, CPU)")
        ax2.set_ylabel("exact-match accuracy (%)")
        ax2.set_title("Accuracy vs latency — CSD-747 crops, identical protocol")
        fig2.tight_layout()
        fig2.savefig(os.path.join(PLOTS, "acc_vs_latency.png"), dpi=150)
        print(f"plots -> {PLOTS}")


if __name__ == "__main__":
    main()
