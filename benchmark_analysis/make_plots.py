"""
make_plots.py — visualizations for the ANPR_DATASET.csv benchmark.

Reads benchmark_analysis/benchmark_metrics_kaggle.csv and the per-image preds,
writes PNGs into benchmark_analysis/plots/.
"""
import csv
import glob
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from bench_lib import load_gt, norm, PREDS_DIR  # noqa: E402

PLOTS = os.path.join(HERE, "plots")
os.makedirs(PLOTS, exist_ok=True)

ACCENT = "#4062BB"
ACCENT2 = "#E4572E"
GRID = dict(axis="x", color="#DDDDDD", lw=0.8)


def load_table():
    path = os.path.join(HERE, "benchmark_metrics_kaggle.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("model", "coverage"):
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    r[k] = None
    return rows


def is_full(r):
    return r["n"] and r["n"] >= 2000


def barh(rows, key, title, fname, fmtstr="{:.1f}", better_low=False, unit=""):
    rows = [r for r in rows if r.get(key) is not None]
    rows.sort(key=lambda r: r[key], reverse=not better_low)
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rows) + 1.6))
    y = np.arange(len(rows))
    vals = [r[key] for r in rows]
    colors = [ACCENT2 if "recorded" in r["model"] else ACCENT for r in rows]
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y, [r["model"] for r in rows], fontsize=9)
    for i, v in enumerate(vals):
        ax.text(v, i, " " + fmtstr.format(v) + unit, va="center", fontsize=8)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=150)
    plt.close(fig)
    print("wrote", fname)


def scatter_lat_acc(rows):
    rows = [r for r in rows if r.get("lat_mean") and r.get("acc") is not None]
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in rows:
        ax.scatter(r["lat_mean"], r["acc"], s=45, color=ACCENT)
        ax.annotate(r["model"], (r["lat_mean"], r["acc"]),
                    textcoords="offset points", xytext=(6, 3), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("mean latency per crop, ms (log)")
    ax.set_ylabel("exact-match accuracy, %")
    ax.set_title("Accuracy vs latency trade-off (live engines, CPU)", loc="left")
    ax.grid(color="#DDDDDD", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "latency_vs_accuracy.png"), dpi=150)
    plt.close(fig)
    print("wrote latency_vs_accuracy.png")


def confusion(model="parseq_base"):
    """Character substitution confusion for one model (aligned same-length pairs)."""
    path = os.path.join(PREDS_DIR, f"preds_{model}.csv")
    if not os.path.exists(path):
        return
    gtm = {g["image_path"]: g["gt"] for g in load_gt()}
    pairs = Counter()
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gt, pred = gtm.get(r["image_path"], ""), norm(r["raw"])
            if len(gt) == len(pred) and gt != pred:
                for a, b in zip(gt, pred):
                    if a != b:
                        pairs[(a, b)] += 1
    top = pairs.most_common(20)
    if not top:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{a}→{b}" for (a, b), _ in top][::-1]
    vals = [c for _, c in top][::-1]
    ax.barh(np.arange(len(top)), vals, color=ACCENT)
    ax.set_yticks(np.arange(len(top)), labels)
    ax.set_title(f"Top character confusions — {model} (same-length errors)", loc="left")
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, f"confusions_{model}.png"), dpi=150)
    plt.close(fig)
    print(f"wrote confusions_{model}.png")


def radar(rows):
    metrics = [("acc", "Accuracy"), ("char_acc", "Char acc"), ("ed1", "ED≤1"),
               ("state_acc", "State code"), ("acc_hard", "Hard subset")]
    rows = [r for r in rows if is_full(r) and all(r.get(k) is not None for k, _ in metrics)]
    rows.sort(key=lambda r: -r["acc"])
    rows = rows[:6]
    if not rows:
        return
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(7.5, 7), subplot_kw=dict(polar=True))
    for r in rows:
        vals = [r[k] for k, _ in metrics]
        vals += vals[:1]
        ax.plot(ang, vals, lw=1.5, label=r["model"])
        ax.fill(ang, vals, alpha=0.06)
    ax.set_xticks(ang[:-1], [l for _, l in metrics])
    ax.set_title("Top-6 models across metric dimensions (%)", pad=24, loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "radar_top_models.png"), dpi=150)
    plt.close(fig)
    print("wrote radar_top_models.png")


def main():
    rows = load_table()
    live = [r for r in rows if "recorded" not in r["model"]]
    barh(rows, "acc", "Exact-match accuracy (%) — all models", "accuracy.png", unit="%")
    barh(rows, "cer", "Character error rate (%) — lower is better", "cer.png",
         fmtstr="{:.2f}", better_low=True, unit="%")
    barh(live, "f1", "F1 score — live engines", "f1.png", fmtstr="{:.3f}")
    barh([r for r in live if r.get("fps")], "fps",
         "Throughput (crops/s, CPU) — live engines", "fps.png", fmtstr="{:.2f}")
    barh([r for r in live if r.get("lat_p99")], "lat_p99",
         "P99 latency (ms) — lower is better", "latency_p99.png",
         fmtstr="{:.0f}", better_low=True, unit="ms")
    scatter_lat_acc(live)
    radar(rows)
    for m in ("parseq_base", "rapidocr", "easyocr", "trocr_base"):
        confusion(m)


if __name__ == "__main__":
    main()
