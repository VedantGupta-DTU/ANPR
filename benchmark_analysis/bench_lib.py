"""
bench_lib.py — shared utilities for the ANPR_DATASET.csv unified benchmark.

Evaluation protocol mirrors the paper + gcd/eval_recognizer.py:
  * normalization: uppercase, strip all non-alphanumerics
  * exact-match accuracy (primary), CER = sum(edit)/sum(len(gt)),
    char accuracy = 1 - CER, mean edit distance, ED<=1 rate,
    state-code accuracy (first 2 chars), Wilson 95% CI,
    detection-style P/R/F1 (TP = exact match, FP = wrong non-empty pred,
    FN = empty/missing pred), latency mean/std/P90/P99, FPS.
"""
import csv
import math
import os
import re
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ANPR/
sys.path.insert(0, BASE)

DATASET = os.path.join(BASE, "ANPR_DATASET.csv")
PREDS_DIR = os.path.join(BASE, "benchmark_analysis", "preds")
os.makedirs(PREDS_DIR, exist_ok=True)


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def load_gt():
    """Returns list of dicts: image_path (repo-relative), abs_path, gt, grammar_ok, source."""
    rows = []
    with open(DATASET, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = r["image_path"].strip()
            src = "scene" if "kaggle_0" in p else "license"
            rows.append({
                "image_path": p,
                "abs_path": os.path.join(BASE, p),
                "gt": norm(r["text"]),
                "grammar_ok": r["grammar_ok"].strip(),
                "source": src,
            })
    return rows


def edit_distance(a: str, b: str) -> int:
    try:
        import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                t = dp[j]
                dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
                prev = t
        return dp[n]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return (center - half, center + half)


def pct(x):
    return 100.0 * x


def compute_metrics(records, lat_key="latency_ms"):
    """records: list of dicts with gt, pred (normalized), optional latency_ms,
    grammar_ok, source. Returns metric dict."""
    n = len(records)
    correct = sum(1 for r in records if r["pred"] == r["gt"])
    eds = [edit_distance(r["gt"], r["pred"]) for r in records]
    gt_len = sum(max(len(r["gt"]), 1) for r in records)
    cer = sum(eds) / max(1, gt_len)
    ed1 = sum(1 for e in eds if e <= 1) / max(1, n)
    state_ok = sum(1 for r in records if r["pred"][:2] == r["gt"][:2]) / max(1, n)
    # detection-style: FN = empty prediction, FP = non-empty wrong
    tp = correct
    fn = sum(1 for r in records if not r["pred"])
    fp = n - tp - fn
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    lo, hi = wilson_ci(correct, n)

    out = {
        "n": n, "correct": correct,
        "acc": pct(correct / max(1, n)),
        "cer": pct(cer), "char_acc": pct(1 - cer),
        "mean_ed": sum(eds) / max(1, n), "ed1": pct(ed1),
        "state_acc": pct(state_ok),
        "precision": prec, "recall": rec, "f1": f1,
        "ci_lo": pct(lo), "ci_hi": pct(hi),
    }
    lats = sorted(float(r[lat_key]) for r in records
                  if r.get(lat_key) not in (None, ""))
    if lats:
        m = len(lats)
        mean = sum(lats) / m
        std = (sum((x-mean)**2 for x in lats) / m) ** 0.5
        out.update({
            "lat_mean": mean, "lat_std": std,
            "lat_p50": lats[m//2],
            "lat_p90": lats[min(m-1, int(0.90*m))],
            "lat_p99": lats[min(m-1, int(0.99*m))],
            "fps": 1000.0 / mean if mean > 0 else 0.0,
        })
    # partitions
    for name, flt in [
        ("easy", lambda r: r["grammar_ok"] == "1"),
        ("hard", lambda r: r["grammar_ok"] == "0"),
        ("scene", lambda r: r["source"] == "scene"),
        ("license", lambda r: r["source"] == "license"),
    ]:
        sub = [r for r in records if flt(r)]
        if sub:
            k = sum(1 for r in sub if r["pred"] == r["gt"])
            out[f"acc_{name}"] = pct(k / len(sub))
            out[f"n_{name}"] = len(sub)
    return out


def run_engine(name, read_fn, limit=None, out_csv=None, resume=True):
    """read_fn(abs_path) -> (raw_text, confidence). Writes per-image CSV with
    latency; resumes from an existing partial CSV."""
    gt_rows = load_gt()
    if limit:
        gt_rows = gt_rows[:limit]
    out_csv = out_csv or os.path.join(PREDS_DIR, f"preds_{name}.csv")

    done = {}
    if resume and os.path.exists(out_csv):
        with open(out_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done[r["image_path"]] = r
    mode = "a" if done else "w"
    f = open(out_csv, mode, newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=["image_path", "gt", "raw", "conf", "latency_ms"])
    if mode == "w":
        w.writeheader()

    n_done = len(done)
    correct = sum(1 for r in done.values() if norm(r["raw"]) == norm(r["gt"]))
    t_start = time.time()
    for i, row in enumerate(gt_rows):
        if row["image_path"] in done:
            continue
        t0 = time.perf_counter()
        try:
            raw, conf = read_fn(row["abs_path"])
        except Exception as e:
            print(f"  ERROR {row['image_path']}: {type(e).__name__}: {e}", flush=True)
            raw, conf = "", 0.0
        ms = (time.perf_counter() - t0) * 1000
        w.writerow({"image_path": row["image_path"], "gt": row["gt"],
                    "raw": raw, "conf": f"{conf:.4f}", "latency_ms": f"{ms:.1f}"})
        n_done += 1
        correct += (norm(raw) == row["gt"])
        if n_done % 100 == 0:
            f.flush()
            el = time.time() - t_start
            print(f"  [{n_done}/{len(gt_rows)}] acc={100*correct/n_done:.2f}%  "
                  f"({el:.0f}s elapsed)", flush=True)
    f.close()
    print(f"DONE {name}: {n_done} images, acc={100*correct/max(1,n_done):.2f}% -> {out_csv}",
          flush=True)
    return out_csv
