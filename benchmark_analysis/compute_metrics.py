"""
compute_metrics.py — aggregate all model outputs on ANPR_DATASET.csv into the
full paper-metric table.

Model rows produced:
  * every preds_<name>.csv in benchmark_analysis/preds/  -> <name> (greedy)
    and, unless the name contains 'gcld', <name>+repair (IndianPlateFormatter
    applied to the raw output post-hoc, exactly as the deployed system does)
  * ensemble_rapid_easy      Eq.1 confidence-weighted selection between the
    RapidOCR (PP-OCRv4 = PaddleOCR models) and EasyOCR outputs, + repair
  * recorded runs shipped with the repo over the SAME crops:
      netra_pipeline_recorded   trocr_training_data/labels.csv
      paddle_gcld_recorded      trocr_training_data/labels_paddle_gcld.csv
      gemini_vlm_recorded       trocr_training_data/labels_gemini.csv (partial)

Writes benchmark_analysis/benchmark_metrics_kaggle.csv and prints a ranked
markdown table.
"""
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from bench_lib import load_gt, norm, compute_metrics, edit_distance, PREDS_DIR, BASE  # noqa: E402
from indian_plate_formatter import IndianPlateFormatter  # noqa: E402

FMT = IndianPlateFormatter()
_repair_cache = {}


def repair(raw: str) -> str:
    key = raw or ""
    if key not in _repair_cache:
        try:
            _, formatted = FMT.validate_plate(key)
            _repair_cache[key] = norm(formatted)
        except Exception:
            _repair_cache[key] = norm(key)
    return _repair_cache[key]


def load_preds(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["image_path"]] = r
    return out


def records_for(gt_rows, preds, pred_fn, lat_fn=None):
    recs = []
    for g in gt_rows:
        p = preds.get(g["image_path"])
        if p is None:
            continue
        recs.append({
            "image_path": g["image_path"],
            "gt": g["gt"], "pred": pred_fn(p),
            "grammar_ok": g["grammar_ok"], "source": g["source"],
            "latency_ms": (lat_fn(p) if lat_fn else p.get("latency_ms")),
        })
    return recs


def main():
    gt_rows = load_gt()
    n_total = len(gt_rows)
    results = {}       # name -> (metrics, records)

    # ── live engine runs ────────────────────────────────────────────────
    for path in sorted(glob.glob(os.path.join(PREDS_DIR, "preds_*.csv"))):
        name = os.path.basename(path)[len("preds_"):-len(".csv")]
        preds = load_preds(path)
        if not preds:
            continue
        recs = records_for(gt_rows, preds, lambda p: norm(p["raw"]))
        if not recs:
            continue
        results[name] = recs
        if "gcld" not in name and name != "tesseract_missing":
            results[name + "+repair"] = records_for(
                gt_rows, preds, lambda p: repair(p["raw"]))

    # ── Eq.1 ensemble over RapidOCR + EasyOCR ──────────────────────────
    rp = os.path.join(PREDS_DIR, "preds_rapidocr.csv")
    ep = os.path.join(PREDS_DIR, "preds_easyocr.csv")
    if os.path.exists(rp) and os.path.exists(ep):
        rap, eas = load_preds(rp), load_preds(ep)
        common = [g for g in gt_rows if g["image_path"] in rap and g["image_path"] in eas]
        ens, ens_rep = [], []
        for g in common:
            a, b = rap[g["image_path"]], eas[g["image_path"]]
            ta, tb = norm(a["raw"]), norm(b["raw"])
            la = max(len(ta), len(tb), 1)
            sim = 1.0 - edit_distance(ta, tb) / la
            best_raw, best_score = "", -1e18
            for p, t in ((a, ta), (b, tb)):
                conf = float(p["conf"] or 0)
                try:
                    valid, _ = FMT.validate_plate(p["raw"])
                except Exception:
                    valid = False
                score = (1000 if valid else 100) * conf * (0.5 + sim) + len(t)
                if score > best_score:
                    best_score, best_raw = score, p["raw"]
            lat = float(a["latency_ms"]) + float(b["latency_ms"])
            base = {"image_path": g["image_path"], "gt": g["gt"],
                    "grammar_ok": g["grammar_ok"], "source": g["source"],
                    "latency_ms": lat}
            ens.append({**base, "pred": norm(best_raw)})
            ens_rep.append({**base, "pred": repair(best_raw)})
        if ens:
            results["ensemble_rapid_easy"] = ens
            results["ensemble_rapid_easy+repair"] = ens_rep

    # ── recorded runs shipped with the repo ────────────────────────────
    recorded = [
        ("netra_pipeline_recorded", os.path.join(BASE, "trocr_training_data", "labels.csv"), "text"),
        ("paddle_gcld_recorded", os.path.join(BASE, "trocr_training_data", "labels_paddle_gcld.csv"), "text"),
        ("gemini_vlm_recorded", os.path.join(BASE, "trocr_training_data", "labels_gemini.csv"), "text"),
    ]
    for name, path, col in recorded:
        if not os.path.exists(path):
            continue
        preds = {}
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                preds[r["image_path"].strip()] = {"raw": r.get(col, ""), "conf": "", "latency_ms": ""}
        recs = records_for(gt_rows, preds, lambda p: norm(p["raw"]))
        if recs:
            results[name] = recs

    # ── metrics table ──────────────────────────────────────────────────
    table = []
    for name, recs in results.items():
        m = compute_metrics(recs)
        m["model"] = name
        m["coverage"] = f"{m['n']}/{n_total}"
        table.append(m)
    table.sort(key=lambda m: -m["acc"])

    cols = ["model", "n", "coverage", "acc", "ci_lo", "ci_hi", "cer", "char_acc",
            "mean_ed", "ed1", "state_acc", "precision", "recall", "f1",
            "acc_easy", "acc_hard", "acc_scene", "acc_license",
            "lat_mean", "lat_std", "lat_p50", "lat_p90", "lat_p99", "fps"]
    out_csv = os.path.join(HERE, "benchmark_metrics_kaggle.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in table:
            w.writerow({c: (f"{m[c]:.2f}" if isinstance(m.get(c), float) else m.get(c, ""))
                        for c in cols})
    print(f"wrote {out_csv}\n")

    def fmt(m, k, spec="{:.2f}"):
        v = m.get(k)
        return spec.format(v) if isinstance(v, (int, float)) else "N/A"

    print("| Rank | Model | n | Acc% | 95% CI | CER% | MeanED | ED<=1% | State% | F1 | Lat ms | P99 | FPS |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, m in enumerate(table, 1):
        ci = f"[{m['ci_lo']:.1f},{m['ci_hi']:.1f}]"
        print(f"| {i} | {m['model']} | {m['n']} | {m['acc']:.2f} | {ci} | "
              f"{m['cer']:.2f} | {m['mean_ed']:.2f} | {m['ed1']:.2f} | {m['state_acc']:.2f} | "
              f"{m['f1']:.3f} | {fmt(m,'lat_mean')} | {fmt(m,'lat_p99')} | {fmt(m,'fps')} |")


if __name__ == "__main__":
    main()
