"""
bench_runner.py — Unified controlled benchmark + latency profiler for CSD-747 crops.

Every engine sees the *identical* YOLO-detected plate crops (gcd/eval_crops/),
the identical two-line strip-split rule (aspect > 0.7, 25% overlap band), and
identical normalization — the same protocol used for the logged benchmark rows
in benchmark_metrics.csv, so new rows are directly comparable.

Per-image wall-clock latency is recorded for every prediction, and a separate
warm latency pass (fixed 100-crop sample, 5 warmup) gives cold-start/mean/
median/min/max/std/P90/P95/P99/FPS per engine.

Usage (run from the ANPR repo root):
    python benchmark_analysis/bench_runner.py --engine easyocr
    python benchmark_analysis/bench_runner.py --engine paddle
    python benchmark_analysis/bench_runner.py --engine trocr_small
    python benchmark_analysis/bench_runner.py --engine parseq_tiny
    python benchmark_analysis/bench_runner.py --engine parseq_tiny_gcld
    python benchmark_analysis/bench_runner.py --engine formatter   (stage profile)
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

GT_CSV = "ANPR DATASET - Sheet1 (1).csv"
CROPS = os.path.join("gcd", "eval_crops")
OUTDIR = os.path.join("benchmark_analysis", "runs")
os.makedirs(OUTDIR, exist_ok=True)

LAT_SAMPLE_N = 100
WARMUP = 5


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            t = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = t
    return dp[n]


def load_gt():
    gt, cond = {}, {}
    with open(GT_CSV, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid = int(r["image_id"])
            gt[iid] = norm(r["ground_truth_plate"])
            cond[iid] = r["condition"].strip().upper()
    return gt, cond


def adaptive_upscale(bgr, min_h=48):
    """Deployed-pipeline step 1 (same rule as gcd/eval_paddle_gcd.py):
    cubic pre-upscale of sub-48px crops so detector-based engines see
    resolvable strokes."""
    import cv2
    h = bgr.shape[0]
    if h < min_h:
        s = max(min_h / max(h, 1), 2.0)
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return bgr


def split_strips_bgr(bgr, aspect_thr=0.7):
    """Two-line rule identical to gcd/eval_recognizer.read_with_strip_split."""
    h, w = bgr.shape[:2]
    if w > 0 and h / w > aspect_thr:
        overlap = max(int(h * 0.25), 8)
        mid = h // 2
        return [bgr[: min(h, mid + overlap)], bgr[max(0, mid - overlap):]]
    return [bgr]


# ----------------------------------------------------------------- engines
class EasyOCREngine:
    name = "easyocr_greedy"

    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.allow = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def read_bgr(self, bgr):
        parts = []
        for strip in split_strips_bgr(bgr):
            res = self.reader.readtext(strip, detail=1, allowlist=self.allow)
            entries = []
            for box, text, score in res:
                if score < 0.05:
                    continue
                ys = min(p[1] for p in box)
                xs = min(p[0] for p in box)
                entries.append((ys, xs, text))
            entries.sort(key=lambda e: (e[0], e[1]))
            parts.append("".join(e[2] for e in entries))
        return "".join(parts).upper()


class PaddleEngine:
    name = "paddleocr_greedy"

    def __init__(self):
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        # paddlepaddle 3.3.1 oneDNN/PIR bug on this machine:
        # "ConvertPirAttribute2RuntimeAttribute not support" on every conv —
        # run the legacy (non-oneDNN) executor instead.
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        os.environ.setdefault("FLAGS_enable_pir_api", "0")
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(lang="en", ocr_version="PP-OCRv5",
                             use_doc_orientation_classify=False,
                             use_doc_unwarping=False,
                             use_textline_orientation=False,
                             enable_mkldnn=False)

    def _one(self, bgr):
        result = self.ocr.predict(bgr)
        for res in result:
            if "rec_texts" in res:
                entries = []
                polys = res.get("dt_polys")
                scores = res.get("rec_scores", [1.0] * len(res["rec_texts"]))
                for i, (text, score) in enumerate(zip(res["rec_texts"], scores)):
                    t = text.upper().strip()
                    if t in ("IND", "INDIA", "IN", "ONI", "ND", "INO") or score < 0.3:
                        continue
                    if polys is not None and i < len(polys):
                        ys = min(p[1] for p in polys[i])
                        xs = min(p[0] for p in polys[i])
                    else:
                        ys = xs = 0
                    entries.append((ys, xs, t))
                entries.sort(key=lambda e: (e[0], e[1]))
                return "".join(e[2] for e in entries)
        return ""

    def read_bgr(self, bgr):
        return "".join(self._one(s) for s in split_strips_bgr(bgr)).upper()


class TrOCREngine:
    name = "trocr_small_printed"

    def __init__(self):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch
        self.proc = TrOCRProcessor.from_pretrained("microsoft/trocr-small-printed")
        self.model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-small-printed").eval()

    def _one(self, bgr):
        from PIL import Image
        img = Image.fromarray(bgr[:, :, ::-1])  # BGR->RGB
        with self.torch.no_grad():
            px = self.proc(images=img, return_tensors="pt").pixel_values
            ids = self.model.generate(px, max_new_tokens=16)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0]

    def read_bgr(self, bgr):
        return "".join(self._one(s) for s in split_strips_bgr(bgr)).upper()


class ParseqEngine:
    def __init__(self, arch="parseq_tiny"):
        import torch
        from torchvision import transforms as T
        self.torch = torch
        self.name = f"{arch}_zeroshot_rerun"
        self.model = torch.hub.load("baudm/parseq", arch, pretrained=True,
                                    trust_repo=True).eval()
        self.tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])

    def _one(self, bgr):
        from PIL import Image
        img = Image.fromarray(bgr[:, :, ::-1])
        with self.torch.no_grad():
            x = self.tf(img).unsqueeze(0)
            logits = self.model(x)
            text, _ = self.model.tokenizer.decode(logits.softmax(-1))
        return text[0].upper()

    def read_bgr(self, bgr):
        return "".join(self._one(s) for s in split_strips_bgr(bgr)).upper()


class ParseqGCLDEngine:
    """Zero-shot PARSeq-tiny decoded with the grammar-constrained AR beam
    search (gcd/parseq_gcd.py), single variant (no TTA)."""
    name = "parseq_tiny_zeroshot_gcld"

    def __init__(self):
        from gcd.parseq_gcd import GCDParseq
        self.dec = GCDParseq(arch="parseq_tiny", device="cpu", beam_width=8)

    def read_bgr(self, bgr):
        from PIL import Image
        parts = []
        for strip in split_strips_bgr(bgr):
            img = Image.fromarray(strip[:, :, ::-1])
            hyps = self.dec.read([img], nbest=1, constrained=True)
            parts.append(hyps[0].text if hyps else "")
        # For two-line crops the grammar can't span strips in the AR decoder;
        # fall back to concatenation like the other engines.
        return "".join(parts).upper()


def profile_formatter():
    """Stage latency of IndianPlateFormatter repair on realistic raw strings."""
    from indian_plate_formatter import IndianPlateFormatter
    fmt = IndianPlateFormatter()
    src = os.path.join(OUTDIR, "preds_easyocr_greedy.csv")
    raws = []
    if os.path.exists(src):
        with open(src, newline="") as f:
            raws = [r["pred_raw"] for r in csv.DictReader(f)]
    if not raws:
        raws = ["DL8CAF5030", "HR26DK8337", "UP16 BD 0060", "MH12DE1433",
                "0L8CAF5O3O", "KA01 M0 1968"] * 124
    t0 = time.perf_counter()
    for r in raws:
        fmt.validate_plate(r)
    total = time.perf_counter() - t0
    lat_ms = 1000.0 * total / max(1, len(raws))
    stats = {"engine": "indian_plate_formatter", "n": len(raws),
             "mean_ms": lat_ms, "throughput_per_s": len(raws) / total}
    # per-call distribution
    lats = []
    for r in raws[:500]:
        t = time.perf_counter()
        fmt.validate_plate(r)
        lats.append((time.perf_counter() - t) * 1000)
    stats.update(dist_stats(lats))
    with open(os.path.join(OUTDIR, "latency_formatter.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


def dist_stats(lats_ms):
    a = sorted(lats_ms)
    n = len(a)
    q = lambda p: a[min(n - 1, int(round(p * (n - 1))))]
    return {"n_lat": n, "mean_ms": statistics.fmean(a), "median_ms": q(0.5),
            "min_ms": a[0], "max_ms": a[-1],
            "std_ms": statistics.pstdev(a) if n > 1 else 0.0,
            "p90_ms": q(0.90), "p95_ms": q(0.95), "p99_ms": q(0.99),
            "fps": 1000.0 / statistics.fmean(a) if a else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True,
                    choices=["easyocr", "paddle", "trocr_small", "parseq_tiny",
                             "parseq_base", "parseq_tiny_gcld", "formatter"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="",
                    help="suffix for output filenames (e.g. latency rerun)")
    ap.add_argument("--upscale", action="store_true",
                    help="apply the deployed pipeline's adaptive cubic "
                         "pre-upscale (h>=48) before the engine")
    args = ap.parse_args()

    if args.engine == "formatter":
        profile_formatter()
        return

    import cv2

    t_load0 = time.perf_counter()
    if args.engine == "easyocr":
        eng = EasyOCREngine()
    elif args.engine == "paddle":
        eng = PaddleEngine()
    elif args.engine == "trocr_small":
        eng = TrOCREngine()
    elif args.engine == "parseq_tiny":
        eng = ParseqEngine("parseq_tiny")
    elif args.engine == "parseq_base":
        eng = ParseqEngine("parseq")
    elif args.engine == "parseq_tiny_gcld":
        eng = ParseqGCLDEngine()
    load_s = time.perf_counter() - t_load0
    if args.tag:
        eng.name += f"_{args.tag}"
    if args.upscale:
        eng.name += "_upscaled"
        base_read = eng.read_bgr
        eng.read_bgr = lambda bgr: base_read(adaptive_upscale(bgr))
    print(f"[{eng.name}] model load: {load_s:.2f}s", flush=True)

    gt, cond = load_gt()
    ids = [i for i in sorted(gt)
           if os.path.exists(os.path.join(CROPS, f"{i:03d}.jpg"))]
    if args.limit:
        ids = ids[: args.limit]

    # ---- full accuracy pass (per-image latency recorded) ----
    rows, lats = [], []
    n = correct = edit_sum = len_sum = 0
    t_first = None
    for k, iid in enumerate(ids):
        bgr = cv2.imread(os.path.join(CROPS, f"{iid:03d}.jpg"))
        t0 = time.perf_counter()
        try:
            raw = eng.read_bgr(bgr)
        except Exception as e:
            raw = ""
            print(f"  [warn] {iid}: {type(e).__name__}: {e}", flush=True)
        dt = (time.perf_counter() - t0) * 1000
        if t_first is None:
            t_first = dt
        lats.append(dt)
        pred = norm(raw)
        g = gt[iid]
        ok = pred == g
        n += 1
        correct += ok
        ed = edit_distance(g, pred)
        edit_sum += ed
        len_sum += max(len(g), 1)
        rows.append({"image_id": iid, "gt": g, "pred_raw": raw, "pred": pred,
                     "correct": int(ok), "edit": ed, "condition": cond[iid],
                     "latency_ms": round(dt, 2)})
        if (k + 1) % 50 == 0:
            print(f"  [{k+1}/{len(ids)}] acc {100*correct/n:.2f}% "
                  f"mean {statistics.fmean(lats):.0f}ms", flush=True)

    acc = 100 * correct / max(1, n)
    cer = 100 * edit_sum / max(1, len_sum)
    print(f"\n=== {eng.name}: n={n} exact={acc:.2f}% CER={cer:.2f}% ===")

    out = os.path.join(OUTDIR, f"preds_{eng.name}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"predictions -> {out}")

    # ---- latency summary (warm distribution over the steady-state pass) ----
    warm = lats[WARMUP:] if len(lats) > WARMUP * 2 else lats
    summary = {"engine": eng.name, "model_load_s": load_s,
               "cold_first_image_ms": t_first,
               "n_images": n, "exact_acc_pct": acc, "cer_pct": cer}
    summary.update(dist_stats(warm))
    with open(os.path.join(OUTDIR, f"latency_{eng.name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
