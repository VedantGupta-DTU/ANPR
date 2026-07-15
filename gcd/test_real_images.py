"""
test_real_images.py — Run every model on the real, non-degraded photos in
test_images/. Unlike the CSD-747 crops (annotated + re-compressed by the web
app), these are original-quality images, so this is the cleanest test of
recognizer/decoder quality available in the repo.

Pipeline per image:
  1. YOLO detect (best.mlpackage / best.pt), best-confidence box, padded crop
     — same crop reused for every recognizer for a fair comparison.
  2. Two-line plates (aspect > 0.7) go through the dual-strip split before
     recognition, exactly like the deployed system and gcd/eval_recognizer.
  3. Run: PaddleOCR raw pipeline greedy, +repair, +GCLD; PARSeq-tiny-ft +GCLD;
     PARSeq-base-ft +GCLD.

Ground truth is in gcd/test_images_gt.csv (visually verified).

Usage:
    python -m gcd.test_real_images
"""
import csv
import os
import sys
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                                                    # noqa: E402
from ultralytics import YOLO                                     # noqa: E402
from indian_plate_formatter import IndianPlateFormatter           # noqa: E402
from gcd.plate_dfa import PlateDFA                                # noqa: E402
from gcd.ctc_decoder import ctc_gcd_beam_search, ctc_greedy, merge_variant_nbest  # noqa: E402
from gcd.paddle_lattice import PaddleRecLattice, GCD_CHARSET      # noqa: E402
from gcd.eval_paddle_gcd import enhance_variants_bgr, crop_lattice, greedy_conf  # noqa: E402
from gcd.parseq_gcd import GCDParseq                              # noqa: E402
from gcd.eval_recognizer import _enhance_variants as _pil_variants  # noqa: E402
from PIL import Image                                             # noqa: E402

TEST_DIR = "test_images"
GT_CSV = "gcd/test_images_gt.csv"


def detect_best_crop(model, img_bgr, conf=0.25):
    """Original + CLAHE ensemble, highest-confidence box, padded crop."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    clahe = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

    dets = []
    for im in (img_bgr, clahe):
        for r in model(im, conf=conf, imgsz=config.YOLO_IMGSZ, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                dets.append({"bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "conf": float(box.conf[0].cpu().numpy())})
    if not dets:
        return None, None
    best = max(dets, key=lambda d: d["conf"])
    x1, y1, x2, y2 = best["bbox"]
    h, w = img_bgr.shape[:2]
    bw = x2 - x1
    pad = max(int(bw * 0.08), 15)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img_bgr[y1:y2, x1:x2].copy()
    return crop, best["conf"]


def paddle_predict(lat, dfa, fmt, bgr):
    lattices = [crop_lattice(lat, v) for v in enhance_variants_bgr(bgr)]
    confs = [greedy_conf(lp) for lp in lattices]
    best_lp = lattices[int(np.argmax(confs))]
    greedy = ctc_greedy(best_lp, GCD_CHARSET, blank=0)
    _, repaired = fmt.validate_plate(greedy)
    repaired = repaired.upper().replace(" ", "")
    nbests = [ctc_gcd_beam_search(lp, GCD_CHARSET, blank=0, dfa=dfa,
                                  lambda_g=1.0, beam_width=24, nbest=8)
              for lp in lattices]
    merged = merge_variant_nbest(nbests, dfa=dfa, lambda_g=1.0)
    gcld = merged[0].text if merged else greedy
    return greedy, repaired, gcld


def parseq_predict(dec, bgr, aspect_thr=0.7):
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    padded = Image.fromarray(cv2.copyMakeBorder(
        np.array(img), 6, 6, 6, 6, cv2.BORDER_REPLICATE))
    w, h = padded.size
    if w > 0 and h / w > aspect_thr:
        overlap = max(int(h * 0.25), 8)
        mid = h // 2
        top = padded.crop((0, 0, w, min(h, mid + overlap)))
        bot = padded.crop((0, max(0, mid - overlap), w, h))
        h1 = dec.read(_pil_variants(top), constrained=True)
        h2 = dec.read(_pil_variants(bot), constrained=True)
        return (h1[0].text if h1 else "") + (h2[0].text if h2 else "")
    hyps = dec.read(_pil_variants(padded), constrained=True)
    return hyps[0].text if hyps else ""


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="hard modern-format constraints: last 4 chars digits, "
                         "valid 2-letter state code, 5th-last is a letter")
    args = ap.parse_args()
    from gcd.plate_dfa import GrammarConfig
    grammar_cfg = GrammarConfig(strict_modern=args.strict)

    gt_rows = list(csv.DictReader(open(GT_CSV)))
    model_path = next(
        (p for p in (getattr(config, "MODEL_PATH_COREML", ""),
                     config.MODEL_PATH,
                     getattr(config, "MODEL_PATH_ONNX", ""))
         if p and os.path.exists(p)),
        None,
    )
    if model_path is None:
        sys.exit("No YOLO model found (best.mlpackage / best.pt / best.onnx)")
    print(f"detector: {model_path}")
    model = YOLO(model_path)
    lat = PaddleRecLattice()
    dfa = PlateDFA(grammar_cfg)
    fmt = IndianPlateFormatter()
    parseq_tiny = GCDParseq("parseq_tiny", "gcd/checkpoints/parseq_tiny_plates.pt",
                            grammar=grammar_cfg, lambda_g=1.0, beam_width=8)
    parseq_base = GCDParseq("parseq", "gcd/checkpoints/parseq_plates.pt",
                            grammar=grammar_cfg, lambda_g=1.0, beam_width=8)
    print(f"grammar mode: {'STRICT (last-4 digits, valid code, 5th-last letter)' if args.strict else 'standard'}")

    results = []
    for row in gt_rows:
        path = os.path.join(TEST_DIR, row["filename"])
        if not os.path.exists(path):
            print(f"MISSING: {path}")
            continue
        img = cv2.imread(path)
        if img is None:
            print(f"UNREADABLE: {path}")
            continue
        crop, det_conf = detect_best_crop(model, img)
        gt = row["ground_truth"]
        if crop is None:
            print(f"{row['filename']:70s} NO DETECTION (GT={gt})")
            results.append({**row, "det_conf": "", "pd_greedy": "", "pd_repair": "",
                            "pd_gcld": "", "pq_tiny_gcld": "", "pq_base_gcld": ""})
            continue

        pg, pr, pc = paddle_predict(lat, dfa, fmt, crop)
        pt = parseq_predict(parseq_tiny, crop)
        pb = parseq_predict(parseq_base, crop)

        row_out = {**row, "det_conf": round(det_conf, 3),
                  "pd_greedy": pg, "pd_repair": pr, "pd_gcld": pc,
                  "pq_tiny_gcld": pt, "pq_base_gcld": pb}
        results.append(row_out)

        def mark(pred):
            return "✓" if pred.replace(" ", "") == gt else "✗"

        print(f"\n{row['filename']}  [{row['vehicle_type']}]  GT={gt}  (det_conf={det_conf:.2f})")
        print(f"  Paddle greedy      : {pg:14s} {mark(pg)}")
        print(f"  Paddle +repair     : {pr:14s} {mark(pr)}")
        print(f"  Paddle +GCLD       : {pc:14s} {mark(pc)}")
        print(f"  PARSeq-tiny +GCLD  : {pt:14s} {mark(pt)}")
        print(f"  PARSeq-base +GCLD  : {pb:14s} {mark(pb)}")

    out = "gcd/test_images_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"\n{'='*70}\nSUMMARY (n={len(results)})")
    for key, label in [("pd_greedy", "Paddle greedy"), ("pd_repair", "Paddle +repair"),
                       ("pd_gcld", "Paddle +GCLD"), ("pq_tiny_gcld", "PARSeq-tiny +GCLD"),
                       ("pq_base_gcld", "PARSeq-base +GCLD")]:
        correct = sum(1 for r in results if r.get(key, "").replace(" ", "") == r["ground_truth"])
        print(f"  {label:20s} {correct}/{len(results)} = {100*correct/len(results):.1f}%")
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
