"""
Batch Inference Script — Indian Vehicle Dataset
================================================
Downloads the Kaggle dataset, runs YOLO + PaddleOCR on every image,
and saves annotated images (bounding boxes + plate text + confidence)
to  ./dataset_annotated/

Usage:
    venv/bin/python3 batch_infer.py
"""

import os, sys, time, csv, pathlib
import cv2
import numpy as np
import kagglehub

# ── Ensure imports find our local modules ──────────────────────────────────
SRC = pathlib.Path(__file__).parent
sys.path.insert(0, str(SRC))

import config
from video_pipeline import VideoPipeline

# ── Config ─────────────────────────────────────────────────────────────────
OUTPUT_DIR   = SRC / "dataset_annotated"
CSV_OUT      = SRC / "dataset_results.csv"
VALID_EXT    = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT         = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE   = 0.65
THICKNESS    = 2

# Colour scheme: valid = green, unreadable = red, invalid format = orange
CLR_VALID    = (50, 220, 50)
CLR_INVALID  = (30, 30, 220)
CLR_UNREAD   = (30, 30, 220)


# ── Annotation helper ───────────────────────────────────────────────────────
def put_label(img, text, x1, y1, color):
    """Draw a filled-pill behind the label text."""
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, THICKNESS)
    pad = 4
    # Background pill
    cv2.rectangle(img,
                  (x1, y1 - th - 2 * pad),
                  (x1 + tw + 2 * pad, y1),
                  color, -1)
    cv2.putText(img, text,
                (x1 + pad, y1 - pad),
                FONT, FONT_SCALE, (255, 255, 255), THICKNESS,
                cv2.LINE_AA)


def annotate(frame, detections):
    """Return an annotated copy of `frame` with boxes + labels."""
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        plate   = det["plate"]
        valid   = det["is_valid"]
        det_cf  = det["det_conf"]
        ocr_cf  = det["ocr_conf"]

        color = CLR_VALID if valid else CLR_INVALID
        lw    = 2 if valid else 1

        # Bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, lw)

        # Label:  plate text + (det / ocr confidences)
        label = f"{plate}  det={det_cf:.2f} ocr={ocr_cf:.2f}"
        put_label(out, label, x1, y1, color)

    return out


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    # 1. Download dataset
    print("[ 1/4 ] Downloading dataset from Kaggle …")
    dataset_path = kagglehub.dataset_download(
        "saisirishan/indian-vehicle-dataset")
    print(f"         Dataset path: {dataset_path}")

    # 2. Gather all image files (recursive)
    all_images = [
        p for p in pathlib.Path(dataset_path).rglob("*")
        if p.suffix.lower() in VALID_EXT
    ]
    print(f"[ 2/4 ] Found {len(all_images)} images")

    # 3. Load pipeline (YOLO + PaddleOCR)
    print("[ 3/4 ] Loading YOLO + PaddleOCR …")
    pipeline = VideoPipeline(engine="paddle", frame_skip=1)
    print("         Models ready.\n")

    # 4. Run inference
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    t_total = time.perf_counter()

    print(f"[ 4/4 ] Running inference → {OUTPUT_DIR}")
    print(f"        {'Image':<40}  {'Plates':<30}  {'ms':>6}")
    print("        " + "─" * 80)

    for idx, img_path in enumerate(sorted(all_images), 1):
        t0    = time.perf_counter()
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"        [{idx:>4}/{len(all_images)}] SKIP (unreadable): {img_path.name}")
            continue

        # Detect plates
        try:
            dets_raw = pipeline._detect_in_memory(frame)
        except Exception as e:
            print(f"        [{idx:>4}/{len(all_images)}] DETECT ERROR: {e}")
            continue

        det_results = []
        for det in dets_raw:
            crop = pipeline._crop_plate(frame, det["bbox"])
            try:
                text, is_valid, ocr_conf = pipeline.ocr.read_numpy(crop)
            except Exception:
                text, is_valid, ocr_conf = "UNREADABLE", False, 0.0

            det_results.append({
                "bbox":     det["bbox"],
                "plate":    text,
                "is_valid": is_valid,
                "det_conf": round(det["confidence"], 3),
                "ocr_conf": round(float(ocr_conf), 3),
            })

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Build a flat label for console + CSV
        plates_str = " | ".join(
            d["plate"] for d in det_results) or "(none)"

        name_tag   = f"[{idx:>4}/{len(all_images)}]"
        print(f"        {name_tag} {img_path.name:<36}  "
              f"{plates_str:<30}  {elapsed_ms:>6.0f}ms")

        # Annotate and save
        annotated  = annotate(frame, det_results)
        out_subdir = OUTPUT_DIR / img_path.parent.name
        out_subdir.mkdir(parents=True, exist_ok=True)
        out_file   = out_subdir / img_path.name
        cv2.imwrite(str(out_file), annotated)

        # Collect CSV rows
        if det_results:
            for d in det_results:
                csv_rows.append({
                    "image":    img_path.name,
                    "plate":    d["plate"],
                    "is_valid": d["is_valid"],
                    "det_conf": d["det_conf"],
                    "ocr_conf": d["ocr_conf"],
                    "bbox":     d["bbox"],
                })
        else:
            csv_rows.append({
                "image":    img_path.name,
                "plate":    "",
                "is_valid": False,
                "det_conf": 0.0,
                "ocr_conf": 0.0,
                "bbox":     [],
            })

    total_elapsed = time.perf_counter() - t_total
    print("\n" + "─" * 88)
    print(f"  Done!  {len(all_images)} images in {total_elapsed:.1f}s "
          f"({total_elapsed/max(len(all_images),1)*1000:.0f} ms/img avg)")
    print(f"  Annotated images → {OUTPUT_DIR}")

    # Write CSV
    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image","plate","is_valid","det_conf","ocr_conf","bbox"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"  Results CSV      → {CSV_OUT}")


if __name__ == "__main__":
    main()
