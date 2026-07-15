"""
ANPR Web Application
====================
Flask-based web frontend for the ANPR pipeline.
Supports: Live Demo | Video Upload | Image Upload

Usage:
    python app.py
    # Open http://localhost:5000
"""

import os
import sys
import uuid
import json
import time
import csv
import datetime
import tempfile
import threading
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from flask import (Flask, render_template, request, jsonify,
                   Response, send_from_directory)

import config
from indian_plate_formatter import IndianPlateFormatter
from video_pipeline import _gamma_correct

# ---------------------------------------------------------------------------
# Flask App
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload

UPLOAD_DIR = os.path.join(config.OUTPUT_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Lazy-loaded singleton pipeline
# ---------------------------------------------------------------------------

_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline():
    """Load the pipeline once and reuse it across requests."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                from video_pipeline import VideoPipeline
                _pipeline = VideoPipeline(engine="paddle", frame_skip=1)
    return _pipeline


# ---------------------------------------------------------------------------
# Live camera state
# ---------------------------------------------------------------------------

_live_active = False
_live_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Routes: Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Routes: Image Upload API
# ---------------------------------------------------------------------------

@app.route("/api/process-image", methods=["POST"])
def process_image():
    """Accept an image file, run detection + OCR, return JSON results."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save to temp
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in config.IMAGE_EXTENSIONS:
        return jsonify({"error": f"Unsupported image format: {ext}"}), 400

    tmp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    file.save(tmp_path)

    try:
        pipeline = get_pipeline()
        t0 = time.perf_counter()

        # Read image
        frame = cv2.imread(tmp_path)
        if frame is None:
            return jsonify({"error": "Cannot read image"}), 400

        # Detect
        detections = pipeline._detect_in_memory(frame)

        results = []
        for det in detections:
            crop = pipeline._crop_plate(frame, det["bbox"])

            # Filter bikes
            if getattr(config, "IGNORE_BIKE_PLATES", False):
                crop_h, crop_w = crop.shape[:2]
                if crop_w > 0 and (crop_h / crop_w) > 0.65:
                    continue

            text, is_valid, ocr_conf = pipeline.ocr.read_numpy(crop)
            results.append({
                "plate": text,
                "is_valid": is_valid,
                "det_conf": round(det["confidence"], 3),
                "ocr_conf": round(ocr_conf, 3),
                "bbox": det["bbox"],
            })

        elapsed = round((time.perf_counter() - t0) * 1000, 1)

        # Draw annotated image for display
        annotated = frame.copy()
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            color = (0, 255, 0) if r["is_valid"] else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            if r["is_valid"]:
                label = f"{r['plate']} ({r['det_conf']:.2f})"
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(annotated, (x1, y1 - th - 10),
                              (x1 + tw, y1), color, -1)
                cv2.putText(annotated, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Save annotated image
        ann_path = os.path.join(UPLOAD_DIR, f"annotated_{uuid.uuid4().hex}.jpg")
        cv2.imwrite(ann_path, annotated)
        ann_filename = os.path.basename(ann_path)

        return jsonify({
            "plates": [r for r in results if r["is_valid"]],
            "all_detections": results,
            "elapsed_ms": elapsed,
            "annotated_image": f"/uploads/{ann_filename}",
        })

    finally:
        # Cleanup uploaded file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Routes: Video Upload API
# ---------------------------------------------------------------------------

@app.route("/api/process-video", methods=["POST"])
def process_video():
    """Accept a video file, run the full pipeline, return JSON results."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in config.VIDEO_EXTENSIONS:
        return jsonify({"error": f"Unsupported video format: {ext}"}), 400

    tmp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    file.save(tmp_path)

    try:
        pipeline = get_pipeline()
        t0 = time.perf_counter()

        csv_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_plates.csv")
        confirmed = pipeline.process(tmp_path, csv_path=csv_path)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)

        plates = []
        for c in confirmed:
            plates.append({
                "plate": c.get("plate", ""),
                "det_conf": c.get("det_conf", 0),
                "ocr_conf": c.get("ocr_conf", 0),
                "num_reads": c.get("num_reads", 0),
                "time_sec": c.get("time_sec", 0),
            })

        return jsonify({
            "plates": plates,
            "elapsed_ms": elapsed,
            "frame_count": len(pipeline.timings.get("total", [])),
        })

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if os.path.exists(csv_path):
            os.remove(csv_path)


# ---------------------------------------------------------------------------
# Routes: Live Camera Feed (MJPEG)
# ---------------------------------------------------------------------------

def _iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if not inter:
        return 0.0
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / (a1 + a2 - inter)


def _generate_live_frames(source=0):
    """Generator: yield MJPEG frames with ANPR overlay.

    - YOLO detection every frame (fast, ~20ms).
    - OCR runs in background thread pool (non-blocking).
    - Confirmed plates stored in `plate_store` keyed by detection ID.
    - Box/label only drawn when YOLO still sees the plate in the current
      frame (IoU match > 0.3) — so boxes always track the moving vehicle.
    - No stale ghost boxes from old frames.
    """
    global _live_active
    pipeline = get_pipeline()

    import sys
    if sys.platform == 'darwin':
        # On macOS, using the default backend with Continuity Camera (iPhone)
        # can cause a 40+ second blocking timeout. AVFoundation bypasses this.
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(source)
        
    if not cap.isOpened():
        yield b''
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_idx = 0

    # plate_store: list of {bbox, text, conf, ocr_conf, age}
    # age = frames since last IoU match; entries dropped when age > MAX_AGE
    plate_store = []
    MAX_AGE = 8  # frames

    # Dedup: track recently logged plates to avoid duplicates
    recently_logged = {}  # {plate_text: timestamp}
    DEDUP_SECONDS = 10.0  # same plate ignored for this many seconds

    # Pending async OCR: list of (future, bbox, det_conf, frame_copy)
    pending_ocr = []
    ocr_pool = ThreadPoolExecutor(max_workers=2)

    # Sequential snapshot counter — resume from highest existing file
    snap_counter = [0]  # mutable so closures can update it
    try:
        existing = [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.jpg') and f[0].isdigit()]
        if existing:
            snap_counter[0] = max(int(f.split('_')[0]) for f in existing)
    except Exception:
        pass

    # CSV file
    csv_path = "result.csv"
    csv_file = open(csv_path, mode="a", newline="")
    csv_writer = csv.writer(csv_file)
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        csv_writer.writerow(["timestamp", "plate", "det_conf", "ocr_conf"])

    with _live_lock:
        _live_active = True

    try:
        retry_count = 0
        while _live_active:
            ret, frame = cap.read()
            if not ret:
                retry_count += 1
                if retry_count > 50:
                    break
                time.sleep(0.05)
                continue
            retry_count = 0

            # ── Age out stale plate_store entries ──────────────────────
            for p in plate_store:
                p["age"] += 1
            plate_store = [p for p in plate_store if p["age"] <= MAX_AGE]

            # ── Collect finished OCR futures ───────────────────────────
            still_pending = []
            for fut, bbox, det_conf, frame_snap in pending_ocr:
                if fut.done():
                    try:
                        text, is_valid, ocr_conf = fut.result()
                        if is_valid and text:
                            # Add to plate_store (age=0 so it shows immediately)
                            plate_store.append({
                                "bbox": bbox,
                                "text": text,
                                "conf": det_conf,
                                "ocr_conf": ocr_conf,
                                "age": 0,
                            })

                            # Dedup check — skip if same plate logged recently
                            now_ts = time.time()
                            last_seen = recently_logged.get(text, 0)
                            if now_ts - last_seen > DEDUP_SECONDS:
                                recently_logged[text] = now_ts
                                # CSV
                                ts = datetime.datetime.now().isoformat()
                                csv_writer.writerow([ts, text,
                                                     round(det_conf, 3),
                                                     round(ocr_conf, 3)])
                                csv_file.flush()
                                # Snapshot with label
                                snap_counter[0] += 1
                                plate_clean = text.replace(" ", "_").replace("/", "-")
                                snap_path = os.path.join(
                                    UPLOAD_DIR, f"{snap_counter[0]:03d}_{plate_clean}.jpg")
                                x1, y1, x2, y2 = bbox
                                cv2.rectangle(frame_snap, (x1, y1), (x2, y2),
                                              (0, 255, 0), 2)
                                label = f"{text} ({det_conf:.2f})"
                                (tw, th), _ = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                cv2.rectangle(frame_snap,
                                              (x1, y1 - th - 10), (x1 + tw, y1),
                                              (0, 255, 0), -1)
                                cv2.putText(frame_snap, label, (x1, y1 - 5),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6, (0, 0, 0), 2)
                                cv2.imwrite(snap_path, frame_snap)
                    except Exception:
                        pass
                else:
                    still_pending.append((fut, bbox, det_conf, frame_snap))
            pending_ocr = still_pending

            # ── YOLO detection (single pass in live mode) ──────────────
            current_dets = []
            if frame_idx % max(1, pipeline.frame_skip) == 0:
                detections = pipeline._detect_in_memory(frame, live_mode=True)
                detections.sort(key=lambda d: d["confidence"], reverse=True)

                for det in detections:
                    bbox = det["bbox"]
                    x1, y1, x2, y2 = bbox
                    bw, bh = x2 - x1, y2 - y1
                    ar = bw / max(bh, 1)
                    if not (bw * bh > 500 and 1.2 < ar < 8.0 and bw > 40):
                        continue

                    # Match against plate_store → refresh age & update bbox
                    matched = False
                    for p in plate_store:
                        if _iou(bbox, p["bbox"]) > 0.25:
                            p["bbox"] = bbox  # track position
                            p["age"] = 0      # seen this frame
                            matched = True
                            break

                    current_dets.append({
                        "bbox": bbox,
                        "conf": det["confidence"],
                        "matched": matched,
                    })

                    # Queue OCR only if not already confirmed and queue not full
                    if not matched and len(pending_ocr) < 4:
                        # Don't re-queue if already pending for nearby bbox
                        already_queued = any(
                            _iou(bbox, pq[1]) > 0.25 for pq in pending_ocr)
                        if not already_queued:
                            if getattr(config, "IGNORE_BIKE_PLATES", False):
                                crop_h, crop_w = (y2-y1), (x2-x1)
                                if crop_w > 0 and (crop_h / crop_w) > 0.65:
                                    continue
                            crop = pipeline._crop_plate(frame, bbox)
                            fut = ocr_pool.submit(
                                pipeline.ocr.read_numpy, crop,
                                pipeline._is_night, True)  # live_mode=True
                            pending_ocr.append(
                                (fut, bbox, det["confidence"], frame.copy()))

            # ── Draw ───────────────────────────────────────────────────
            display = frame.copy()

            if pipeline._is_night:
                display = _gamma_correct(display, 0.5)
                cv2.putText(display, "NIGHT MODE",
                            (display.shape[1] - 220, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            # Draw confirmed plates from store that are still "seen"
            for p in plate_store:
                if p["age"] > 2:
                    continue  # allow 2 frames of lag for OCR to complete
                x1, y1, x2, y2 = p["bbox"]
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{p['text']} ({p['conf']:.2f})"
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(display,
                              (x1, y1 - th - 10), (x1 + tw, y1),
                              (0, 255, 0), -1)
                cv2.putText(display, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Draw un-confirmed detections in orange
            confirmed_bboxes = [p["bbox"] for p in plate_store if p["age"] == 0]
            for d in current_dets:
                if not any(_iou(d["bbox"], cb) > 0.25 for cb in confirmed_bboxes):
                    x1, y1, x2, y2 = d["bbox"]
                    cv2.rectangle(display, (x1, y1), (x2, y2),
                                  (0, 165, 255), 2)

            _, jpeg = cv2.imencode(
                '.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   jpeg.tobytes() + b'\r\n')

            frame_idx += 1

    finally:
        cap.release()
        ocr_pool.shutdown(wait=False)
        try:
            csv_file.close()
        except Exception:
            pass
        with _live_lock:
            _live_active = False


@app.route("/api/live-feed")
def live_feed():
    """MJPEG stream endpoint for the live camera feed."""
    source_arg = request.args.get("source", "0")
    try:
        source = int(source_arg)
    except ValueError:
        source = source_arg

    return Response(
        _generate_live_frames(source),
        mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/api/live-stop", methods=["POST"])
def live_stop():
    """Stop the live camera feed."""
    global _live_active
    with _live_lock:
        _live_active = False
    return jsonify({"status": "stopped"})


# ---------------------------------------------------------------------------
# Routes: Serve uploaded/annotated files
# ---------------------------------------------------------------------------

@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  ANPR Web Application")
    print("=" * 60)
    print("  Loading models (this may take a moment)...")

    # Pre-load models so the first request is fast
    get_pipeline()

    print("  Models loaded!")
    print(f"  Open http://localhost:5000 in your browser")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
