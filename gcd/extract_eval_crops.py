"""
extract_eval_crops.py — Extract plate crops for the CSD-747 evaluation set.

Runs the trained YOLO detector (best.pt) over the numbered evaluation images
in output/uploads/ (image_id N -> NNN.jpg), keeps the highest-confidence
detection per image, and saves padded crops keyed by image_id. The crops are
the shared input for every recognizer in the controlled comparison
(PaddleOCR / PARSeq / TrOCR / GCLD variants), so all methods see identical
pixels.

Detection mirrors the deployed day-mode pipeline: original + CLAHE pass
merged with NMS, padding as in VideoPipeline._crop_plate.

Usage:
    python -m gcd.extract_eval_crops \
        --gt "ANPR DATASET - Sheet1 (1).csv" \
        --uploads output/uploads \
        --out gcd/eval_crops
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def clahe_bgr(image: np.ndarray, clip: float = 3.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter)


def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    keep = []
    while dets:
        cur = dets.pop(0)
        keep.append(cur)
        dets = [d for d in dets if iou(cur["bbox"], d["bbox"]) < thr]
    return keep


def detect(model, frame, conf):
    out = []
    for img in (frame, clahe_bgr(frame)):
        for r in model(img, conf=conf, imgsz=config.YOLO_IMGSZ, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                out.append({"bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "conf": float(box.conf[0].cpu().numpy())})
    return nms(out)


def _color_mask(frame: np.ndarray, color: str) -> np.ndarray:
    b, g, r = cv2.split(frame.astype(np.int16))
    if color == "green":
        return ((g > 160) & (r < 110) & (b < 110)).astype(np.uint8) * 255
    return ((r > 160) & (g < 110) & (b < 110)).astype(np.uint8) * 255  # red


def _row_blocks(profile: np.ndarray, thr: float = 0.5):
    """Contiguous index blocks where profile > thr."""
    blocks, start = [], None
    for i, v in enumerate(profile):
        if v > thr and start is None:
            start = i
        elif v <= thr and start is not None:
            blocks.append((start, i - 1))
            start = None
    if start is not None:
        blocks.append((start, len(profile) - 1))
    return blocks


def find_annotation_interior(frame: np.ndarray):
    """
    The evaluation images are the app's annotated outputs: the plate bbox was
    drawn as a hollow rectangle (green = valid, red = invalid), and for valid
    reads a *filled* label with the predicted text was painted directly on top
    of the box — so label strip and box form ONE connected component.

    Recover the plate interior by row-profiling the component: fully-coloured
    row blocks are (label strip + box top border) and (box bottom border); the
    plate interior lies strictly between the last two blocks. Side borders are
    located the same way with a column profile over the interior rows.
    Everything painted (border, label, text) is excluded by construction.
    """
    for color in ("green", "red"):
        mask = _color_mask(frame, color)
        if int(mask.sum()) < 255 * 200:
            continue
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rects = [cv2.boundingRect(c) for c in contours]
        rects = [rc for rc in rects if rc[2] >= 40 and rc[3] >= 12]
        rects.sort(key=lambda rc: rc[2] * rc[3], reverse=True)
        # Multi-vehicle frames produce several annotation components; try them
        # in area order and keep the first that yields a valid box interior.
        for x, y, w, h in rects[:5]:
            found = _component_interior(frame, mask, x, y, w, h, color)
            if found is not None:
                return found
    return None


def _component_interior(frame, mask, x, y, w, h, color):
        sub = (mask[y:y + h, x:x + w] > 0)

        def longest_run(row):
            best_len = best_start = cur = start = 0
            for i, v in enumerate(row):
                if v:
                    if cur == 0:
                        start = i
                    cur += 1
                    if cur > best_len:
                        best_len, best_start = cur, start
                else:
                    cur = 0
            return best_start, best_len

        # 1) bottom border = lowest *block* of rows with long solid runs.
        #    Anti-aliased remnant rows below the true border can carry short
        #    partial runs, so the block is walked upward and its widest row
        #    defines the box columns — independent of the label above, which
        #    may be wider or narrower than the box.
        ry = h - 1
        while ry >= 0 and longest_run(sub[ry])[1] < 24:
            ry -= 1
        if ry < 0:
            return None
        bs, bl = longest_run(sub[ry])
        top_of_border = ry
        r2 = ry
        while r2 - 1 >= 0:
            s2, l2 = longest_run(sub[r2 - 1])
            if l2 < 24 or l2 < 0.5 * bl:
                break
            r2 -= 1
            if l2 > bl:
                bs, bl = s2, l2
            top_of_border = r2
        by = top_of_border          # first row of the bottom border block
        bx1, bx2 = bs, bs + bl - 1

        # 2) top border = first solid row above the bottom border within the
        #    box columns (interior rows are green only at the thin sides).
        span = max(1, bx2 - bx1 - 6)
        ty = None
        for ry in range(by - 4, -1, -1):
            frac = sub[ry, bx1 + 3:bx2 - 2].sum() / span
            if frac > 0.7:
                ty = ry
                break
        if ty is None or by - ty < 12:
            return None

        iy1, iy2 = ty + 3, by - 3
        ix1, ix2 = bx1 + 3, bx2 - 2
        if iy2 - iy1 < 8 or ix2 - ix1 < 20:
            return None
        crop = frame[y + iy1:y + iy2 + 1, x + ix1:x + ix2 + 1].copy()
        if crop.size == 0:
            return None
        return crop, [x + ix1, y + iy1, x + ix2, y + iy2], color


def crop_padded(frame, bbox, padding=15):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    pad = max(int(bw * 0.05), padding)
    if bw * (y2 - y1) < config.SMALL_PLATE_AREA_THRESHOLD:
        pad = max(pad, config.SMALL_PLATE_PADDING)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return frame[y1:y2, x1:x2].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="ANPR DATASET - Sheet1 (1).csv")
    ap.add_argument("--uploads", default="output/uploads")
    ap.add_argument("--out", default="gcd/eval_crops")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--mode", choices=["green", "yolo"], default="green",
                    help="'green': crop inside the drawn annotation rectangle "
                         "(uncontaminated); 'yolo': re-detect with the model")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gt_rows = list(csv.DictReader(open(args.gt)))
    ids = [int(r["image_id"]) for r in gt_rows]
    print(f"GT rows: {len(ids)}   mode: {args.mode}")

    model = None
    if args.mode == "yolo":
        # Same preference order as VideoPipeline: CoreML (Apple ANE) > .pt > ONNX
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
    manifest = []
    missing, no_det = [], []

    for n, iid in enumerate(ids, 1):
        path = None
        for cand in (f"{iid:03d}.jpg", f"{iid}.jpg", f"{iid:03d}.jpeg", f"{iid:03d}.png"):
            p = os.path.join(args.uploads, cand)
            if os.path.exists(p):
                path = p
                break
        if path is None:
            missing.append(iid)
            continue
        frame = cv2.imread(path)
        if frame is None:
            missing.append(iid)
            continue
        if args.mode == "green":
            found = find_annotation_interior(frame)
            if found is None:
                no_det.append(iid)
                continue
            crop, ibox, color = found
            best = {"bbox": ibox, "conf": 1.0 if color == "green" else 0.5}
        else:
            dets = detect(model, frame, args.conf)
            if not dets:
                dets = detect(model, frame, conf=0.15)  # retry low-conf before giving up
            if not dets:
                no_det.append(iid)
                continue
            best = max(dets, key=lambda d: d["conf"])
            crop = crop_padded(frame, best["bbox"])
        out_path = os.path.join(args.out, f"{iid:03d}.jpg")
        cv2.imwrite(out_path, crop)
        h, w = crop.shape[:2]
        manifest.append({
            "image_id": iid, "crop_path": out_path,
            "det_conf": round(best["conf"], 4),
            "bbox": " ".join(map(str, best["bbox"])),
            "crop_w": w, "crop_h": h,
            "aspect": round(h / max(1, w), 3),
        })
        if n % 100 == 0:
            print(f"  [{n}/{len(ids)}] crops={len(manifest)} no_det={len(no_det)} missing={len(missing)}")

    man_path = os.path.join(args.out, "manifest.csv")
    with open(man_path, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        wtr.writeheader()
        wtr.writerows(manifest)

    print(f"\ndone: {len(manifest)} crops -> {args.out}")
    print(f"missing files: {len(missing)} {missing[:20]}")
    print(f"no detection:  {len(no_det)} {no_det[:20]}")
    print(f"manifest: {man_path}")


if __name__ == "__main__":
    main()
