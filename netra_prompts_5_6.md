# Netra AI — Prompts 5 & 6

---

## PROMPT 5 — LIBRARY VERSIONS + HARDWARE

**[V1] Exact library versions** (confirmed from venv `pip freeze`):

| Library | Version |
|---|---|
| ultralytics | **8.4.13** |
| paddleocr | **3.4.0** |
| easyocr | **1.7.2** |
| torch | **2.8.0** |
| torchvision | **0.23.0** |
| opencv-python (cv2) | **4.10.0** |
| transformers | **4.46.3** |
| numpy | **2.0.2** |
| Pillow (PIL) | **11.3.0** |
| flask | **3.1.3** |

Source: `venv/bin/python3 -c "import mod; print(mod.__version__)"` — all confirmed live

---

**[V2] Python version**

**Python 3.9.6** (default, Apr 30 2025, Clang 17.0.0)

Source: `sys.version` output from venv

---

**[V3] Training hardware**

**NOT FOUND** — no training logs or scripts in the repo. The model `best.pt` was pre-trained externally. `config.py:39` sets `DEVICE = "cuda"` suggesting CUDA GPU intended for training, but the actual hardware is unknown.

Source: `config.py:39`, no `runs/` folder exists.

---

**[V4] Inference hardware**

**Apple Silicon Mac (macOS)** — confirmed by:
- `best.mlpackage` CoreML export present (Apple Neural Engine)
- `video_pipeline.py:772`: `if _sys.platform == 'darwin' and os.path.exists(coreml_path):`  → loads CoreML model preferentially
- `app.py:251`: `cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)` (AVFoundation = macOS)
- Python 3.9.6 compiled with `Clang 17.0.0 (clang-1700.0.13.5)` — Apple toolchain

Exact Mac model (M1/M2/M3/M4): **NOT FOUND** — no system info logged.

OCR runs on CPU (no CUDA on Mac). YOLO runs via CoreML on Apple Neural Engine.

Source: `video_pipeline.py:772`, `app.py:248-251`, Python version string

---

**[V5] Camera at DTU gate**

**NOT FOUND** in any config, README, or code.

From `app.py:259-261`:
```python
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
```
Frame resolution requested: **1280×720 (HD)**. Actual camera model/brand: NOT FOUND.

Source: `app.py:259-261`

---

### COPY-PASTE TABLE — Prompt 5

| Item | Value |
|---|---|
| Python version | 3.9.6 |
| PyTorch version | 2.8.0 |
| Ultralytics version | 8.4.13 |
| PaddleOCR version | 3.4.0 |
| EasyOCR version | 1.7.2 |
| OpenCV version | 4.10.0 |
| Transformers version | 4.46.3 |
| NumPy version | 2.0.2 |
| Pillow version | 11.3.0 |
| Flask version | 3.1.3 |
| Training GPU | NOT FOUND |
| Inference device | Apple Silicon Mac, CoreML (ANE) + CPU |
| Camera resolution | 1280×720 (HD) |

---

---

## PROMPT 6 — PER-STAGE LATENCY + BIKE PLATE SPLIT

### PART A — PER-STAGE LATENCY

**[L1] Is latency measured per-stage?**

YES — `video_pipeline.py` measures 4 stages synchronously in `_print_latency_report()`:

| Stage | How measured |
|---|---|
| `detect` | `time.perf_counter()` around `_detect_in_memory()` |
| `crop` | `time.perf_counter()` around `_crop_plate()` |
| `ocr` | `time.perf_counter()` around `ocr.read_numpy()` (sync video mode only) |
| `total` | Full frame wall time |

> **Important:** In the async video upload mode (`process()`), OCR runs in a `ThreadPoolExecutor` so `ocr` times are logged as `0.0`. In the **live camera** (`process_live()`) and **image upload** modes, OCR is synchronous and timed correctly.

---

**[L2] Exact timing code:**

```python
# video_pipeline.py:898-935 — async video mode (OCR not timed)
t0 = time.perf_counter()
detections = self._detect_in_memory(frame)
t_detect = time.perf_counter() - t0          # detect stage

t_crop_total = 0.0
for det in detections:
    tc0 = time.perf_counter()
    crop = self._crop_plate(frame, det["bbox"])
    t_crop_total += time.perf_counter() - tc0  # crop stage
    # OCR submitted async → not measured here

t_total = time.perf_counter() - t_frame_start
self.timings["detect"].append(t_detect)
self.timings["crop"].append(t_crop_total)
self.timings["ocr"].append(0.0)              # 0 in async mode
self.timings["total"].append(t_total)
```

```python
# video_pipeline.py:1115-1118 — sync live/image mode (OCR IS timed)
to0 = time.perf_counter()
text, is_valid, ocr_conf = self.ocr.read_numpy(
    crop, is_night=self._is_night)
t_ocr_total += time.perf_counter() - to0    # ocr stage timed here
```

**Logged values** from `output/latency_report.json` (331 frames, async video mode):

```json
{
  "frames_processed": 331,
  "detect": { "min_ms": 51.39, "avg_ms": 111.54, "max_ms": 644.52, "p95_ms": 441.34 },
  "crop":   { "min_ms": 0.0,   "avg_ms": 0.08,   "max_ms": 14.55,  "p95_ms": 0.02   },
  "ocr":    { "min_ms": 0.0,   "avg_ms": 0.0,    "max_ms": 0.0,    "p95_ms": 0.0    },
  "total":  { "min_ms": 51.39, "avg_ms": 111.63, "max_ms": 644.58, "p95_ms": 441.36 }
}
```

Source: `output/latency_report.json`, `video_pipeline.py:898-935, 1115-1118`

---

**[L3] Instrumentation code to add per-stage CSV columns:**

Add to `video_pipeline.py` in the `process()` function after line 935:

```python
# ── Per-frame latency CSV (add after timings append block) ──
import csv as _csv, os as _os
_lat_csv = _os.path.join(config.OUTPUT_DIR, "latency_per_frame.csv")
_lat_exists = _os.path.isfile(_lat_csv)
with open(_lat_csv, "a", newline="") as _lf:
    _lw = _csv.DictWriter(_lf, fieldnames=[
        "frame_idx","det_latency_ms","preproc_latency_ms",
        "ocr_latency_ms","tier2_latency_ms","formatter_latency_ms","total_ms"])
    if not _lat_exists:
        _lw.writeheader()
    _lw.writerow({
        "frame_idx": frame_idx,
        "det_latency_ms": round(t_detect * 1000, 2),
        "preproc_latency_ms": round(t_crop_total * 1000, 2),  # crop ≈ preproc
        "ocr_latency_ms": 0.0,       # populate from sync mode
        "tier2_latency_ms": 0.0,     # NOT APPLICABLE (no cascade routing)
        "formatter_latency_ms": 0.0, # add perf_counter around formatter.validate_plate()
        "total_ms": round(t_total * 1000, 2),
    })
```

For OCR timing in sync mode, wrap `read_numpy()` call:
```python
to0 = time.perf_counter()
text, is_valid, ocr_conf = self.ocr.read_numpy(crop, is_night=self._is_night)
t_ocr_ms = (time.perf_counter() - to0) * 1000
```

For formatter timing, in `InMemoryOCR.read_numpy()` wrap:
```python
tf0 = time.perf_counter()
is_valid, formatted = self._formatter.validate_plate(raw)
t_formatter_ms = (time.perf_counter() - tf0) * 1000
```

---

### PART B — BIKE PLATE SPLIT

**[B1] Exact bike plate split algorithm:**

**Trigger:** Aspect ratio of plate crop `h/w > 0.7` (tall/square = 2-line Indian bike plate).

Full algorithm in `video_pipeline.py:231-245` (`_preprocess_crop`) and `ocr_reader.py:77-95` (`preprocess_plate_image`):

```python
# video_pipeline.py:231-244
aspect_ratio = h / w if w > 0 else 0
if aspect_ratio > 0.7:            # ← TRIGGER: tall plate = bike
    mid_y = h // 2                # horizontal split at vertical midpoint
    overlap = max(int(h * 0.25), 8)  # 25% overlap band (prevents char clipping)

    top_half    = crop[0 : mid_y + overlap, :]     # top row (e.g. "MH 12")
    bottom_half = crop[mid_y - overlap : h, :]     # bottom row (e.g. "AB 1234")

    variants.append(top_half)
    variants.append(bottom_half)

    # CLAHE on each half
    top_gray = cv2.cvtColor(top_half, cv2.COLOR_BGR2GRAY)
    bot_gray = cv2.cvtColor(bottom_half, cv2.COLOR_BGR2GRAY)
    variants.append(cv2.cvtColor(clahe.apply(top_gray), cv2.COLOR_GRAY2BGR))
    variants.append(cv2.cvtColor(clahe.apply(bot_gray), cv2.COLOR_GRAY2BGR))
```

**Combining top + bottom results** (`ocr_reader.py:230-244`):
```python
# For bike plates: try combining pairs of half-text results
# Pairs are: (6,7)=Raw, (8,9)=CLAHE, (10,11)=Sharpened
if bike_plate and len(half_texts) >= 2 and self.indian_formatter:
    for i in range(0, len(half_texts) - 1, 2):
        combined = half_texts[i] + ' ' + half_texts[i + 1]
        is_valid, formatted = self.indian_formatter.validate_plate(combined)
        score = (100 + len(clean_fmt) - (diff * 2)) if is_valid else len(clean_fmt)
        if score > best_score:
            best_score = score
            best_text = formatted
```

**Split point:** Always `h // 2` (geometric midpoint). No content-aware split.
**Two OCR calls:** YES — top half and bottom half each run through OCR separately, then concatenated with a space before passing to `IndianPlateFormatter`.

---

**[B2] YOLO vehicle class or plate dimensions?**

**Purely plate-crop dimensions** — aspect ratio of the detected plate crop only.  
YOLO does not output vehicle class (the model has a single class: `license_plate`). No vehicle-level class information is used.

```python
# ocr_reader.py:33-34
aspect_ratio = h / w if w > 0 else 0
is_bike_plate = aspect_ratio > 0.7  # Tall/square = likely 2-line bike plate
```

Source: `ocr_reader.py:33-34`, `video_pipeline.py:231-232`

---

**[B3] Sample bike plate image path**

From `ANPR DATASET - Sheet1.csv`: Bikes are image_ids 12, 15, 18 (BIKE type) and 72, 150, 203, 244, 304, 366 (SCOOTY).

Corresponding files in `output/uploads/`:
- `output/uploads/012.jpg` — `DL5SCF2364` (BIKE)
- `output/uploads/015.jpg` — `DL11ST8892` (BIKE)
- `output/uploads/072.jpg` — `DL11G7264` (SCOOTY)

Before split: full tall crop with both lines visible.  
After split: top half → state+district code; bottom half → series+number.  
Combined: `IndianPlateFormatter.validate_plate(top + " " + bottom)`.

Source: `ANPR DATASET - Sheet1.csv:13,16,73`, `output/uploads/`

---

### COPY-PASTE TABLE — Prompt 6

| Item | Value |
|---|---|
| Detection latency avg | 111.54 ms/frame |
| Detection latency P95 | 441.34 ms/frame |
| Detection latency min | 51.39 ms/frame |
| Crop latency avg | 0.08 ms/frame |
| OCR latency (async mode) | 0.0 ms (async — not measured) |
| OCR latency (sync mode) | Measured via `perf_counter` in `process_live()` |
| Formatter latency | NOT measured (needs instrumentation) |
| Bike plate trigger | `aspect_ratio = h/w > 0.7` |
| Split point | `h // 2` (geometric midpoint) |
| Overlap band | `max(int(h × 0.25), 8)` pixels |
| Two OCR calls? | YES — top half + bottom half separately |
| Combination method | String concat with space → `validate_plate(top + " " + bottom)` |
| Vehicle class used? | NO — plate dimensions only |
