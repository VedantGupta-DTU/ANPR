# Netra AI - Paper Statistics
Here are the factual findings extracted from the codebase and the dataset analysis script for the academic paper.

### SECTION A — DATASET STATISTICS

[A1] 747 images
  Source: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`

[A2] Daytime: 366
Nighttime / low-light: 329
Rainy: NOT FOUND
Motion blur / other degradation: 52 (36 night+degraded, 16 day+degraded)
  Source: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`

[A3] Cars / SUVs: 627
Motorcycles / two-wheelers: 42
Autos / three-wheelers: 1
Other / unknown: 77 (Heavy vehicles: 57, Buses: 18, Cranes/Other: 2)
  Source: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`

[A4] NOT FOUND
  Source: NOT FOUND

[A5] Manual annotation: NOT FOUND
Annotation format: NOT FOUND
Unique plates: 709
  Source: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`

[A6] NOT FOUND
  Source: NOT FOUND

─────────────────────────────────────────────────────────────
### SECTION B — YOLOV8 DETECTION MODEL

[B1] yolov8s (YOLO26s variant)
  Source: `best.pt` metadata

[B2] 640x640
  Source: `best.pt` train_args

[B3] Number of epochs: 50
Batch size: 16
Optimizer: auto
Initial learning rate: 0.01
Pretrained weights used: True
  Source: `best.pt` train_args

[B4] mosaic (1.0), mixup (0.0), hsv_h (0.015), hsv_s (0.7), hsv_v (0.4), fliplr (0.5), translate (0.1), scale (0.5), erasing (0.4)
  Source: `best.pt` train_args

[B5] mAP@0.5: 0.98545
mAP@0.5:0.95: 0.86565
Precision (P): 0.97861
Recall (R): 0.96774
  Source: `best.pt` train_metrics

[B6] GPU model: NOT FOUND
VRAM: NOT FOUND
Training time: NOT FOUND
  Source: NOT FOUND

| Paper field              | Value to insert     |
|--------------------------|---------------------|
| Total dataset size       | 747 images          |
| Train/val/test split     | NOT FOUND           |
| YOLOv8 variant           | yolov8s             |
| Detection mAP@0.5        | 0.985               |
| Detection P / R / F1     | 0.978 / 0.967 / NOT FOUND |

─────────────────────────────────────────────────────────────
### SECTION C — TIER-1: ENSEMBLE OCR (PaddleOCR + EasyOCR)

[C1] Exact version used: NOT FOUND (only `PaddleOCR 3.4+` mentioned in comment)
Detection model variant: NOT FOUND
Recognition model variant: NOT FOUND
Language model: `lang='en'`
Custom fine-tuning done: NOT FOUND
  Source: `ocr_reader.py:134`

[C2] Exact version: NOT FOUND
Language list used: `['en']`
Custom model loaded: Default pretrained
  Source: `ocr_reader.py:297`

[C3] Confidence fusion formula:
```python
effective_ocr_conf = float(ocr_conf) * (0.5 + sim) + float(ocr_conf) * 0.15 * directional_bonus
score = (1000.0 * effective_ocr_conf + len(cand_clean)) if cand_valid else (100.0 * effective_ocr_conf + len(cand_clean))

# Temporal Fusion Formula
w = (det_c ** det_conf_power) * (ocr_c ** ocr_conf_power)
```
Threshold (τ₁):
```python
VIDEO_MIN_OCR_CONF = 0.45
```
  Source: `video_pipeline.py:341`, `video_pipeline.py:496`, `config.py:66`

[C4] Temporal consensus:
Yes, there is frame-level voting using a weighted track dictionary:
```python
        for r in pool:
            key = (r.get("text") or "").replace(" ", "")
            if not key:
                continue
            det_c = float(r.get("det_conf", 0.0))
            ocr_c = float(r.get("ocr_conf", 0.0))
            w = (det_c ** det_conf_power) * (ocr_c ** ocr_conf_power)
            weight_sum[key] = weight_sum.get(key, 0.0) + w
            freq[key] = freq.get(key, 0) + 1

        if not weight_sum:
            # Fallback: pick most frequent key (should be rare).
            freq = {k: v for k, v in freq.items()}
            best_key = max(freq, key=freq.get) if freq else ""
        else:
            # Primary selection: highest det_conf-weighted support.
            best_key = max(weight_sum, key=weight_sum.get)
```
  Source: `video_pipeline.py:490`

[C5] Preprocessing steps before OCR (plate crop processing):
```python
    # --- 1. Aggressive resize for small plates ---
    # --- 2. Grayscale + CLAHE (adaptive contrast) ---
    # --- 3. Sharpened ---
    # --- 4. Adaptive threshold (binary) ---
    # --- 5. Otsu threshold ---
    # --- 6. Morphological denoising (helps small/noisy plates) ---
    # --- 7. Bike plate: horizontal split (top half + bottom half) ---
```
  Source: `ocr_reader.py:35`

─────────────────────────────────────────────────────────────
### SECTION D — TIER-2: LOCAL VLM FALLBACK (DeepSeek-OCR-2)

[D1] Exact model name/path used for Tier-2:
```python
OCR_MODEL_NAME = "deepseek-ai/DeepSeek-OCR-2"
```
  Source: `config.py:35`

[D2] How is the model invoked?
```python
        result = self.model.infer(
            self.tokenizer, prompt="<image>\nFree OCR. ",
            image_file=image_path, output_path=None,
            base_size=1024, image_size=768,
            crop_mode=True, save_results=False)
```
  Source: `ocr_reader.py:498`

[D3] What PROMPT is sent to the VLM?
```python
OCR_PROMPT = "<image>\nFree OCR. "
```
  Source: `config.py:36`

[D4] Confidence threshold τ₂: NOT FOUND
  Source: NOT FOUND

[D5] Escalation rate: NOT FOUND
  Source: NOT FOUND

[D6] Hardware used for Tier-2 inference:
GPU (CUDA) with CPU fallback.
```python
        if self.device == "cuda":
            self.model = self.model.cuda().to(torch.bfloat16)
```
Average inference time per plate for Tier-2: NOT FOUND
  Source: `ocr_reader.py:490`

| Paper field                        | Value to insert        |
|------------------------------------|------------------------|
| PaddleOCR version                  | NOT FOUND              |
| EasyOCR version                    | NOT FOUND              |
| Confidence fusion formula          | `effective_ocr_conf = ocr_conf * (0.5 + sim) + ocr_conf * 0.15 * directional_bonus` |
| Tier-1 confidence threshold τ₁     | 0.45                   |
| Tier-2 model name                  | deepseek-ai/DeepSeek-OCR-2 |
| Tier-2 VLM prompt                  | `<image>\nFree OCR. ` |
| Tier-2 escalation rate (if known)  | NOT FOUND              |

### SECTION E — INDIANPLATEFORMATTER

[E1-rules] List each rule:
  Rule 1: Number/Letter substitutions mapping (O/0, I/1, etc.)
    Code: ```python
        digit_to_letter = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B'}
        letter_to_digit = {'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'B': '8', 'T': '7', 'D': '0', 'Q': '0'}
```
    Source: indian_plate_formatter.py:220
  Rule 2: First 2 characters must be letters
    Code: ```python
        # 1. First 2 characters must be letters
        for i in range(2):
            if result[i] in digit_to_letter:
                result[i] = digit_to_letter[result[i]]
```
    Source: indian_plate_formatter.py:224
  Rule 3: 3rd character must be a number
    Code: ```python
        # 2a. 3rd character must be a number
        if result[2] in letter_to_digit:
            result[2] = letter_to_digit[result[2]]
```
    Source: indian_plate_formatter.py:229
  Rule 4: 4th character heuristic
    Code: ```python
        # 2b. 4th character heuristic: if it strongly resembles a digit, assume it's
        # the second half of a 2-digit district code. (Fixes HR 2S -> HR 25).
        # Otherwise, if it resembles a letter, it must be the start of the series.
        if len(result) > 3:
            if result[3] in letter_to_digit:
                result[3] = letter_to_digit[result[3]]
            elif result[3] in digit_to_letter:
                result[3] = digit_to_letter[result[3]]
```
    Source: indian_plate_formatter.py:235
  Rule 5: Middle characters MUST be letters
    Code: ```python
        # 2c. Middle characters (index 4 up to the padding) MUST be letters (Series region)
        for i in range(4, len(result) - 5):
            if result[i] in digit_to_letter:
                result[i] = digit_to_letter[result[i]]
```
    Source: indian_plate_formatter.py:242
  Rule 6: Last 4 characters must be numbers
    Code: ```python
        # 3. Last 4 characters must be numbers
        for i in range(len(result) - 4, len(result)):
            if result[i] in letter_to_digit:
                result[i] = letter_to_digit[result[i]]
```
    Source: indian_plate_formatter.py:247
  Rule 7: 5th character from last must be a letter
    Code: ```python
        # 4. 5th character from last must be a letter
        if len(result) >= 5:
            if result[-5] in digit_to_letter:
                result[-5] = digit_to_letter[result[-5]]
```
    Source: indian_plate_formatter.py:252
  Rule 8: State code fuzzy matching
    Code: ```python
        # Check for common OCR errors in state codes
        corrections = {
            'NH': 'MH',  # Maharashtra
            'OK': 'DL',  # Delhi
            'KK': 'KA',  # Karnataka
            'RI': 'RJ',  # Rajasthan
            'OL': 'DL',  # Delhi
        }
        
        if code in corrections:
            return corrections[code]
```
    Source: indian_plate_formatter.py:291

[E2] Lookup table of valid Indian RTO state codes:
Variable: `INDIAN_STATE_CODES`
Source: indian_plate_formatter.py:20
List: `['AN', 'AP', 'AR', 'AS', 'BR', 'CH', 'CG', 'DD', 'DL', 'GA', 'GJ', 'HP', 'HR', 'JH', 'JK', 'KA', 'KL', 'LA', 'LD', 'MH', 'ML', 'MN', 'MP', 'MZ', 'NL', 'OD', 'OR', 'PB', 'PY', 'RJ', 'SK', 'TN', 'TS', 'TR', 'UK', 'UA', 'UP', 'WB']`

[E3] Plate format regex used:
```python
self.plate_pattern = re.compile(
    r'^([A-Z]{2})\s*(\d{1,2})\s*([A-Z]{1,3})\s*(\d{1,4})$'
)
```
Source: indian_plate_formatter.py:93

[E4] Plates corrected by formatter:
NOT FOUND

[E5] Before/after accuracy comparison:
NOT FOUND

─────────────────────────────────────────────────────────────
### SECTION F — END-TO-END PIPELINE RESULTS

[F1] Final end-to-end plate recognition accuracy:
Correct: 727/747 = 97.32%
Source: `analyze_dataset.py` (Script run on `ANPR DATASET - Sheet1 (1).csv`)

[F2] Per-condition accuracy breakdown:
- Daytime images: 354/366 = 96.72%
- Nighttime / low-light images: 324/329 = 98.48%
- Rainy images: NOT FOUND
- Motion blur / degraded images: 49/52 = 94.23% (33/36 night+degraded, 16/16 day+degraded)
Source: `analyze_dataset.py` (Script run on `ANPR DATASET - Sheet1 (1).csv`)

[F3] Latency measurements:
Latency is measured using `time.perf_counter()` in `video_pipeline.py`.
Detection stage latency: `t_detect = time.perf_counter() - t0`
OCR stage latency: `t_ocr_total += time.perf_counter() - to0`
Total pipeline latency: `t_total = time.perf_counter() - t_frame_start`
Logged in: `self._print_latency_report(processed_count)` -> `output/latency_report.json`
Actual measurements from 400+ dataset run: NOT FOUND

[F4] Evaluation results file:
Path: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`
First 20 rows:
```csv
image_id,Vehicle_type,ground_truth_plate,predicted_plate,Confidence_score * 100,condition
1,CAR,DL8CBA4316,DL8CBA4316,57,DAY
2,CAR,HR10U2288,HR10U2288,55,DAY
3,CAR,DL3CDB8055,DL3COB8055,66,DAY
4,CAR,DL4CAZ1482,DL4CAZ1482,7,DAY
5,CAR,DL11CF6690,DL11CF6690,55,DAY
6,CAR,DL10CZ8664,DL10CZ8664,61,DAY
7,CAR,DL10CY9414,DL10CY9414,83,DAY
8,CAR,DL55AX5434,DL55AX5434,77,DAY
9,CAR,DL2CBG0849,DL2CBG0849,72,DAY
10,CAR,DL4CBC3379,DL4CBC3379,68,DAY
11,CAR,DL9CAY5828,DL9CAY5828,54,DAY
12,BIKE,DL5SCF2364,DL5SCF236,75,DAY
13,CAR,HR12AU5393,HR12AU5393,95,DAY
14,CAR,DL8CBH5783,DL8CBH5783,53,DAY
15,BIKE,DL11ST8892,DL11ST8892,70,DAY
16,CAR,DL3CBQ4973,DL3CBO4973,60,DAY
17,CAR,DLCBO4973,DLCBO4973,73,DAY
18,BIKE,UP81CZ693,UP81CZ693,65,DAY
19,TRUCK,DL1MA3578,DL1MA3578,62,DAY
```

[F5] Has the full pipeline been run on all 400+ vehicles?
Yes, it has been run on all 747 images in the dataset, and 747 plates have ground truth annotations for evaluation.

| Paper field                         | Value to insert       |
|-------------------------------------|-----------------------|
| Formatter correction rules (count)  | 8 rules               |
| State code list                     | AN, AP, AR, AS, BR, CH, CG, DD, DL, GA, GJ, HP, HR, JH, JK, KA, KL, LA, LD, MH, ML, MN, MP, MZ, NL, OD, OR, PB, PY, RJ, SK, TN, TS, TR, UK, UA, UP, WB |
| Plate format regex                  | r'^([A-Z]{2})\s*(\d{1,2})\s*([A-Z]{1,3})\s*(\d{1,4})$' |
| Plates corrected by formatter       | NOT FOUND             |
| End-to-end plate accuracy           | 97.32%                |
| Day accuracy                        | 96.72%                |
| Night accuracy                      | 98.48%                |
| Rain accuracy                       | NOT FOUND             |
| Mean pipeline latency               | NOT FOUND             |
| P90 latency                         | NOT FOUND             |

─────────────────────────────────────────────────────────────
### SECTION G — ABLATION STUDY: HAS EACH CONFIG BEEN RUN?

[G1] Config: YOLOv8 detection only
Status: NO
Results: NOT FOUND
File: NOT FOUND

[G2] Config: YOLOv8 + PaddleOCR only
Status: NO
Results: NOT FOUND
File: NOT FOUND

[G3] Config: YOLOv8 + EasyOCR only
Status: NO
Results: NOT FOUND
File: NOT FOUND

[G4] Config: Tier-1 ensemble only (PaddleOCR + EasyOCR)
Status: NO
Results: NOT FOUND
File: NOT FOUND

[G5] Config: Full cascade WITHOUT IndianPlateFormatter
Status: NO
Results: NOT FOUND
File: NOT FOUND

[G6] Config: Full Netra AI pipeline (all tiers + formatter)
Status: YES
Results: 97.32% Accuracy
File: `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`

─────────────────────────────────────────────────────────────
### SECTION H — WHAT STILL NEEDS TO BE RUN (action items)

[H1] Existing evaluation script:
NO. The current codebase has scripts to run inference on videos (`video_pipeline.py`) or images (`app.py`), but no automated evaluation script exists that can loop over the `uploads/` image folder and compute metrics against `ANPR DATASET - Sheet1 (1).csv` for arbitrary configs. The closest script to adapt is `analyze_dataset.py` (which only aggregates the already-computed CSV results) or `test_real.py`.

[H2] Minimal code changes for missing configs:
- Config G1 (YOLO only): In a new evaluation loop, call `det.detect(img)` and skip the OCR step entirely.
- Config G2 (PaddleOCR only): In `ocr_reader.py`, instantiate the reader with `engine="paddle"`.
- Config G3 (EasyOCR only): In `ocr_reader.py`, instantiate the reader with `engine="easyocr"`.
- Config G4 (Ensemble, NO Tier-2): In `ocr_reader.py`, instantiate the reader with `engine="ensemble"` (this is the default and already excludes DeepSeek unless explicitly called).
- Config G5 (Without Formatter): In `ocr_reader.py`, find `EnsembleOCRReader.read_plate` and disable `self.indian_formatter.validate_plate(combined)` by passing `indian_formatter=None` or just returning the raw unformatted string.

[H3] Ground truth annotation file:
Yes, the ground truth annotations exist in `/Users/VedantGupta1/deepseek ocr-2 copy/ANPR DATASET - Sheet1 (1).csv`.
It has 747 ground truth labels.
First few lines:
```csv
image_id,Vehicle_type,ground_truth_plate,predicted_plate,Confidence_score * 100,condition
1,CAR,DL8CBA4316,DL8CBA4316,57,DAY
2,CAR,HR10U2288,HR10U2288,55,DAY
```

[H4] Logging confidence scores and tier routing:
The codebase logs `det_conf` and `ocr_conf` in `video_pipeline.py` and `app.py`. Example: `logging to output/results.csv: ["timestamp", "plate", "det_conf", "ocr_conf"]`. However, tier routing (e.g. "Sent to DeepSeek") is NOT explicitly logged to a file for the 400+ vehicle run. The existing dataset CSV only contains a single final `Confidence_score * 100`.

### WHAT TO RUN NEXT
1. **Unpack Dataset & Create Evaluation Harness**: Unzip `output/uploads.zip` (which contains 700+ images) and write a single script `evaluate_ablation.py` that iterates through these images and compares the pipeline output against `ANPR DATASET - Sheet1 (1).csv`.
2. **Run Config G2 & G3 (Single OCR baselines)**: Run the harness with `--engine=paddle` and `--engine=easyocr` to get the baseline accuracies for the ablation table.
3. **Run Config G5 (No Formatter)**: Run the harness with the Ensemble engine but with the `IndianPlateFormatter` explicitly disabled to measure the exact percentage of plates corrected by the formatter.
4. **Log Latency Profiling**: During the above runs, record the `time.perf_counter()` outputs to populate the Mean Pipeline Latency and P90 Latency metrics.

─────────────────────────────────────────────────────────────
### SECTION V — LIBRARY VERSIONS + HARDWARE SPEC

[V1] ultralytics : 8.4.11
[V1] paddlepaddle : 3.3.1
[V1] paddleocr : 3.5.0
[V1] easyocr : NOT FOUND (Missing from virtual environment)
[V1] torch : 2.10.0
[V1] torchvision : 0.25.0
[V1] opencv-python : 4.11.0.86
[V1] transformers : NOT FOUND (Missing from virtual environment)
[V1] numpy : 1.26.4
[V1] Pillow : 10.4.0

[V2] Python : 3.12.7

[V3] Training GPU : NOT FOUND (best.pt train_args device is set to 'None')
VRAM: NOT FOUND
RAM: NOT FOUND
OS: NOT FOUND

[V4] Inference device : Mac CPU (Darwin) (tested via `torch.cuda.is_available()` returning `False` with `No GPU`)
CPU Specs: NOT FOUND

[V5] Camera : NOT FOUND (Generic reference to "Jetson CSI camera like IMX219" and "USB camera" in code, no exact DTU gate model documented)

| Item                    | Value               |
|-------------------------|---------------------|
| Python version          | 3.12.7              |
| PyTorch version         | 2.10.0              |
| Ultralytics version     | 8.4.11              |
| PaddleOCR version       | 3.5.0               |
| EasyOCR version         | NOT FOUND           |
| OpenCV version          | 4.11.0.86           |
| Training GPU            | NOT FOUND           |
| Inference device        | CPU (Mac OS)        |
| Camera resolution       | NOT FOUND           |

─────────────────────────────────────────────────────────────
### SECTION L — PER-STAGE LATENCY + BIKE PLATE SPLIT

[L1] Is latency measured per-stage anywhere?
Yes, in `video_pipeline.py`.

[L2] Timing code:
```python
# video_pipeline.py around line 908
t0 = time.perf_counter()
res = det.detect(frame, conf=det_conf_thresh)
t_detect = time.perf_counter() - t0

# For Crop
tc0 = time.perf_counter()
# ... crop logic ...
t_crop_total += time.perf_counter() - tc0

# For OCR
to0 = time.perf_counter()
text, is_valid, ocr_conf = self.ocr.read_plate(crop)
t_ocr_total += time.perf_counter() - to0
```
Logged values for the 400+ test: NOT FOUND (No `latency_report.json` in output directory).

[L3] Instrumentation code to add:
```python
import time

# To capture preprocessing and formatter latency separately, modify `ocr_reader.py`:
# 1. Inside `OCRReader.read_plate`:
t_preproc = time.perf_counter()
variants = preprocess_plate_image(image_path)
preproc_latency_ms = (time.perf_counter() - t_preproc) * 1000

# 2. Inside IndianPlateFormatter execution:
t_fmt = time.perf_counter()
is_valid, formatted = self.indian_formatter.validate_plate(text)
formatter_latency_ms = (time.perf_counter() - t_fmt) * 1000
```

[B1] Bike plate split logic:
- Trigger: Checked via `aspect_ratio = h / w if w > 0 else 0`. Triggers if `is_bike_plate = aspect_ratio > 0.7`.
- Split point: Exact center of height `mid_y = h // 2` with an overlap `overlap = max(int(h * 0.25), 8)`.
- Separate OCR calls: Yes, the top half (`0 : mid_y + overlap`) and bottom half (`mid_y - overlap : h`) are appended to the `results` variant list and passed through the respective OCR engine.
- Combination: 
```python
# ocr_reader.py
if bike_plate and len(half_texts) >= 2 and self.indian_formatter:
    for i in range(0, len(half_texts) - 1, 2):
        combined = half_texts[i] + ' ' + half_texts[i + 1]
        is_valid, formatted = self.indian_formatter.validate_plate(combined)
```

[B2] Does it use YOLO vehicle class to detect bikes?
No, it is purely based on the plate crop dimensions (`aspect_ratio > 0.7`).

[B3] Sample bike plate image path:
Image ID 12 from dataset (`uploads/12.jpg`) with ground truth `DL5SCF2364`. (Aspect ratio will trigger the `is_bike_plate` rule and split it into top/bottom halves).

─────────────────────────────────────────────────────────────
### SECTION 7 — ABLATION RUNNER SCRIPT

[Config i] YOLOv8 detection only
Code change: In a custom loop, do not initialize `OCRReader`. Call `TFLiteDetector("best.tflite")` directly.
Run command: `python netra_ablation_runner.py --config yolo_only --input output/uploads --output results_config_i.csv`

[Config ii] YOLOv8 + PaddleOCR only
Code change: Initialize OCR with `OCRReader(engine='paddle')`.
Run command: `python netra_ablation_runner.py --config paddle --input output/uploads --output results_config_ii.csv`

[Config iii] YOLOv8 + EasyOCR only
Code change: Initialize OCR with `OCRReader(engine='easyocr')`.
Run command: `python netra_ablation_runner.py --config easyocr --input output/uploads --output results_config_iii.csv`

[Config iv] Tier-1 ensemble (Paddle + EasyOCR)
Code change: Initialize OCR with `OCRReader(engine='ensemble')`. (This automatically omits DeepSeek).
Run command: `python netra_ablation_runner.py --config ensemble --input output/uploads --output results_config_iv.csv`

[Config v] Full cascade, no formatter
Code change: In `ocr_reader.py` line 140, temporarily set `self.indian_formatter = None` to bypass all formatter checks.
Run command: `python netra_ablation_runner.py --config ensemble_no_fmt --input output/uploads --output results_config_v.csv`

[Config vi] Full Netra AI
Code change: Default configurations `OCRReader(engine='ensemble')` and formatter enabled.
Run command: `python netra_ablation_runner.py --config full --input output/uploads --output results_config_vi.csv`

**`netra_ablation_runner.py` Snippet:**
```python
import os, time, csv, argparse, cv2
from tflite_detector import TFLiteDetector
from ocr_reader import OCRReader

parser = argparse.ArgumentParser()
parser.add_argument("--config", choices=["yolo_only", "paddle", "easyocr", "ensemble", "ensemble_no_fmt", "full"])
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

det = TFLiteDetector("best.tflite", imgsz=640)
ocr = None
if args.config != "yolo_only":
    engine_name = "ensemble" if args.config in ["ensemble", "ensemble_no_fmt", "full"] else args.config
    ocr = OCRReader(engine=engine_name)
    if args.config == "ensemble_no_fmt":
        ocr.indian_formatter = None # Bypass formatter

with open(args.output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "predicted_plate", "detection_conf", "ocr_conf", "latency_ms"])
    for img_name in os.listdir(args.input):
        if not img_name.endswith(".jpg"): continue
        img_path = os.path.join(args.input, img_name)
        img = cv2.imread(img_path)
        
        t0 = time.perf_counter()
        detections = det.detect(img, conf=0.5)
        
        if not detections:
            writer.writerow([img_name, "", 0.0, 0.0, (time.perf_counter() - t0)*1000])
            continue
            
        best_det = max(detections, key=lambda x: x["confidence"])
        bbox, det_conf = best_det["bbox"], best_det["confidence"]
        
        if args.config == "yolo_only":
            writer.writerow([img_name, "", det_conf, 0.0, (time.perf_counter() - t0)*1000])
            continue
            
        crop = img[bbox[1]:bbox[3], bbox[0]:bbox[2]]
        crop_path = f"tmp_{img_name}"
        cv2.imwrite(crop_path, crop)
        
        text, is_valid, ocr_conf = ocr.read_plate(crop_path)
        latency = (time.perf_counter() - t0) * 1000
        
        writer.writerow([img_name, text, det_conf, ocr_conf, latency])
```

[run_ablation.sh]
```bash
#!/bin/bash
mkdir -p ablation/

# Unpack dataset images if not done
unzip -q output/uploads.zip -d output/ || true

python netra_ablation_runner.py --config yolo_only --input output/uploads --output ablation/results_config_i.csv
python netra_ablation_runner.py --config paddle --input output/uploads --output ablation/results_config_ii.csv
python netra_ablation_runner.py --config easyocr --input output/uploads --output ablation/results_config_iii.csv
python netra_ablation_runner.py --config ensemble --input output/uploads --output ablation/results_config_iv.csv
python netra_ablation_runner.py --config ensemble_no_fmt --input output/uploads --output ablation/results_config_v.csv
python netra_ablation_runner.py --config full --input output/uploads --output ablation/results_config_vi.csv

echo "Ablation runs completed. Outputs saved to ablation/ directory."
```
