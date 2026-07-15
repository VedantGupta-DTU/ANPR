# Netra AI — Research Paper Data Extraction
## Prompts 1 & 2 (Sections A, B, C, D)

---

## PROMPT 1 — SECTION A: DATASET STATISTICS

**[A1] Total dataset size**
**402 image frames** (CSV has 403 rows including header; row 350 repeats image_id 249).

Source: `ANPR DATASET - Sheet1.csv` — 402 data rows

---

**[A2] Images per condition**

| Condition | Count |
|-----------|-------|
| DAY | 366 |
| NIGHT | 17 |
| BLURRED | 14 |
| NIGHT BLURRED | 1 |
| LOW LIGHT | 2 |
| MISSED | 1 |
| MISSED/BLURRED | 1 |
| **Total** | **402** |

> [!NOTE]
> Condition labels are present in the CSV `condition` column. There is no separate "Rainy" or "Motion Blur" category — blur is tagged as BLURRED. Night+Low Light combined = **20 images (4.98%)**.

Source: `ANPR DATASET - Sheet1.csv`, column `condition`

---

**[A3] Images per vehicle type**

| Vehicle Type | Count |
|---|---|
| CAR / SUV | 315 |
| SEMITRUCK | 37 |
| TRUCK | 20 |
| BUS | 18 |
| SCOOTY (two-wheeler) | 6 |
| BIKE (two-wheeler) | 3 |
| CRANE | 2 |
| AUTO (three-wheeler) | 1 |

> **Cars/SUVs: 315 | Two-wheelers: 9 | Three-wheelers: 1 | Other (buses, trucks, cranes): 77**

Source: `ANPR DATASET - Sheet1.csv`, column `Vehicle_type`

---

**[A4] Train / Val / Test split**

**NOT FOUND.** The CSV is a pure evaluation set — no train/val/test split is recorded. The 402-entry CSV represents the complete evaluation corpus. Training was done on a custom annotated subset (see B3), but exact split numbers are not stored in any config/log file.

Source: All config files, `DOCUMENTATION.md`, `README.md` checked — no split found.

---

**[A5] Annotation format & unique plates**

- **Annotation format:** YOLO `.txt` format (inferred from `best.pt` YOLOv8 model and ultralytics training convention). No separate annotation folder found in the repo — model was trained externally and `best.pt` placed in root.
- **Manual annotation:** NOT FOUND explicitly, but YOLO custom model (`best.pt`) requires manual YOLO-format bounding box annotations.
- **Unique ground truth plates:** **372 unique plates** in the 402-entry evaluation CSV.

Source: `ANPR DATASET - Sheet1.csv` (372 unique values in `ground_truth_plate`)

---

**[A6] Frame sampling strategy**

**NOT FOUND** in the codebase for the evaluation dataset. The 402 images appear to be manually captured still-frames at the DTU campus gate (each image is one vehicle visit). For video inference, `config.py` sets:

```python
VIDEO_FRAME_SKIP = 1  # Process every frame for live — don't miss cars
```

Source: `config.py:44`

---

## PROMPT 1 — SECTION B: YOLOV8 DETECTION MODEL

**[B1] YOLOv8 variant**

**NOT FOUND explicitly** — the model file is `best.pt` (20,310,981 bytes ≈ 20.3 MB). File size maps to **yolov8s** (small variant, ~22 MB). yolov8n is ~6 MB, yolov8m is ~52 MB. The ONNX export (`best.onnx`) is 38.2 MB (FP32) and `best_int8.onnx` is 9.99 MB (INT8 quantized), consistent with a small model.

Source: File sizes of `best.pt` (20,310,981 B), `best.onnx` (38,167,417 B)

---

**[B2] Input resolution**

**640 × 640**

```python
YOLO_IMGSZ = 640   # config.py:18
```

Source: `config.py:18`

---

**[B3] Training hyperparameters**

**NOT FOUND.** No training script, `runs/` folder, or YAML training config exists in the repository. The model was pre-trained externally and `best.pt` was dropped into the project root.

Source: Entire project tree searched — no `runs/`, no `train.py`, no `data.yaml`, no `hyp.yaml`

---

**[B4] Augmentations**

**NOT FOUND** — no training YAML present. Standard YOLOv8 defaults include mosaic, HSV jitter, flips, and copy-paste.

Source: NOT FOUND

---

**[B5] Detection evaluation metrics**

**NOT FOUND** — no `results.csv`, no mAP log. The `latency_report.json` only contains timing data, not mAP metrics.

From `output/latency_report.json`:
```json
{
  "frames_processed": 331,
  "detect": {
    "min_ms": 51.39,
    "avg_ms": 111.54,
    "max_ms": 644.52,
    "p95_ms": 441.34
  }
}
```

mAP@0.5, mAP@0.5:0.95, Precision, Recall: **NOT FOUND**

Source: `output/latency_report.json`

---

**[B6] Training hardware**

**NOT FOUND.** No training logs exist. Inference hardware (macOS, Apple Silicon — inferred from CoreML export `best.mlpackage` and `sys.platform == 'darwin'` branch in `video_pipeline.py:772`).

Source: `config.py:39` (`DEVICE = "cuda"`), `video_pipeline.py:772`

---

### COPY-PASTE TABLE — Prompt 1

| Paper field | Value to insert |
|---|---|
| Total dataset size | 402 images |
| Daytime images | 366 (91.0%) |
| Nighttime images | 17 (4.2%) |
| Low-light images | 2 (0.5%) |
| Blurred images | 14 (3.5%) |
| Cars / SUVs | 315 (78.4%) |
| Two-wheelers | 9 (2.2%) |
| Buses + Trucks | 55 (13.7%) |
| Unique GT plates | 372 |
| Train/val/test split | NOT FOUND |
| YOLOv8 variant | yolov8s (inferred from file size) |
| Input resolution | 640 × 640 |
| Detection mAP@0.5 | NOT FOUND |
| Detection P / R / F1 | NOT FOUND |
| Avg detection latency | 111.54 ms/frame |
| P95 detection latency | 441.34 ms/frame |

---

---

## PROMPT 2 — SECTION C: TIER-1 ENSEMBLE OCR

**[C1] PaddleOCR**

- **Version:** NOT FOUND exactly — `requirements.txt` does not pin PaddleOCR. Comment says "PaddleOCR 3.4+" in `ocr_reader.py:121`.
- **Detection model:** NOT FOUND (default DB detector)
- **Recognition model:** NOT FOUND (default CRNN/SVTR)
- **Language:** `en`
- **Custom fine-tuning:** NO — loaded with default pretrained weights

```python
# ocr_reader.py:135
self.ocr = PaddleOCR(lang='en')
```

Source: `ocr_reader.py:121,135`

---

**[C2] EasyOCR**

- **Version:** NOT FOUND — not pinned in `requirements.txt`
- **Language list:** `['en']`
- **Custom model:** NO — default pretrained

```python
# ocr_reader.py:308
self.reader = easyocr.Reader(self.languages, gpu=torch.cuda.is_available())
```

Source: `ocr_reader.py:297,308`

---

**[C3] Confidence fusion formula**

The ensemble uses a **priority-based selection** (NOT a multiplicative/weighted blend). The exact selection logic:

```python
# ocr_reader.py:414-432 — EnsembleOCRReader.read_plate()
if paddle_result.get('is_valid') and not easy_result.get('is_valid'):
    return paddle_result['formatted']
elif easy_result.get('is_valid') and not paddle_result.get('is_valid'):
    return easy_result['formatted']
elif paddle_result.get('is_valid') and easy_result.get('is_valid'):
    # Both valid — prefer PaddleOCR (generally more accurate)
    return paddle_result['formatted']
else:
    # Neither valid — pick the one with more alphanumeric chars
    p_len = len(paddle_result.get('formatted', '').replace(' ', ''))
    e_len = len(easy_result.get('formatted', '').replace(' ', ''))
    if p_len > 15 and e_len > 15:
        return "UNREADABLE"
    if p_len >= e_len:
        return paddle_result.get('formatted', 'UNREADABLE')
    return easy_result.get('formatted', 'UNREADABLE')
```

In `video_pipeline.py`, `InMemoryOCR` uses a **score-based fusion** per preprocessing variant:

```python
# video_pipeline.py:461-464
score = (
    (1000.0 * effective_ocr_conf + len(cand_clean)) if cand_valid
    else (100.0 * effective_ocr_conf + len(cand_clean))
)
```

Where:
```python
# video_pipeline.py:459
effective_ocr_conf = float(ocr_conf) * (0.5 + sim) + float(ocr_conf) * 0.15 * directional_bonus
```

**Confidence threshold τ₁ (Tier-2 trigger):** The system does NOT implement a Tier-2 escalation threshold in the production pipeline. DeepSeek OCR-2 is selected automatically only when CUDA GPU is available (`pipeline.py:44-49`). There is no `conf_threshold`/`tau`/`MIN_CONF` variable that routes low-confidence plates to DeepSeek.

Source: `ocr_reader.py:404-432`, `video_pipeline.py:459-464`, `pipeline.py:43-49`

---

**[C4] Temporal consensus**

YES — implemented in `video_pipeline.py`. Multi-frame voting across plate tracks:

```python
# video_pipeline.py:515-601 — _consensus_vote()
# Groups plates by cleaned length, picks most popular length group,
# votes per character position using cumulative OCR-confidence weights.
# Confusable chars (D/Q/O) are merged into voting groups.

# Per-character weighted vote:
for plate, conf in group:
    ch = plate[pos]
    char_votes[ch] = char_votes.get(ch, 0.0) + conf
    char_peak[ch] = max(char_peak.get(ch, 0.0), conf)
```

**Frame count:** Tracks accumulate reads across all frames where the plate bbox has IoU > 0.20 with the track. Minimum reads: `VIDEO_MIN_TRACK_READS = 1` (`config.py:48`).

Source: `video_pipeline.py:515-601`, `config.py:48`

---

**[C5] Preprocessing steps before OCR**

Implemented in `ocr_reader.py:21-104` (`preprocess_plate_image`) and `video_pipeline.py:144-246` (`_preprocess_crop`):

| Step | Function | Description |
|---|---|---|
| 1. Aggressive resize | `preprocess_plate_image` | If w<300 or h<80 → upscale 2.5–3× (INTER_CUBIC) |
| 2. CLAHE | `preprocess_plate_image` | `clipLimit=3.0, tileGridSize=(8,8)` on L channel |
| 3. Sharpening | `preprocess_plate_image` | 3×3 unsharp kernel `[[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]` |
| 4. Adaptive threshold | `preprocess_plate_image` | `ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, 11, 2` |
| 5. Otsu threshold | `preprocess_plate_image` | `THRESH_BINARY + THRESH_OTSU` |
| 6. NL-means denoising | `preprocess_plate_image` | `fastNlMeansDenoising(h=12, template=7, search=21)` |
| 7. Bike plate split | `preprocess_plate_image` | aspect_ratio > 0.7 → split at h//2 ± 25% overlap |
| 8. CLAHE on halves | `preprocess_plate_image` | Same CLAHE on top/bottom halves |
| 9. Sharpen on halves | `preprocess_plate_image` | Same kernel on each half |

Full-accuracy mode (video_pipeline) adds: gamma correction, headlight inpainting, hi-res edge enhancement, morphological gradient variant.

Source: `ocr_reader.py:36-95`, `video_pipeline.py:144-246`

---

## PROMPT 2 — SECTION D: TIER-2 VLM (DeepSeek OCR-2)

**[D1] Exact model name**

```python
# config.py:34
OCR_MODEL_NAME = "deepseek-ai/DeepSeek-OCR-2"
```

Loading:
```python
# ocr_reader.py:474-486
from transformers import AutoModel, AutoTokenizer
self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
attn = 'flash_attention_2' if config.USE_FLASH_ATTENTION else 'eager'
try:
    self.model = AutoModel.from_pretrained(
        self.model_name, _attn_implementation=attn,
        trust_remote_code=True, use_safetensors=True)
except Exception:
    self.model = AutoModel.from_pretrained(
        self.model_name, trust_remote_code=True, use_safetensors=True)
self.model = self.model.eval()
if self.device == "cuda":
    self.model = self.model.cuda().to(torch.bfloat16)
```

Source: `config.py:34`, `ocr_reader.py:473-487`

---

**[D2] How the model is invoked**

Via `transformers` `AutoModel` with the model's custom `.infer()` method:

```python
# ocr_reader.py:493-498
result = self.model.infer(
    self.tokenizer, prompt="<image>\nFree OCR. ",
    image_file=image_path, output_path=None,
    base_size=1024, image_size=768,
    crop_mode=True, save_results=False)
return str(result).strip().upper() if result else ""
```

Source: `ocr_reader.py:493-498`

---

**[D3] Exact prompt sent to VLM**

```python
# config.py:35
OCR_PROMPT = "<image>\nFree OCR. "
```

```python
# ocr_reader.py:494
prompt="<image>\nFree OCR. "
```

Source: `config.py:35`, `ocr_reader.py:494`

---

**[D4] Confidence threshold τ₂**

**NOT FOUND.** There is no τ₂ threshold. DeepSeek OCR-2 (`OCRReader` class) is only instantiated when `ocr_engine == "deepseek"`, which happens only when CUDA is available (`pipeline.py:44-49`). There is no score/condition that routes failed Tier-1 plates to DeepSeek in the current production code — the architecture as implemented is NOT a true cascade.

If Tier-2 returns empty string: `return str(result).strip().upper() if result else ""` (returns `""`).

Source: `pipeline.py:43-49`, `ocr_reader.py:498`

---

**[D5] Escalation rate**

**NOT FOUND.** No logs, print statements, or counters tracking what percentage of plates reach DeepSeek OCR-2.

Source: NOT FOUND

---

**[D6] Tier-2 hardware**

- **Device:** CUDA GPU (falls back to CPU if unavailable)
- **Precision:** `torch.bfloat16` on CUDA

```python
# config.py:39
DEVICE = "cuda"
# ocr_reader.py:486
self.model = self.model.cuda().to(torch.bfloat16)
```

Average inference time: **NOT FOUND** — no per-call timing for DeepSeek.

Source: `config.py:39`, `ocr_reader.py:486`

---

### COPY-PASTE TABLE — Prompt 2

| Paper field | Value to insert |
|---|---|
| PaddleOCR version | ≥3.4 (not pinned; comment in ocr_reader.py:121) |
| EasyOCR version | NOT FOUND (not pinned in requirements.txt) |
| Confidence fusion formula | Priority-based: valid paddle > valid easyocr > longer text |
| Score formula (video pipeline) | `1000×ocr_conf×(0.5+sim) + len` if valid, else `100×…` |
| Tier-1 confidence threshold τ₁ | NOT IMPLEMENTED — no cascade routing in current code |
| Tier-2 model name | `deepseek-ai/DeepSeek-OCR-2` |
| Tier-2 VLM prompt | `"<image>\nFree OCR. "` |
| Tier-2 escalation rate | NOT FOUND |
| Tier-2 inference device | CUDA GPU, bfloat16 |
| Preprocessing variants (full mode) | 9–11+ variants per plate crop |
| Bike plate split threshold | aspect_ratio > 0.7 |
