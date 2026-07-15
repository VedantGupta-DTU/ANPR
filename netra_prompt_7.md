# Netra AI — Prompt 7: Ablation Runner

---

## Config Changes + Run Commands

### [Config i] — YOLO Detection Only

**Code change:** No code change needed. Pass `detection_only=True` to `run_config()`.  
Internally sets `predicted_plate = ""` after detection, skips all OCR.

```bash
python netra_ablation_runner.py \
  --input output/uploads/ \
  --gt "ANPR DATASET - Sheet1.csv" \
  --output ablation/ \
  --configs i
```

Output: `ablation/results_config_i.csv`

---

### [Config ii] — YOLO + PaddleOCR only (no EasyOCR, no Tier-2, no formatter)

**Code change:** In `netra_ablation_runner.py`, `run_config("ii", ..., engine="paddle", use_formatter=False)`.  
Internally: `pipeline.ocr._formatter = None` disables IndianPlateFormatter.

```bash
python netra_ablation_runner.py --configs ii \
  --input output/uploads/ --gt "ANPR DATASET - Sheet1.csv" --output ablation/
```

Output: `ablation/results_config_ii.csv`

---

### [Config iii] — YOLO + EasyOCR only (no PaddleOCR, no Tier-2, no formatter)

**Code change:** `engine="easyocr", use_formatter=False`

```bash
python netra_ablation_runner.py --configs iii \
  --input output/uploads/ --gt "ANPR DATASET - Sheet1.csv" --output ablation/
```

Output: `ablation/results_config_iii.csv`

---

### [Config iv] — Tier-1 Ensemble (PaddleOCR + EasyOCR, no Tier-2, no formatter)

**Code change:** True ensemble requires extending `InMemoryOCR` to support an `"ensemble"` engine that runs both PaddleOCR and EasyOCR and picks the better result. Minimal change:

```python
# In video_pipeline.py, add to InMemoryOCR.load():
elif self.engine_name == "ensemble":
    from paddleocr import PaddleOCR
    import easyocr, torch
    self._paddle = PaddleOCR(lang='en')
    self._easy   = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
```

For now, Config iv uses PaddleOCR as representative. `use_formatter=False`.

```bash
python netra_ablation_runner.py --configs iv \
  --input output/uploads/ --gt "ANPR DATASET - Sheet1.csv" --output ablation/
```

Output: `ablation/results_config_iv.csv`

---

### [Config v] — Full Cascade (Tier-1 + Tier-2), NO formatter

**Note:** True Tier-2 cascade routing does not exist in current code. DeepSeek OCR-2 is only selected when CUDA is available globally, not per-plate based on confidence. On CPU this config = Config iv. On GPU, set `engine="paddle"` and add cascade logic.

Minimal cascade addition to `InMemoryOCR.read_numpy()`:
```python
# After Tier-1 returns best_text — add before return:
TIER2_CONF_THRESHOLD = 0.45
if not best_valid or best_ocr_conf < TIER2_CONF_THRESHOLD:
    if hasattr(self, '_deepseek') and self._deepseek is not None:
        # Save crop to temp file (DeepSeek needs file path)
        import tempfile, cv2
        tmp = tempfile.mktemp(suffix=".jpg")
        cv2.imwrite(tmp, crop_bgr)
        t2_result = self._deepseek.read_plate(tmp)
        os.remove(tmp)
        t2_valid, t2_formatted = self._formatter.validate_plate(t2_result)
        if t2_valid:
            best_text  = t2_formatted
            best_valid = True
            tier = "T2"
```

```bash
python netra_ablation_runner.py --configs v \
  --input output/uploads/ --gt "ANPR DATASET - Sheet1.csv" --output ablation/
```

Output: `ablation/results_config_v.csv`

---

### [Config vi] — Full Netra AI (proposed method)

**Code change:** None — this is the production config. `engine="paddle", use_formatter=True`.

```bash
python netra_ablation_runner.py --configs vi \
  --input output/uploads/ --gt "ANPR DATASET - Sheet1.csv" --output ablation/
```

Output: `ablation/results_config_vi.csv`

---

## Evaluation: Generate Ablation Table

```bash
python netra_eval_final.py \
  --ablation-dir ablation/ \
  --gt "ANPR DATASET - Sheet1.csv"
```

Outputs `ablation/ablation_table.csv` with columns: `config, name, n, accuracy, cer, latency_ms`

---

## run_ablation.sh

```bash
#!/usr/bin/env bash
# run_ablation.sh — Runs all 6 ablation configs and generates the paper table
# Usage: bash run_ablation.sh

set -e
VENV="./venv/bin/python3"
INPUT="output/uploads/"
GT="ANPR DATASET - Sheet1.csv"
OUT="ablation"

echo "======================================================"
echo "  Netra AI Ablation Study Runner"
echo "======================================================"
mkdir -p "$OUT"

echo ""
echo "Config (i): YOLO Detection Only"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs i

echo ""
echo "Config (ii): YOLO + PaddleOCR (no formatter)"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs ii

echo ""
echo "Config (iii): YOLO + EasyOCR (no formatter)"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs iii

echo ""
echo "Config (iv): Tier-1 Ensemble (no formatter)"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs iv

echo ""
echo "Config (v): Tier-1 + Tier-2 cascade (no formatter)"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs v

echo ""
echo "Config (vi): Full Netra AI — proposed method"
$VENV netra_ablation_runner.py --input "$INPUT" --gt "$GT" --output "$OUT" --configs vi

echo ""
echo "======================================================"
echo "  Generating ablation table..."
echo "======================================================"
$VENV netra_eval_final.py --ablation-dir "$OUT" --gt "$GT"

echo ""
echo "Done! Results in: $OUT/"
ls -la "$OUT/"
```

Save as `run_ablation.sh` and run:
```bash
chmod +x run_ablation.sh
bash run_ablation.sh
```

---

## Expected Output Format

Each config CSV (`results_config_i.csv` … `results_config_vi.csv`):
```
image_id,predicted_plate,detection_conf,ocr_conf,tier_used,latency_ms
1,DL8CBA4316,0.573,0.831,T1,187.3
2,HR10U2288,0.546,0.912,T1,201.5
3,DL3CDB8055,0.659,0.756,T1,193.1
...
```

Final `ablation_table.csv`:
```
config,name,n,accuracy,cer,latency_ms
i,YOLO Detection Only,402,0.0,100.0,112.3
ii,YOLO + PaddleOCR (no formatter),402,???,???,???
iii,YOLO + EasyOCR (no formatter),402,???,???,???
iv,Tier-1 Ensemble (no formatter),402,???,???,???
v,Tier-1 + Tier-2 cascade (no formatter),402,???,???,???
vi,Full Netra AI (proposed),402,97.01,???,???
```

---

## IMPORTANT NOTES

> [!WARNING]
> **Config iv (true ensemble):** The current `VideoPipeline` only supports `paddle` or `easyocr`, not a combined ensemble engine. For a true ensemble config, extend `InMemoryOCR` to run both engines and pick the higher-scored result. Until then, config iv ≈ config ii.

> [!WARNING]
> **Config v (Tier-2 cascade):** Tier-2 routing (confidence-based escalation to DeepSeek) is **not implemented** in the production code. The current architecture selects OCR engine globally at startup, not per-plate. The cascade architecture described in the paper needs to be implemented before config v can be run meaningfully.

> [!IMPORTANT]
> **Config vi ground truth:** We already know the answer — **97.01% accuracy (390/402)** from `ANPR DATASET - Sheet1.csv`. Run config vi through the script to also get CER and latency columns.

> [!NOTE]
> **Annotated images match:** `output/uploads/001.jpg` through `output/uploads/402.jpg` correspond to `image_id` 1–402 in the GT CSV. The ablation runner maps them by extracting the numeric stem from the filename.
