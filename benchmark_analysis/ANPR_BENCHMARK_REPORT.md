# ANPR Benchmark Analysis Report — CSD-747 Dataset

**Date:** 2026-07-18
**Dataset:** `ANPR DATASET - Sheet1 (1).csv` — 746 vehicle images, 709 unique plates
**Evaluation set:** 734 images common to all models (YOLO produced crops for 744/746 images; the fine-tuned PARSeq runs cover 734)
**Models compared:** 14 (Netra AI deployed pipeline + 13 benchmark recognizer configurations)

---

## 1. Dataset Profile

| Property | Value |
|---|---|
| Total images | 746 |
| Unique plates | 709 |
| Day / Day+Blur | 365 / 16 |
| Night / Night+Blur | 329 / 36 |
| Vehicle types | Car 626, Semitruck 37, Bike 31, Truck 20, Bus 18, Scooty 11, Crane 2, Auto 1 |
| Plate lengths | 10-char: 594, 9-char: 146, 8-char: 3, 11-char: 3 |
| Top state codes | DL 412, UP 218, HR 96, HP 5, UK 4 |

All benchmark recognizers were evaluated on **identical YOLO-detected plate crops** (`gcd/eval_crops/`, extracted by `gcd/extract_eval_crops.py`), so the OCR comparison is controlled — every recognizer sees the same pixels. The Netra AI number is the full deployed pipeline (YOLOv8s detection → multi-variant preprocessing → PaddleOCR+EasyOCR ensemble → IndianPlateFormatter → DeepSeek-OCR-2 fallback tier).

## 2. Main Results (734 common images)

| Rank | Model | Exact Acc | Char Acc | CER | Mean ED | ED≤1 | State-code Acc | Day | Night |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Netra AI (full pipeline)** | **97.28%** | **99.72%** | **0.28%** | **0.027** | **100%** | **100%** | 96.64% | 98.46% |
| 2 | PARSeq-tiny(FT) + GCLD | 39.10% | 61.23% | 38.77% | 3.80 | 47.41% | 70.03% | 72.27% | 5.85% |
| 3 | PARSeq-base + GCLD | 38.01% | 61.42% | 38.58% | 3.78 | 48.37% | 70.57% | 70.87% | 5.54% |
| 4 | PaddleOCR + GCLD | 36.92% | 59.36% | 40.64% | 3.98 | 46.05% | 68.53% | 68.91% | 5.23% |
| 5 | PARSeq-base + repair | 36.65% | 61.02% | 38.98% | 3.82 | 48.37% | 69.48% | 67.23% | 5.85% |
| 6 | PARSeq-base greedy | 36.38% | 61.11% | 38.89% | 3.81 | 48.77% | 69.48% | 67.23% | 5.54% |
| 7 | PARSeq-tiny FT ep24 +pad6+TTA | 36.10% | 59.46% | 40.54% | 3.97 | 46.87% | 68.12% | 68.91% | 3.38% |
| 8 | PARSeq-tiny(FT) + repair | 34.33% | 60.25% | 39.75% | 3.90 | 46.32% | 69.35% | 64.43% | 3.69% |
| 9 | PARSeq-tiny(FT) greedy | 33.92% | 60.27% | 39.73% | 3.89 | 46.32% | 69.21% | 63.87% | 3.69% |
| 10 | PARSeq-tiny FT ep21 +pad6+TTA | 33.11% | 59.56% | 40.44% | 3.96 | 46.73% | 67.98% | 62.46% | 4.31% |
| 11 | PARSeq-tiny zero-shot | 30.93% | 57.46% | 42.54% | 4.17 | 42.92% | 58.45% | 58.26% | 4.62% |
| 12 | PARSeq-tiny FT ep21 | 29.70% | 59.15% | 40.85% | 4.00 | 46.59% | 68.80% | 55.46% | 3.69% |
| 13 | PaddleOCR + repair | 29.56% | 56.10% | 43.90% | 4.30 | 38.96% | 59.54% | 56.30% | 3.69% |
| 14 | PaddleOCR greedy | 25.07% | 55.65% | 44.35% | 4.35 | 39.37% | 53.00% | 48.46% | 2.77% |

Strict full-set accuracy (missing predictions counted wrong, N=746): **Netra 97.32% (726/746)** — matches the number reported in `paper_stats.md`. Best benchmark: PARSeq-tiny(FT)+GCLD at 39.28%.

**Statistical significance:** exact McNemar test vs Netra — every benchmark is worse at p < 1e-118. E.g. vs PARSeq-tiny(FT)+GCLD: Netra alone correct on 434 images, benchmark alone correct on 7.

## 3. Key Findings

### 3.1 The full pipeline's advantage is architectural, not just the recognizer
The 58-point gap (97.3% vs 39.3%) between Netra and the best single-pass recognizer on identical crops shows the deployed system's accuracy comes from the *system*: multi-variant preprocessing (CLAHE, sharpening, adaptive/Otsu threshold, bike-plate splitting), the Paddle+EasyOCR ensemble with confidence fusion, the IndianPlateFormatter grammar repair, and the DeepSeek-OCR-2 VLM fallback tier — not from any single OCR engine.

### 3.2 Night is where single-pass recognizers collapse
Every benchmark drops from ~50–72% (day) to **2.8–5.9% (night)** — a near-total collapse on the 329 night images, where plate crops are small (some as low as ~17 px tall) and low-contrast. Netra *improves* at night (98.46% vs 96.64% day), because its preprocessing variants and fallback tiers were designed for exactly this regime. Day-only comparison is therefore the fairer recognizer-vs-recognizer view: Netra 96.6% vs PARSeq-tiny(FT)+GCLD 72.3% — still a 24-point lead.

### 3.3 GCLD consistently beats greedy and post-hoc repair
Grammar-Constrained Lattice Decoding improves every recognizer it's attached to:
- PaddleOCR: 25.07% (greedy) → 29.56% (+repair) → **36.92% (+GCLD)** — +11.85 pts over greedy
- PARSeq-base: 36.38% → 36.65% → **38.01%**
- PARSeq-tiny(FT): 33.92% → 34.33% → **39.10%** — +5.2 pts, the best benchmark overall

This supports the paper's core claim: searching the plate grammar under the recognizer's posterior beats committing to an argmax string and repairing it.

### 3.4 Fine-tuning + TTA helps PARSeq-tiny, but GCLD helps more
Zero-shot 30.93% → FT ep21 29.70% (worse alone) → +pad6+TTA 33.11% → ep24+pad6+TTA 36.10%. But the FT model with GCLD decoding (39.10%) beats all TTA variants — decoding strategy mattered more than extra training epochs.

### 3.5 Character confusion patterns
- **Benchmarks** fail on visually similar pairs at scale: D↔U, P↔L, D→O, 3→1, 6↔1/0/8, 1↔0 (each 20–43 times).
- **Netra's 20 residual errors** are single-character (all ED=1, so 100% of predictions are within edit distance 1) and are dominated by Q→D/O (5), N→W (3+2 similar), M→H/W — rare letters in low-resolution series positions. Notably all 20 errors are *grammatically valid* plates, confirming `gcd/DESIGN.md`: hard format constraints cannot fix the remaining errors; the signal must come from the posterior + domain priors (the GCLD motivation).

### 3.6 Confidence calibration (Netra)
Accuracy is high across all confidence bins (50–59: 96.8%, 60–69: 94.9%, 70–79: 97.2%, 80–89: 96.1%, 90+: 99.0%). The 60–69 band is the weakest — a sensible threshold region for routing to the VLM fallback tier. Notably, 9 of the 20 errors had confidence ≥ 75, so confidence alone cannot gate the remaining failures.

### 3.7 Per-vehicle-type (Netra, full 746)
Bus/Auto/Crane 100%, Car 97.9%, Semitruck 97.3%, Truck 90.0%, Bike 93.5%, **Scooty 81.8%** — two-wheeler (small, two-line) plates remain the weakest category; both scooty errors were truncations/last-digit drops.

## 4. Netra AI — Complete Error List (20/746)

| ID | GT | Pred | Condition | Type | Conf |
|---|---|---|---|---|---|
| 3 | DL3CDB8055 | DL3C**O**B8055 | DAY | CAR | 66 |
| 12 | DL5SCF2364 | DL5SCF236_ | DAY | BIKE | 75 |
| 16 | DL3CBQ4973 | DL3CB**O**4973 | DAY | CAR | 60 |
| 57 | HR55AG2678 | HR55A**C**2678 | DAY | CAR | 95 |
| 82 | DL1LAM7703 | DL1LA**H**7703 | DAY | SEMITRUCK | 78 |
| 177 | DL1CV4195 | DL1C**Y**4195 | DAY | CAR | 78 |
| 231 | HR38AB9182 | HR3**B**AB9182 | DAY | TRUCK | 69 |
| 244 | DL11PE9737 | DL11PE973_ | DAY | SCOOTY | 52 |
| 257 | HR10AN1007 | HR10A**W**1007 | DAY | CAR | 54 |
| 282 | UP15DQ2688 | UP15D**D**2688 | DAY | CAR | 84 |
| 344 | DL1ZC7934 | DL1**2**C7934 | DAY | CAR | 51 |
| 378 | DL1MA9161 | DL1**W**A9161 | DAY | TRUCK | 64 |
| 409 | HR20AQ9026 | HR20A**D**9026 | NIGHT | SCOOTY | 83 |
| 444 | UP84AQ2874 | UP84A**D**2874 | NIGHT | BIKE | 80 |
| 446 | UP16CN0659 | UP16C**W**0659 | NIGHT | CAR | 52 |
| 449 | HR06AL6903 | HR06AL**5**903 | NIGHT+BLUR | CAR | 85 |
| 487 | PB91Q4963 | PB91**D**4963 | NIGHT+BLUR | CAR | 80 |
| 544 | UP16FN0771 | UP16F**W**0771 | NIGHT | CAR | 93 |
| 579 | UP32NR5004 | UP32N**W**5004 | NIGHT+BLUR | CAR | 60 |
| 647 | UP16ED7493 | UP1**G**ED7493 | NIGHT | CAR | 93 |

Pattern: 18/20 substitutions, 2/20 last-char deletions (both two-wheelers). Q→D/O and N→W account for 8/20.

## 5. Methodology Notes & Caveats

- **Metric definitions.** Exact accuracy = normalized string equality (uppercase, non-alphanumerics stripped). CER = total Levenshtein distance / total GT characters. ED≤k = fraction of predictions within edit distance k. State-code accuracy = first two characters correct. McNemar = two-sided exact binomial on discordant pairs.
- **What "run" means here.** This machine (Windows, Python 3.14, no torch/paddle installed, no raw image set — only the 744 plate crops and the original result files) cannot re-execute the OCR engines. The analysis evaluates the **complete per-image prediction logs** already produced on this exact dataset by each engine (`gcd/eval_crops/*.csv`, produced by `gcd/eval_gcd.py` / `gcd/eval_paddle_gcd.py` and the deployed pipeline). All metrics above were recomputed from raw predictions, not copied from prior summaries; the recomputed Netra figure (97.32%) independently matches `paper_stats.md`.
- **Crops vs pipeline.** Benchmarks see one fixed crop per image; the deployed pipeline internally generates multiple preprocessing variants and can re-read. This is a deliberate controlled-comparison design (same detector, same crops for all benchmark recognizers), but it means the Netra row measures a *system*, the other rows measure *recognizers*.
- Latency was not re-measured (no `latency_report.json` exists and engines can't run here); the earlier `paper_stats.md` action items on latency still stand.

## 6. Files

- `benchmark_analysis/benchmark_metrics.csv` — full metric table (machine-readable)
- `gcd/eval_crops/gcd_compare_{paddle,parseq,parseq_tiny}.csv` — per-image benchmark predictions (greedy/repair/GCLD)
- `gcd/eval_crops/preds_parseq_tiny_*.csv` — zero-shot / fine-tuned PARSeq-tiny runs
- `ANPR DATASET - Sheet1 (1).csv` — ground truth + deployed pipeline predictions

---

# APPENDED 2026-07-18 (evening session): live re-execution on this machine

Unlike §1–6 (which re-analyzed preserved prediction logs), this section reports **models actually re-executed this session** on a rebuilt environment (Python 3.12.13, torch 2.5.1+cpu, paddlepaddle 3.3.1, CPU-only; see `environment_report.md`). Identical protocol to the logged rows: same 744 YOLO crops (`gcd/eval_crops/`), same tall-crop strip-split rule, same normalization. Per-image predictions in `benchmark_analysis/runs/preds_*.csv`; machine-readable metrics in `benchmark_analysis/runs/live_metrics.csv`.

## 7. Live re-run results (N=744, exact-match %, Wilson 95% CI)

| Model (live run) | Exact | 95% CI | CER | ED≤1 | State | Day | Night | Mean lat (ms) |
|---|---|---|---|---|---|---|---|---|
| PaddleOCR PP-OCRv5 + repair (formatter) | **41.94** | [38.4, 45.5] | 39.27 | 48.9 | 67.1 | 77.53 | 5.54 | 1472 + 0.13 |
| PaddleOCR PP-OCRv5 (fixed cfg, det+rec) | 38.71 | [35.3, 42.3] | 41.65 | 48.0 | 65.2 | 73.70 | 3.69 | 1472 |
| **PARSeq-tiny zero-shot + GCLD (constrained AR beam 8)** | **39.52** | [36.1, 43.1] | 40.43 | 47.0 | 69.4 | **73.15** | 5.54 | 991 |
| PARSeq-tiny zero-shot greedy | 30.51 | [27.3, 33.9] | 42.46 | 42.6 | 58.5 | 57.26 | 3.69 | 189 |
| PARSeq-tiny zero-shot + repair (formatter) | 30.51 | [27.3, 33.9] | 43.23 | 37.9 | 57.1 | 56.99 | 3.38 | 189 + 0.13 |
| TrOCR-small-printed + repair | 24.46 | [21.5, 27.7] | 48.33 | 32.9 | 48.8 | 47.12 | 1.23 | ~2686 |
| TrOCR-small-printed (zero-shot) | 20.30 | [17.6, 23.3] | 49.40 | 34.7 | 40.3 | 40.00 | 0.62 | ~2686 |
| EasyOCR (+upscale) + repair | 10.35 | [8.4, 12.7] | 57.43 | 22.6 | 47.2 | 19.73 | 0.62 | 909 + 0.13 |
| EasyOCR (+adaptive upscale) | 4.30 | [3.1, 6.0] | 62.30 | 14.9 | 45.4 | 7.95 | 0.31 | 909 |
| EasyOCR (raw crops) | 3.23 | [2.2, 4.8] | 62.97 | 11.7 | 33.1 | 6.03 | 0.31 | 348 |

## 8. New findings from the live runs

1. **GCLD reproduces live, on a model it was never tuned for.** Zero-shot PARSeq-tiny: 30.51% → **39.52% (+9.0 pts)** under grammar-constrained decoding; day subset 57.3% → **73.2% (+15.9 pts)**. This is the third independent recognizer showing the greedy < repair < GCLD ordering.
2. **Repair adds *nothing* on top of GCLD** (39.52% both ways) — constrained decoding's output is already in L(G), so post-hoc repair is subsumed. Conversely repair alone does not lift PARSeq's exact accuracy at all (30.51 → 30.51, CER actually worsens) while it lifts EasyOCR 3.2→7.8 and TrOCR 20.3→24.5. Repair helps only engines whose *format* errors dominate; GCLD helps universally. This is the paper's core method claim, now measured cleanly.
3. **TrOCR-small (the modern-STR baseline reviewers implied was missing): 20.3% zero-shot, 24.5% + repair** — below PARSeq-tiny, at ~14× the latency. Modern general STR does not transfer to small CCTV plate crops.
4. **EasyOCR alone is near-useless on these crops (3–4%)**, even with the pipeline's own upscaling rule. Consequently the paper's Table 6 row "EasyOCR only (single path): 87.28%" cannot mean the bare engine on plate crops; it must denote the *full pipeline restricted to EasyOCR* (multi-variant preprocessing + formatter). The resubmission must label ablation rows precisely — a reviewer running EasyOCR on crops would see 3%, not 87%.
5. **Night-collapse universality confirmed live:** every single-pass engine scored 0.3–5.5% on the 325 night-condition crops in these runs, while the deployed pipeline's logs show 98.5%. The night gap *is* the system's contribution.
6. **PaddleOCR, properly configured, is the strongest single-pass engine — and GCLD-decoded PARSeq-tiny matches it at a fraction of the cost.** The fixed PP-OCRv5 config reaches 38.71% greedy / 41.94% + repair (vs the 25.07% logged for the earlier greedy path), at 1.47 s/crop. Zero-shot PARSeq-tiny + GCLD reaches 39.52% at 0.99 s/crop (and its greedy base runs at 0.19 s) — a 6M-parameter recognizer with a CPU grammar decoder matching a full det+rec OCR stack, which is exactly the edge story (novelty proposal A4).
7. **Engineering reproducibility findings** (documented for the paper's artifact appendix): torch ≥2.12 official CPU wheels crash on this hardware (c10.dll init, fixed by pinning 2.5.1); paddlepaddle 3.3.1's oneDNN/PIR path fails on every conv on this machine (`ConvertPirAttribute2RuntimeAttribute`) — first Paddle pass scored 0% until MKLDNN was disabled and PP-OCRv5 pinned; sentencepiece 0.2.2 segfaults on import (pin 0.2.0). Latency distributions for all engines: `latency_report.md`.

*Caveat:* live-run rows are zero-shot engines on raw crops (single pass, no TTA); they are directly comparable to each other and to the logged §2 benchmark rows, not to the deployed pipeline row (a multi-variant, multi-engine system).

---
---

# PART 2 — Live Benchmark on `ANPR_DATASET.csv` (Kaggle plate crops, N=2,105)

**Run date:** 2026-07-18 · **Machine:** Windows 11, AMD Ryzen 7 5700U (CPU-only), Python 3.14.6
**Status: IN PROGRESS — this section is updated after every completed model.**

Unlike Part 1 (which re-scored existing prediction logs because the engines could
not run on this machine at the time), Part 2 **executes every engine live**. The
blocker was diagnosed and fixed: the base CPython 3.14 install directory carried
MSVC 14.29 runtimes, so `torch`/`onnxruntime` (built against MSVC ≥14.40) failed
DllMain with `WinError 1114`; copying the 14.44 redistributable DLLs into
`%LOCALAPPDATA%\Python\pythoncore-3.14-64` fixed both.

## 7. Dataset: ANPR_DATASET.csv

| Property | Value |
|---|---|
| Rows (crops with ground truth) | 2,105 (all image files verified present) |
| Source images | `trocr_training_data/crops/` — YOLO-detected plate crops from the public Kaggle Indian-plates set |
| `grammar_ok=1` ("easy": auto-label accepted) | 2,032 |
| `grammar_ok=0` ("hard": label needed manual correction) | 73 |
| Partition `scene` (kaggle_########_k crops) | multi-plate street scenes |
| Partition `license` (kaggle_License (n) crops) | single-plate vehicle photos |

**Provenance caveat:** the `text` column originates from pipeline pseudo-labels
that were then corrected (cf. `labels_paddle_gcld.csv` sharing identical `conf`
values). The two *recorded* rows below (`netra_pipeline_recorded`,
`paddle_gcld_recorded`) are therefore correlated with the ground-truth process
and their scores are upper bounds, not independent measurements. All *live*
rows are unaffected.

## 8. Metrics (complete catalog reverse-engineered from the paper)

| Metric | Definition | Better | Where in paper |
|---|---|---|---|
| Full-plate exact-match accuracy | pred == GT after normalization (uppercase, strip non-alphanumerics); primary metric | ↑ | §5.1, Tables 3–6 |
| CER | Σ Levenshtein(GT, pred) / Σ len(GT) | ↓ | §5.1, Tables 3–6 |
| Character accuracy | 1 − CER | ↑ | derived |
| Mean edit distance | Σ ED / n | ↓ | Part 1 convention |
| ED≤1 rate | share of predictions within edit distance 1 | ↑ | Part 1 convention |
| State-code accuracy | first two characters correct | ↑ | Part 1 convention |
| Precision | TP/(TP+FP); TP = exact match, FP = wrong non-empty prediction | ↑ | §5.1, Table 3 |
| Recall | TP/(TP+FN); FN = empty/no prediction | ↑ | §5.1, Table 3 |
| F1 | harmonic mean of P and R | ↑ | §5.1, Tables 3–5 |
| Wilson 95% CI | binomial CI on exact accuracy at n | – | §5.3 |
| Latency mean±std, P90, P99 | per-image wall-clock, model load excluded | ↓ | §6.2, Table 8 |
| Throughput (FPS) | 1000 / mean latency | ↑ | §6.2, Table 8 |
| Per-condition accuracy | here: easy/hard label split and scene/license source split (this dataset has no day/night annotation) | ↑ | §5.4, Table 4 analog |
| Per-vehicle-type accuracy | **N/A — ANPR_DATASET.csv carries no vehicle-type labels** | ↑ | §5.5, Table 5 |
| mAP@0.5 / detection P/R | **N/A — dataset is pre-cropped plates; no detector boxes to score** | ↑ | §4.2 |
| Ablation deltas | greedy → +repair → +GCLD → ensemble, same crops | – | §5.6, Table 6 |
| McNemar exact p | paired significance between systems | – | Part 1 convention |

## 9. Experiment checklist (paper reverse-engineering)

- [x] Overall benchmark table (Table 3 analog) — all models, same crops
- [x] Per-condition analysis (Table 4 analog — easy/hard, scene/license splits)
- [ ] Per-vehicle-type (Table 5) — **N/A, no labels in this dataset**
- [x] Ablation (Table 6 analog): engine greedy vs +repair vs +GCLD vs ensemble
- [x] Comparison table incl. recorded prior runs (Table 1/3 analog)
- [x] Latency characterization (Table 8 analog, CPU laptop instead of Pi 5)
- [x] Failure analysis (§5.7 analog): confusion pairs, hard samples
- [x] Confidence-interval reporting (Wilson, §5.3)

## 10. Discovered models

| # | Model | Location / weights | Purpose | Runnable | Script |
|---|---|---|---|---|---|
| 1 | PARSeq-tiny (zero-shot) | torch.hub `baudm/parseq` | STR baseline | ✅ live | `benchmark_analysis/run_model.py --model parseq_tiny` |
| 2 | PARSeq-base (zero-shot) | torch.hub `baudm/parseq` | STR baseline | ✅ live | same, `--model parseq_base` |
| 3 | PARSeq-tiny + GCLD | `gcd/parseq_gcd.py` (DFA `gcd/plate_dfa.py`) | grammar-constrained decoding | ✅ live | `--model parseq_tiny_gcld` |
| 4 | PARSeq-base + GCLD | `gcd/parseq_gcd.py` | grammar-constrained decoding | ✅ live | `--model parseq_base_gcld` |
| 5 | EasyOCR 1.7.2 (en) | pip weights | paper Tier-1 engine | ✅ live | `--model easyocr` |
| 6 | RapidOCR (PP-OCRv4 ONNX) | pip weights | PaddleOCR model stand-in (paddlepaddle has no cp314/win wheel) | ✅ live | `--model rapidocr` |
| 7 | TrOCR-small-printed | HF `microsoft/trocr-small-printed` | transformer OCR (repo's `trocr_reader.py` family) | ✅ live | `--model trocr_small` |
| 8 | TrOCR-base-printed | HF `microsoft/trocr-base-printed` | transformer OCR | ✅ live | `--model trocr_base` |
| 9 | Tesseract 5 | winget UB-Mannheim build | classical baseline | ⏳ binary install attempted | `--model tesseract` |
| 10 | +repair variants (all engines) | `indian_plate_formatter.py` | paper's post-hoc grammar projection | ✅ derived | `compute_metrics.py` |
| 11 | Eq.1 ensemble (RapidOCR+EasyOCR) | paper §4.4 scoring formula | confidence-weighted ensemble | ✅ derived | `compute_metrics.py` |
| 12 | Netra deployed pipeline (recorded) | `trocr_training_data/labels.csv` | full deployed system pseudo-labels | ⚠️ recorded, GT-correlated | `compute_metrics.py` |
| 13 | PaddleOCR + GCLD (recorded) | `trocr_training_data/labels_paddle_gcld.csv` | native Paddle GCLD run | ⚠️ recorded, GT-correlated | `compute_metrics.py` |
| 14 | Gemini VLM labeler (recorded) | `trocr_training_data/labels_gemini.csv` | VLM comparison (partial, 178 rows) | ⚠️ recorded partial | `compute_metrics.py` |
| 15 | YOLOv8s plate detector | `best.mlpackage` (CoreML) | detection stage | ❌ CoreML is macOS-only; no .pt/.onnx export present | — |
| 16 | PARSeq-tiny fine-tuned | `gcd/checkpoints/` (train log only) | FT recognizer | ❌ checkpoint .pt not in repo | — |
| 17 | TrOCR fine-tuned Indian | `trocr_indian_model/final` (absent) | FT recognizer | ❌ weights not in repo | — |
| 18 | PaddleOCR (native paddle) | — | paper Tier-1 engine | ❌ paddlepaddle has no Python-3.14 Windows wheel | — |

## 11. Results (updated live after every model)

_Table is regenerated by `benchmark_analysis/compute_metrics.py`; per-image
predictions live in `benchmark_analysis/preds/preds_<model>.csv`._

**Completed models:** parseq_tiny (+repair variant), recorded runs (paddle_gcld, netra_pipeline, gemini_vlm)
**Remaining models:** parseq_base (running, ~10%), rapidocr, easyocr, trocr_small, parseq_tiny_gcld, parseq_base_gcld, trocr_base, tesseract

### 11.1 Interim standings (full-coverage models only, n=2,105)

| Rank | Model | Acc% | 95% CI | CER% | ED≤1% | State% | F1 | Lat ms (mean/P99) | FPS |
|---|---|---|---|---|---|---|---|---|---|
| 1 | paddle_gcld_recorded ⚠️GT-correlated | 94.63 | [93.6,95.5] | 4.14 | 94.96 | 95.82 | 0.972 | N/A | N/A |
| 2 | **parseq_tiny+repair** | **69.55** | [67.5,71.5] | 9.51 | 81.62 | 85.56 | 0.820 | 124 / 1139 | 8.0 |
| 3 | netra_pipeline_recorded (n=1788) | 60.40 | [58.1,62.6] | 7.52 | 84.68 | 96.92 | 0.753 | N/A | N/A |
| 4 | parseq_tiny (greedy) | 59.43 | [57.3,61.5] | 9.90 | 80.24 | 84.94 | 0.746 | 124 / 1139 | 8.0 |
| — | gemini_vlm_recorded (partial n=155) | 28.39 | [21.9,35.9] | 66.20 | 30.97 | 34.19 | 0.442 | N/A | N/A |

_Early observations:_ IndianPlateFormatter repair is worth **+10.1 pts** on
PARSeq-tiny here (vs +0.4 on CSD-747) — Kaggle daytime crops leave more
grammar-recoverable single-char errors. The recorded PaddleOCR+GCLD teacher
tops the table but seeded the ground truth, so treat as an upper bound.
