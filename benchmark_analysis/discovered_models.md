# Discovered Models & Runnable Configurations

Recursive scan of the repository (2026-07-18). "Runnable here" = executable on this machine (Windows 11, Python 3.14 venv, CPU only, no `best.pt`).

## 1. Detection models

| Model | Entry point | Weights present? | Runnable here |
|---|---|---|---|
| YOLOv8s plate detector (`best.pt`) | `plate_detector.py`, `config.MODEL_PATH` | **No** (Google Drive link in README; not in repo) | No — weights missing |
| YOLOv8s ONNX (`best.onnx`) | `config.MODEL_PATH_ONNX`, `benchmark_onnx.py`, `export_model.py` | No | No |
| YOLOv8s CoreML (`best.mlpackage/`) | `config.MODEL_PATH_COREML`, `video_pipeline.py` | **Yes** (directory in repo root) | No — CoreML is macOS-only |
| Detection is *not required* for OCR benchmarking: 744 pre-extracted YOLO crops exist in `gcd/eval_crops/` (`extract_eval_crops.py` provenance, `manifest.csv` with bboxes + det_conf). | | | — |

## 2. OCR / recognition engines

| Model | Entry point | Weights | Runnable here |
|---|---|---|---|
| PaddleOCR PP-OCRv5 mobile rec (pipeline API) | `ocr_reader.PaddleOCRReader` | auto-download | **No** — paddlepaddle has no Python 3.14 Windows wheels (verified at install time) |
| PaddleOCR rec lattice (raw [T,C] posteriors) | `gcd/paddle_lattice.py` | `~/.paddlex/official_models/en_PP-OCRv5_mobile_rec` (absent) | No (paddle inference unavailable) |
| EasyOCR CRNN | `ocr_reader.EasyOCRReader` | auto-download | Attempted — blocked on Python 3.14 dependency chain (see environment_report) |
| DeepSeek-OCR-2 VLM | `ocr_reader.OCRReader`, `config.OCR_MODEL_NAME` | HF download, needs GPU + trust_remote_code, transformers==4.46.3 | No — GPU-only path, pinned old transformers |
| PARSeq-tiny (zero-shot, torch.hub `baudm/parseq`) | `gcd/eval_recognizer.py --arch parseq_tiny` | auto-download via torch.hub | **Yes** |
| PARSeq-base (zero-shot) | same, `--arch parseq` | auto-download | **Yes** |
| PARSeq-tiny fine-tuned (2,168 pseudo-labeled crops) | `gcd/finetune_parseq.py` → `gcd/checkpoints/*.pt` | **checkpoints not in repo** (only `parseq_base_train.log`) | Re-trainable (CPU, slow); predictions preserved in `gcd/eval_crops/preds_parseq_tiny_ft_*.csv` |
| TrOCR (fine-tune pipeline exists) | `trocr_reader.py`, `trocr_finetune.py`, `train_trocr_pipeline.sh` | HF `microsoft/trocr-*` auto-download | **Yes** (CPU, slow) — added to benchmark as modern-STR baseline |

## 3. Decoders / post-processors (model-adjacent, all pure CPU)

| Component | Entry point | Runnable here |
|---|---|---|
| IndianPlateFormatter (rule-based repair, 38 RTO codes) | `indian_plate_formatter.py` | **Yes** |
| Plate grammar DFA (weighted L(G)) | `gcd/plate_dfa.py` | **Yes** |
| Grammar-constrained CTC prefix beam search (GCLD-CTC) | `gcd/ctc_decoder.py` | **Yes** (given [T,C] posteriors) |
| Grammar-constrained AR beam decoding (GCLD-AR for PARSeq) | `gcd/parseq_gcd.py` | **Yes** |
| λ sensitivity sweep | `gcd/sweep_lambda.py` | Yes |

## 4. Ensemble / pipeline configurations (from prediction logs + code)

Complete per-image prediction logs exist for 14 configurations on the same 744 crops / 747 images (see `benchmark_metrics.csv`):

1. Netra AI full deployed pipeline (multi-variant preprocess → Paddle+EasyOCR ensemble → formatter → VLM fallback) — from `ANPR DATASET - Sheet1 (1).csv` predicted column
2. PaddleOCR greedy / +repair / +GCLD — `gcd/eval_crops/gcd_compare_paddle.csv`
3. PARSeq-base greedy / +repair / +GCLD — `gcd_compare_parseq.csv`
4. PARSeq-tiny(FT) greedy / +repair / +GCLD — `gcd_compare_parseq_tiny.csv`
5. PARSeq-tiny zero-shot; FT ep21; FT ep21+pad6+TTA; FT ep24+pad6+TTA — `preds_parseq_tiny_*.csv`

## 5. Edge-simulation models (not OCR models)

`edge_sim/` contains EdgeSimPy RL/scheduling agents (DQN, DDPG, GCN-Q, MAB migration, actor-critic, worst-fit) with Pi-4/Pi-5 power-model datasets (`pi4_sim.json`, `pi5_sim.json`, `ocr_sim_pi5.json`). These simulate service migration/power, not plate recognition; excluded from OCR benchmarking, relevant to the edge-deployment section of the paper.

## 6. This session's runnable benchmark set

On identical `gcd/eval_crops` crops, same strip-split protocol, CPU:

- PARSeq-tiny zero-shot (re-executed live)
- PARSeq-base zero-shot (re-executed live)
- PARSeq-tiny + GCLD-AR constrained decoding (re-executed live)
- TrOCR-small (printed) zero-shot — **new** modern-STR baseline reviewers asked for
- IndianPlateFormatter repair stage (latency + throughput)
- Plate-DFA grammar decoder overhead (latency)
