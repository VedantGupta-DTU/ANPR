# Gap Analysis — Repository vs. Paper vs. Reviews vs. Benchmarks

Cross-references: `review_analysis.md`, `ANPR_BENCHMARK_REPORT.md`, `discovered_models.md`, `gcd/DESIGN.md`, `paper_stats.md`, `paper_review_feedback.md`.

## 1. What reviewers asked ↔ what already exists

| Reviewer ask | Repo status | Gap |
|---|---|---|
| Controlled benchmark comparison (R2-b/c) | **Done.** 14 configurations on identical YOLO crops of the same 747 images, McNemar exact tests (`benchmark_metrics.csv`) | Paper not yet rewritten around it; table absent from manuscript |
| Comparison with recent SOTA OCR models (R1-d) | PARSeq-tiny/base (zero-shot + fine-tuned) done; TrOCR runnable (`trocr_reader.py`); ABINet/SVTR not integrated | Add TrOCR row (this session); ABINet/SVTR/CLIP4STR still missing |
| Stronger methodological novelty (R1-a, R2-d) | **GCLD implemented** (`gcd/`): weighted plate-grammar DFA + constrained CTC & AR beam decoders; measured +5.2 to +11.9 pts over greedy on same recognizers | Not in the paper at all — the single largest unexploited asset |
| Larger / public dataset (R1-b) | 747 private images + 2,168 pseudo-labeled training crops | No public-dataset evaluation (ILPD planned in `gcd/DESIGN.md` §4 but not executed) |
| Claims on limited samples (R1-c) | Subset sizes known (scooty n=11, low-light n=2) | Paper still contains per-subset "100%" claims; no CIs per row |
| Moderated SOTA language (R2-c) | — | Abstract/contrib (vi)/conclusion still claim "state-of-the-art, surpassing prior best by 1.50 pp" |

## 2. What the paper claims ↔ what the repo can substantiate

| Paper claim | Substantiated? | Evidence / gap |
|---|---|---|
| 97.32% full-plate accuracy on 747 images | **Yes** — independently recomputed from raw logs: 726/746 = 97.32% strict | `ANPR_BENCHMARK_REPORT.md` §2 |
| Detection mAP@0.5 0.985, P 0.979, R 0.968 | Yes — `best.pt` train_metrics (recorded in `paper_stats.md` [B5]) | Weights themselves absent from repo |
| Recall = 1.000 ("no plate missed") | **Overstated** — YOLO produced crops for 744/746 images; 2 images have no crop | Correct the claim or re-run detector with tiling fallback |
| Per-condition table (night 98.47%, blur 94.0%) | Yes — recomputed within rounding | — |
| 20 failure cases, 85% single-char | Yes — full error list reproduced; 18/20 substitutions, 2/20 deletions; 100% within ED≤1 | — |
| Pi 5 latency table (520 ms, 1.9 FPS, per-stage) | **Not reproducible from repo** — no latency logs, no Pi hardware here; `benchmark_onnx.py` requires missing `best.onnx` | Must re-measure on Pi or clearly mark as measured-on-device |
| "[X months]", "[Roboflow/LabelImg/CVAT]" placeholders in §5.2 | **Unfilled placeholders in submitted PDF** | Embarrassing; must be filled |
| Ablation Table 6 (89.16 → 97.32) | Plausible but no raw per-image logs for intermediate ablation rows in repo | `netra_ablation_runner.py` exists; re-run to regenerate logs |

## 3. What the benchmarks proved (new knowledge, not yet in any paper draft)

1. **The system, not the engines, is the contribution.** Best single-pass recognizer on identical crops: 39.1% vs pipeline 97.3%. This *defends* against "just integration" only if the paper pivots to explaining *why* (multi-variant TTA + ensemble + grammar + fallback), with the ablation that decomposes the 58-point gap.
2. **GCLD > repair > greedy for every recognizer** (PaddleOCR +11.85, PARSeq-base +1.6, PARSeq-tiny-FT +5.2 pts). This is the controlled repair-vs-decoding experiment — a genuine method result.
3. **Night is the discriminator.** All single-pass recognizers collapse to 2.8–5.9% at night; the pipeline *improves* at night (98.5%). No prior Indian ANPR paper documents this regime.
4. **All 20 residual errors are grammatically valid strings** — proves hard format constraints are exhausted and motivates weighted priors/posterior methods (GCLD, VLM escalation).
5. **Confidence is not a sufficient gate**: 9/20 errors at conf ≥ 75.

## 4. Missing experiments (ranked by review-impact per unit effort)

| # | Experiment | Blocked by | Effort |
|---|---|---|---|
| E1 | TrOCR zero-shot on same crops (modern-STR row) | nothing (CPU ok) | hours — **run this session** |
| E2 | Per-row Wilson CIs + McNemar in all paper tables | nothing (data exists) | hours |
| E3 | λ / grammar-weight sensitivity sweep | nothing (`sweep_lambda.py`) | hours |
| E4 | ILPD public-dataset cross-evaluation | dataset download; detector weights (`best.pt`) for crop extraction | days |
| E5 | ABINet / SVTR / CLIP4STR baselines on same crops | GPU strongly preferred | days |
| E6 | Pi 5 latency re-measurement incl. GCLD stage | physical Pi 5 | days |
| E7 | Two-wheeler data collection (n=42 → ~100) | new captures at gate | weeks |
| E8 | PARSeq fine-tune re-run to regenerate checkpoints (not in repo) | CPU-only here → very slow; needs GPU | days |

## 5. Reproducibility gaps in the repository itself

- `best.pt` / `best.onnx` not versioned (Drive link only); `best.mlpackage` (CoreML) is committed but useless off-macOS.
- `gcd/checkpoints/` contains only a training log — fine-tuned PARSeq weights were never committed; benchmark rows for FT models rest on preserved prediction CSVs.
- `requirements.txt` is stale: missing paddleocr, easyocr, ultralytics pin, pandas, rapidfuzz; pins `transformers==4.46.3` for DeepSeek-OCR-2 only.
- No `latency_report.json`; the paper's Table 8 numbers have no artifact.
- Environment constraint discovered this session: **Python 3.14 cannot run paddlepaddle/easyocr** (no wheels / dependency chain); the deployed engines require Python ≤3.12 — document a pinned environment (e.g. `python=3.11` conda env) for reproduction.

## 6. Bottom line

The repository is *ahead of* the paper: the two things reviewers demanded most (controlled comparison, real method novelty) already exist as code + measured results but are absent from the manuscript. The critical path to acceptance is a rewrite that (1) deletes cross-dataset SOTA claims, (2) elevates GCLD to the headline contribution with the repair-vs-decode table, (3) adds the controlled 14+ system benchmark with significance tests, and (4) adds one public-dataset evaluation for external validity.
