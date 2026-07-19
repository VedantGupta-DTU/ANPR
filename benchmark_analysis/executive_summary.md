# Executive Summary

**Context.** The ICDAR-WML 2026 submission (#17, "Edge-Deployed Ensemble OCR for Real-Time Indian ANPR") received Weak Accept + Reject. Both reviewers credited the system's practical completeness but converged on two objections: (1) limited methodological novelty, and (2) an unsupported cross-dataset "state-of-the-art" claim. This package is the complete technical response: environment reconstruction, controlled benchmarks re-executed live, latency profiling, reviewer/gap analysis, and a prioritized resubmission roadmap.

## What was executed this session

- **Environment rebuilt from scratch** on Windows/CPU: a Python 3.12 engine environment (uv-managed) now runs PaddleOCR (PP-OCRv5), EasyOCR, PARSeq (torch.hub), TrOCR, and the GCLD grammar decoder. Three native-library failures were diagnosed and fixed (torch ≥2.12 c10.dll init failure → pin 2.5.1; missing vcomp140.dll for paddle; sentencepiece 0.2.2 access violation → pin 0.2.0). Full recipe in the Environment Report.
- **Controlled benchmark re-runs on the identical 744 YOLO plate crops** (same protocol as the logged 14-configuration benchmark): EasyOCR (raw + upscaled), PARSeq-tiny zero-shot, PARSeq-tiny + grammar-constrained decoding, PaddleOCR PP-OCRv5, TrOCR-small (new modern-STR baseline), and the IndianPlateFormatter stage.
- **Latency profiling** (cold start, mean/median/min/max/std/P90/P95/P99, FPS) for every runnable engine + post-processing stage — the reproducible latency artifact the paper lacked.

## Headline findings

1. **The deployed pipeline's 97.32% is real and architectural.** Recomputed independently from raw logs (726/746). The best single-pass recognizer on identical crops reaches only ~39% — the 58-point gap is the system (multi-variant preprocessing, ensemble, grammar repair, VLM fallback), not any single engine.
2. **Grammar-Constrained Lattice Decoding (GCLD) is the missing headline contribution — and it reproduces live.** Zero-shot PARSeq-tiny: 30.51% greedy → **39.52% with constrained decoding (+9.0 pts)**, on top of the logged gains (+11.9 pts for PaddleOCR, +5.2 for fine-tuned PARSeq-tiny). Repair-vs-decode is a genuine, formalizable method result already implemented in `gcd/`.
3. **Night is the discriminating regime.** Every single-pass recognizer collapses to 3–6% on the 329 night captures; the deployed system *improves* at night (98.5%). No prior Indian ANPR work documents this.
4. **Post-processing is free; AR-constrained decoding is not.** IndianPlateFormatter: 0.13 ms/plate (~7,400 plates/s). GCLD-AR beam-8 costs ~5× greedy on CPU — the paper should claim negligible cost only for the CTC instantiation.
5. **Single-engine ablation rows need re-labeling.** Raw EasyOCR on identical crops scores 3–4%, not the 87.28% of paper Table 6 — that row can only mean "full pipeline with EasyOCR as sole engine". The resubmission must state this precisely.

## Path to acceptance (detail in §7–8)

P1 — rewrite around GCLD + the controlled same-crop benchmark; delete cross-dataset SOTA claims. P2 — CIs and McNemar everywhere; robustness suite. P3 — calibrated selective VLM escalation (second method contribution). P4 — public ILPD evaluation + artifact release. P5 — Pi-5 latency regeneration + adaptive variant routing.
