# Research Improvement Plan — Prioritized Roadmap to Resubmission

Companion to `novelty_proposals.md` (technical detail), `review_analysis.md` (what reviewers demanded), `gap_analysis.md` (what exists vs. what's claimed). Target venues per `gcd/DESIGN.md`: WACV 2027 R2, backup ACCV 2026 workshops / ICDAR 2027.

Ranking criteria: novelty ↑, publication value ↑, acceptance probability ↑, implementation effort ↓, expected gain ↑, reviewer impact ↑.

---

## Priority 1 — Rewrite the paper around GCLD + the controlled benchmark (kills both fatal objections)

**What:** (a) Remove every cross-dataset SOTA claim (abstract, contribution vi, §5.3, conclusion). (b) Promote Grammar-Constrained Lattice Decoding to the headline method with the formal objective `ŷ = argmax_{y∈L(G)} log P(y|x) + λ·w_G(y)`. (c) Insert the controlled table: {PaddleOCR, EasyOCR, PARSeq-tiny/base zero-shot & FT, TrOCR} × {greedy, +repair, +GCLD} + full system, all on identical crops, with Wilson CIs and exact McNemar. (d) Fill the `[X months]` / `[Roboflow/LabelImg/CVAT]` placeholders left in §5.2.
- **Estimated time:** 5–7 days writing + 1–2 days regenerating tables from existing logs.
- **Files:** paper LaTeX; tables regenerate from `benchmark_analysis/benchmark_metrics.csv`, `benchmark_analysis/runs/preds_*.csv`, `gcd/eval_crops/gcd_compare_*.csv`.
- **Expected accuracy improvement:** none (presentation) — but converts existing +5.2…+11.9-pt GCLD gains and the 97.32% system result into *defensible* claims.
- **Expected CER reduction:** n/a. **Latency impact:** none.
- **Publication impact:** highest of all items — R2's reject reason and both novelty objections are addressed with zero experimental risk.

## Priority 2 — Statistical & robustness hardening of every table

**What:** Wilson 95% CI on every row (incl. per-condition/per-vehicle subsets; merge n<20 rows), exact McNemar for every ablation step, bootstrap CER CIs, λ/weight sensitivity sweep replacing the 1000×/100× constants, synthetic robustness suite (noise, JPEG, downscale, blur, perspective, occlusion) with accuracy-vs-severity curves on the same 744 crops.
- **Time:** 3–4 days (all pure analysis on existing predictions + cv2 corruptions; no new models).
- **Files:** extend `benchmark_analysis/bench_runner.py`; new `benchmark_analysis/robustness_suite.py`; `gcd/sweep_lambda.py` (exists).
- **Gain:** kills R1-c ("claims on very limited samples") and the heuristic-constants weakness. CER/accuracy unchanged; credibility greatly up.
- **Latency impact:** none.

## Priority 3 — Calibrated selective VLM escalation (new method contribution #2)

**What:** temperature-scale/isotonic-calibrate ensemble confidence on a dev split; escalate to the VLM tier only below threshold; report risk-coverage (accuracy vs % escalated) and use the GCLD top-2 score margin as an additional uncertainty signal (raw confidence provably insufficient: 9/20 errors at conf ≥ 75).
- **Time:** 3–5 days (needs dev split + VLM access or logged DeepSeek outputs).
- **Files:** `video_pipeline.py` (escalation hook exists), new `gcd/calibration.py`; evaluation into `bench_runner.py`.
- **Expected accuracy:** +0.5–1.5 pts full-pipeline (recovering part of the 20 residual errors) at <5% frames escalated. **CER:** 0.27% → ~0.15–0.22%.
- **Latency:** unchanged P50; bounded P99 (escalation budget explicit — turns latency into a reported knob).
- **Publication impact:** high — second methodological pillar; selective prediction is unexplored in ANPR.

## Priority 4 — External validity: ILPD cross-dataset evaluation + artifact release

**What:** run the frozen pipeline + best baselines zero-shot on the public ILPD Indian dataset (~16k images); report generalization (not superiority). Release: plate crops (no scene context), all per-image prediction logs, GCLD code, pinned environments (`environment_report.md` reproduction block).
- **Time:** 4–6 days (dataset download, detector weights `best.pt` recovery from Drive, batch run — GPU or patient CPU).
- **Files:** new `gcd/eval_ilpd.py`; `README.md` artifact section; Zenodo/GitHub release.
- **Gain:** answers "small and private dataset" (R1-b) — the last unaddressed objection; large acceptance-probability effect for modest effort.
- **Latency impact:** none.

## Priority 5 — Edge-latency regeneration + adaptive variant routing

**What:** (a) Re-measure Pi-5 per-stage latency with committed JSON artifacts (paper Table 8 currently has no artifact); include GCLD stage cost (expected ~0) and this session's laptop-CPU latency distributions as the reproducible reference. (b) Implement degradation-conditioned preprocessing routing (tiny quality classifier selects 1–2 of the 6–9 variants) targeting the OCR stage's 65% latency share; goal <300 ms end-to-end on Pi 5 (paper's own future-work target). (c) ONNX Runtime INT8 export of the recognizer for the edge table.
- **Time:** 5–8 days (needs physical Pi 5 for the on-device half; routing + ONNX doable on laptop).
- **Files:** `benchmark_onnx.py`, `export_model.py` (exist), new `adaptive_routing.py`, `ocr_reader.py` variant-selection hook.
- **Expected accuracy:** ~neutral (±0.3 pts). **Latency:** −40–60% end-to-end (fewer engine invocations + INT8).
- **Publication impact:** medium-high — strengthens the edge-deployment differentiator both reviewers praised.

---

## Timeline (sequential, ~4–6 weeks to submission-ready)

| Week | Work |
|---|---|
| 1 | P1 rewrite + P2 statistics (parallel: recover `best.pt`, download ILPD) |
| 2 | P2 robustness suite + λ sweeps; finish P1 tables |
| 3 | P3 calibration/escalation experiments |
| 4 | P4 ILPD runs + artifact packaging |
| 5 | P5 Pi-5 measurements + routing (optional if time-constrained: keep as future work with laptop-CPU numbers) |
| 6 | Buffer, internal review against `review_analysis.md` checklist |

## Success criteria for the resubmission

- Zero cross-dataset superiority claims; every superiority claim same-data with p-value.
- ≥1 formal method contribution (GCLD) with ablation + sensitivity, not just integration.
- Every table row carries n and CI; no subset with n<20 stands alone.
- Public-dataset evaluation present; per-image logs + code released.
- Latency table backed by committed artifacts.
