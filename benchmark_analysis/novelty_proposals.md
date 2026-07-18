# Phase 11–12: Novelty Proposals & State-of-the-Art Evaluation Strategy

Perspective: an AAAI/ICDAR reviewer scoring the resubmission. Every proposal is rated on novelty, complexity, expected gains, latency impact, publication value, reviewer impact, risk, priority. Expected gains are grounded in this repo's measured numbers (ANPR_BENCHMARK_REPORT.md): pipeline 97.32%, best single recognizer 39.3%, all 20 residual errors grammatical, 9/20 errors at confidence ≥ 75, GCLD +5.2 to +11.9 pts over greedy.

---

## A. Method-level novelty (ranked)

### A1. GCLD — Weighted Registration-Grammar Constrained Decoding (promote to headline)
Already implemented (`gcd/plate_dfa.py`, `ctc_decoder.py`, `parseq_gcd.py`). Formulation: `ŷ = argmax_{y∈L(G)} log P(y|x) + λ·w_G(y)` over a weighted DFA of the Indian registration grammar (38 RTO codes, district ranges, length priors, BH-series prior), instantiated for CTC (prefix beam) and autoregressive (logit-masked beam) recognizers, with TTA fusion inside the decoder.
- **Why novel:** no prior LPR work formulates plate recognition as decoding under a *weighted* registration grammar with database-derived priors; prior art is binary format checks or post-hoc string repair. Closest art (US patent 10,963,721) lacks weighted grammar and academic evaluation. This is the "first systematic formulation + controlled repair-vs-decode study" claim — defensible.
- Complexity: **done**; remaining work is experiments/writing. | Expected gain: +5–12 pts over greedy per recognizer (measured); on the full pipeline, targets a subset of the 20 residual errors via posterior mass (ceiling ~+1–2 pts on CSD-747, argument carried by controlled per-recognizer tables). | CER: 38.9→38.6 measured on PARSeq; larger on Paddle. | Latency: ~0 (pure-CPU beam, negligible vs inference; verify in latency report). | Publication value: **high** — this is the paper's method. | Reviewer impact: directly answers "novelty limited". | Risk: low. | **Priority 1.**

### A2. Posterior-calibrated selective VLM escalation (confidence-gated second tier, made principled)
The deployed system already has a VLM fallback; make it a *studied* component: calibrate ensemble confidence (temperature scaling / isotonic on a dev split), define escalation risk-coverage curves, and escalate only crops where calibrated P(correct) < τ. Report accuracy-vs-compute Pareto (fraction escalated vs accuracy), plus the finding that raw confidence fails (9/20 errors ≥ 75 conf) while calibrated + grammar-margin signals (score gap between top-2 GCLD hypotheses) do better.
- **Why novel:** selective-prediction / risk-coverage analysis is standard in classification but absent from ANPR; "GCLD margin as escalation signal" is a new, cheap uncertainty proxy.
- Complexity: low-medium (2–4 days; needs a dev split + any VLM endpoint or the DeepSeek tier logs). | Expected gain: recovers part of the 20 errors; realistic +0.5–1.5 pts full-pipeline at <5% escalation rate. | Latency: unchanged for ≥95% of frames (that's the point — report P99). | Publication value: high as a *second* contribution. | Reviewer impact: converts "engineering fallback" into methodology. | Risk: low. | **Priority 2.**

### A3. Learned confusion-aware channel model replacing hand rules
Replace the hand-coded correction tables in IndianPlateFormatter with a position-conditioned character confusion matrix P(ŷ_c|y_c, position-class) estimated on the 2,168 pseudo-labeled training crops, plugged into GCLD as a noisy-channel rescorer (`gcd/DESIGN.md` §3.4). Hand rules become the ablation baseline.
- **Why novel:** modest alone, but it converts the formatter from heuristic to learned+probabilistic, unifying the whole post-processing story under one objective. Complexity: 2–3 days. | Gain: +0.3–1 pt on single-engine rows; tie-breaks Q/D-type errors (8/20 residual errors are Q→D/O, N→W). | Latency: ~0. | Pub value: medium. | Risk: low-medium (needs honest dev/test hygiene). | **Priority 3.**

### A4. VLM-distilled compact recognizer (PARSeq-tiny fine-tuned on Gemini pseudo-labels) + GCLD as the "edge story"
Already partially done (2,168 pseudo-labeled crops, fine-tune script, logged runs). Frame as: *zero manual annotation* — a VLM labels crops, a 6M-param PARSeq-tiny distills them, GCLD closes the grammar gap; deployable at Pi-5 cost far below a dual-engine ensemble.
- **Why novel:** VLM-distillation for LPR + grammar decoding is a fresh combination; "annotation-free Indian ANPR" is a strong applications angle.
- Complexity: mostly done; needs GPU retrain to regenerate checkpoints (not committed) + Pi benchmark. | Gain: benchmark story, not pipeline accuracy. | Pub value: high for an applications track. | Risk: medium (night-collapse must be addressed — see A5). | **Priority 4.**

### A5. Degradation-conditioned preprocessing routing (adaptive, not exhaustive TTA)
Currently all 6–9 variants are always computed. Train a tiny quality classifier (blur/low-light/normal from crop statistics or a 2-layer CNN) that *selects* the 1–2 variants to run, cutting OCR calls ~3× at equal accuracy — directly addresses the 65% OCR share of Pi-5 latency and turns "preprocessing pipeline" into "learned routing".
- Complexity: 3–5 days. | Gain: accuracy ~neutral; **latency −40–60%** (fewer engine invocations). | Pub value: medium-high (edge angle). | Reviewer impact: converts TTA-by-another-name criticism into an adaptive method. | Risk: medium. | **Priority 5.**

### Considered and deprioritized (with reasons)
- **Transformer/LM-based string correction** (ByT5-style): overlaps GCLD's role with far more compute; generic-LM priors are wrong for plates (grammar is exact). Low value/latency ratio.
- **Graph-based grammar correction**: the DFA *is* the graph; renaming adds nothing.
- **Mixture-of-Experts OCR routing / Bayesian confidence**: MoE over two engines is overkill at n=2; Bayesian layers don't fit frozen engines. Calibration (A2) captures the value at 1% of the cost.
- **Test-time adaptation / meta-learning**: risky on a 747-image test set; no dev distribution to adapt on; reviewer-bait for leakage questions.
- **Knowledge distillation of the ensemble into one model**: valuable engineering but subsumed by A4's cleaner story.
- **TensorRT**: no NVIDIA target (Pi 5 + this laptop are non-CUDA); ONNX Runtime INT8 (below, B7) is the right edge optimization.

---

## B. Evaluation strategy to fix the SOTA claim (Phase 12)

Measured problem: reviewers rejected cross-dataset SOTA claims. Replacement strategy — *all superiority claims same-data, all external numbers context-only*:

1. **Controlled internal benchmark (done, extend):** all recognizers on identical YOLO crops of CSD-747; this session adds live EasyOCR, PaddleOCR(v5, py3.12), TrOCR-small, PARSeq re-runs so every row is reproducible on commodity hardware. Table = recognizer × {greedy, +repair(IndianPlateFormatter), +GCLD}.
2. **Statistical significance:** exact McNemar for every pairwise claim (done: all p<1e-118 vs pipeline); Wilson 95% CI per row and per condition-subset (kills the n=11/n=2 criticism); bootstrap CI for CER (10k resamples).
3. **Cross-dataset external validity (not superiority):** evaluate the frozen pipeline zero-shot on ILPD (~16k public Indian plates); report as generalization, never as beating others' numbers.
4. **Robustness suite (synthetic, controlled):** on the same 744 crops: Gaussian noise, JPEG Q∈{10..50}, downscale ×{0.5,0.33}, motion-blur kernels, perspective warp, occlusion patches — accuracy-vs-severity curves per system (repo has all ops in cv2; ~1 day). Answers "very limited samples" for rare conditions with controllable severity.
5. **Fine-grained diagnostics:** per-character confusion matrix (from per-image logs), per-state / per-RTO accuracy, per-plate-length accuracy, hard-case gallery of all 20 failures (already enumerated).
6. **Sensitivity/ablation upgrades:** λ and grammar-weight sweeps (`sweep_lambda.py`), scoring-constant ablation replacing the "1000×/100×" magic numbers, per-component ablation with McNemar deltas.
7. **Edge credibility:** re-measure Pi-5 per-stage latency with artifacts committed (JSON logs), add ONNX Runtime INT8 recognizer variant; this session contributes laptop-CPU latency distributions (mean/median/P90/P95/P99/FPS + cold start) for every runnable engine as the reproducible reference point.

## C. Reframed contribution list for the resubmission

1. GCLD: weighted registration-grammar decoding (CTC + AR), the first controlled repair-vs-decode study for LPR (A1).
2. Calibrated selective escalation with risk-coverage analysis (A2).
3. CSD-747 adverse-condition benchmark + full per-image logs + the night-collapse finding (single-pass recognizers drop to 3–6% at night while the system reaches 98.5%).
4. Annotation-free compact recognizer via VLM distillation + GCLD (A4, edge deployment).
5. The deployed system itself becomes the *application context*, not the claimed novelty.
