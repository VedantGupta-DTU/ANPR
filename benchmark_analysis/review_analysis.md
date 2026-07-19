# Review Analysis — ICDAR-WML 2026 Submission #17

**Paper:** "Edge-Deployed Ensemble OCR for Real-Time Indian ANPR: Multi-Variant Preprocessing and RTO-Aware Grammar Correction"
**Outcome:** Reviewer #1 **Weak Accept**, Reviewer #2 **Reject** → borderline-reject. Both reviews converge on the *same two core objections*: limited methodological novelty and uncontrolled "state-of-the-art" comparison.

---

## 1. Every criticism, extracted verbatim and categorized

### R1 (Weak Accept)

| # | Verbatim criticism | Category |
|---|---|---|
| R1-a | "The novelty is moderate, as most components are adaptations of existing methods." | **Novelty** |
| R1-b | "The dataset is relatively small and private" | **Dataset** |
| R1-c | "some claims are based on very limited samples" | **Statistical rigor** (scooty n=11, low-light n=2, occluded n=2) |
| R1-d | "comparisons with prior methods and recent state-of-the-art OCR models are insufficient" | **Comparison / Evaluation** |
| R1-e | "further validation and stronger experimental evidence are needed" | **Experimental weakness** (justification field) |

### R2 (Reject)

| # | Verbatim criticism | Category |
|---|---|---|
| R2-a | "The primary concern relates to the claimed 'state-of-the-art' performance." | **Unsupported claim** |
| R2-b | "The manuscript repeatedly compares its accuracy against prior works evaluated on entirely different datasets, camera configurations, and environmental conditions." | **Comparison methodology** |
| R2-c | "Claims such as 'surpassing the prior best full-plate accuracy' should be moderated because no controlled benchmark comparison has been conducted." | **Unsupported claim / Writing** |
| R2-d | "The methodological novelty is also somewhat limited." | **Novelty** |

### What the reviewers explicitly *credited* (keep and amplify)

- R1: "complete, deployable Indian ANPR framework"; "integration of ensemble OCR, grammar correction, and edge deployment makes the work practically useful."
- R2: "well structured, experimentally detailed"; "confidence-weighted OCR fusion and IndianPlateFormatter constitutes a meaningful engineering contribution"; "real-world adverse conditions, two-line motorcycle plates, and edge deployment analysis strengthens the practical relevance."

---

## 2. Categorized synthesis

### A. Novelty (R1-a, R2-d) — the decisive objection
Both reviewers read the system as **engineering integration** of known parts (YOLOv8 + PaddleOCR + EasyOCR + CLAHE/thresholding + regex/lookup post-processing). Nothing in the current paper is a *new method* a reviewer could not have predicted:
- The scoring formula (Eq. 1) is a hand-tuned heuristic with magic constants (1000×/100×, 0.5 offset) — the paper itself calls them "heuristic constants".
- IndianPlateFormatter is rule tables, not a learnable or formally-characterized component.
- Multi-variant preprocessing is test-time augmentation by another name.

**Fix direction:** the paper needs one *formalizable, evaluable method contribution*. The repo already contains it: **Grammar-Constrained Lattice Decoding (GCLD)** — decoding under the weighted Indian registration grammar with the recognizer's full posterior (`gcd/plate_dfa.py`, `gcd/ctc_decoder.py`, `gcd/parseq_gcd.py`), formulated as `ŷ = argmax_{y∈L(G)} log P(y|x) + λ·w_G(y)`. This replaces "post-hoc repair" with principled constrained search, and the controlled benchmark already shows it beats greedy and repair for *every* recognizer it is attached to (PaddleOCR +11.85 pts, PARSeq-tiny +5.2 pts; see `benchmark_analysis/ANPR_BENCHMARK_REPORT.md` §3.3).

### B. State-of-the-art claim / cross-dataset comparison (R1-d, R2-a/b/c) — the fatal objection for R2
The paper claims SOTA by comparing 97.32% (CSD-747) against numbers reported on *other private datasets* (Agrawal & Joshi 95.82%, Lim 98.64%). The hedging in §2.4/§5.3 was noticed but judged insufficient because the abstract, contributions list (vi), and conclusion still assert "state-of-the-art … surpassing the prior best by 1.50 percentage points".

**Fix direction (two-pronged):**
1. **Language:** remove every cross-dataset superiority claim ("state-of-the-art", "surpassing prior best") from abstract/intro/conclusion. Reframe as: "97.32% on a new adverse-condition benchmark, with controlled same-data comparisons against N strong baselines."
2. **Substance:** build the controlled comparison the reviewers asked for. The repo now has exactly this: 14 configurations evaluated on **identical YOLO crops** of the same 747 images (PaddleOCR, PARSeq-tiny/base zero-shot & fine-tuned, ×{greedy, repair, GCLD}, full pipeline), with McNemar exact tests (all p < 1e-118). Add modern STR baselines (TrOCR, and where installable ABINet/SVTR) on the same crops, plus a public cross-dataset evaluation (ILPD ~16k Indian plates) for external validity.

### C. Dataset size & privacy (R1-b)
747 private images; cannot be released ("privacy constraints"), so reproducibility is limited.
**Fix direction:** (i) evaluate on a public Indian dataset (ILPD, arXiv:2111.06054) as a second test set; (ii) release the *plate crops* (no vehicle/scene context) or an anonymized subset + all per-image prediction logs (already in `gcd/eval_crops/*.csv`); (iii) release code for the grammar decoder — the decoder is dataset-independent.

### D. Small-n claims (R1-c)
Perfect-accuracy claims on n=2 subsets (low-light, occluded) and the scooty n=11 subset (Wilson CI [52%, 95%]) invite ridicule.
**Fix direction:** report Wilson CIs for every subset row; merge n<20 rows into "other"; drop "perfect recognition accuracy under low-light and missed/occlusion conditions" from the abstract. Collect more two-wheeler captures if feasible.

### E. Statistical rigor (implied by R1-e)
Only one Wilson CI in the paper; no significance tests between configurations.
**Fix direction:** McNemar exact test for every ablation delta (already computed in `benchmark_metrics.csv`), bootstrap CIs for CER, and a λ-sensitivity sweep to replace the unjustified 1000×/100× scoring constants (`gcd/sweep_lambda.py` exists).

---

## 3. Priority ordering of what must change for resubmission

| Priority | Objection | Response | Repo support |
|---|---|---|---|
| P0 | Cross-dataset SOTA claim (R2-a/b/c) | Delete claim; controlled same-crop benchmark table + McNemar | **Done** — `benchmark_metrics.csv` (14 systems) |
| P0 | Novelty (R1-a, R2-d) | Promote GCLD to the method contribution; formalize weighted grammar decoding | **Implemented** — `gcd/` (DFA, CTC + AR decoders); needs paper rewrite around it |
| P1 | Insufficient SOTA baselines (R1-d) | Add TrOCR / ABINet / SVTR / fine-tuned PARSeq on same crops | Partially done (PARSeq family); TrOCR runnable via `trocr_reader.py` |
| P1 | Small-n subset claims (R1-c) | CIs everywhere, merge tiny subsets, moderate abstract | Analysis-only change |
| P2 | Private dataset (R1-b) | ILPD cross-dataset eval + release crops/logs/code | Not yet done |
| P2 | Heuristic constants (implicit) | λ sweep + ablation of grammar weights | `gcd/sweep_lambda.py` exists |

---

## 4. Reviewer-psychology note

R2's "Reject" rests on a *claims-integrity* issue, not a results issue — the same results, presented as "a new adverse-condition benchmark + the first controlled repair-vs-decoding study for plate grammar", would have read as honest and novel. The resubmission should lead with the method (GCLD) and the controlled experiment design, and treat the deployed system as the *application* of the method rather than the contribution itself.
