# GCLD — Grammar-Constrained Lattice Decoding for Indian ANPR

Working design document for the method contribution of the paper revision
(target: WACV 2027 R2, backup ACCV 2026 workshops / ICDAR 2027).

## 1. Problem with the current system (and all prior Indian ANPR work)

The deployed pipeline does **post-hoc string repair**: the OCR engine commits to
one string `ŷ = argmax_y P(y|x)` (greedy/CTC-argmax), then
`IndianPlateFormatter` mutates `ŷ` with hand rules (positional swaps, state-code
tables, district ranges) to project it into the set of syntactically valid
plates. Two structural limitations:

1. **The posterior is discarded.** If the recognizer has P('Q')=0.48 vs
   P('D')=0.52 at a series position, repair only ever sees 'D' and must guess
   using hand-tuned "directional weights" (`video_pipeline.py`), which were
   tuned on observed errors — brittle and leakage-prone.
2. **Empirical fact (measured on CSD-747):** all 20 final errors of the current
   system are *grammatical* plate strings (e.g. GT `DL1ZC7934` → pred
   `DL12C7934` = DL-12-C-7934, valid). Hard format constraints therefore fix
   nothing at the end of the current pipeline; the discriminating signal must
   come from (a) the recognizer's non-argmax probability mass and (b) *weighted*
   domain priors (RTO district ranges, series/number length statistics).

## 2. Formulation

Let Σ = {A..Z, 0..9}. The Indian registration grammar is a weighted regular
language L(G) with log-linear arc weights:

- Standard series: `CODE(2 letters ∈ 38 RTO codes) · DISTRICT(1–2 digits, value 1–99,
  leading zero allowed) · SERIES(1–3 letters) · NUMBER(1–4 digits, value ≥ 1)`
- Bharat series: `YY(2 digits) · "BH" · NNNN(4 digits) · L(1–2 letters)`

Weights w_G(y) (all log-domain, tunable):
- `w_code(c)`  — state-code prior (default 0/uniform; optional empirical prior; a
  deployment-region prior is possible but must be ablated and disclosed).
- `w_rto(c,v)` — 0 if district v is within the known RTO range for state c
  (reuses `RTO_MAX_DISTRICTS` from `indian_plate_formatter.py`), soft penalty
  λ_rto otherwise. Soft, never hard: unknown districts remain decodable.
- `w_serlen(k), w_numlen(k)` — length priors estimated from *training-domain*
  labels (the 2,168 pseudo-labeled crops + public ILPD stats), never from the
  747-image evaluation set.
- `w_bh` — prior penalty for the rare BH series.

**Decoding objective (shallow fusion):**

    ŷ = argmax_{y ∈ L(G)}  log P(y|x) + λ · w_G(y)

Post-hoc repair is a heuristic edit-projection of the unconstrained argmax onto
L(G); GCLD searches L(G) directly under the true posterior. Repair can only win
if the projection happens to land on y*; GCLD wins whenever y* has the highest
constrained score — a strictly larger recovery set for any fixed recognizer.

## 3. Instantiations

### 3.1 Constrained CTC prefix beam search (`gcd/ctc_decoder.py`)
Standard CTC prefix beam search (Hannun-style, log domain) where each beam
carries a DFA state; a character extension is allowed only if the DFA has a
transition, and adds λ·w(arc). Final hypotheses must be in accepting states
(+ terminal length weights). Works with any CTC recognizer that exposes
per-timestep posteriors (PaddleOCR rec model via ONNX export; EasyOCR CRNN;
our own recognizer). Complexity O(T · beam · |Σ|), negligible vs. inference.

### 3.2 Constrained autoregressive decoding (transformer recognizers)
For PARSeq / TrOCR: track a DFA state per beam and mask next-token logits to
allowed characters (char-level tokenizer in PARSeq makes this exact); EOS is
only allowed in accepting states, with terminal weights added. This is the
"own recognizer" path: fine-tune PARSeq(-tiny/small) on the 2,168 Gemini
pseudo-labeled crops (VLM distillation, zero manual annotation) + optional
synthetic plates, and decode under G.

### 3.3 TTA posterior fusion
The existing preprocessing-variant ensemble becomes principled: for AR models,
average per-step log-posteriors across variants inside the constrained decoder
(same output axis). For CTC (variant-dependent T), merge per-variant N-best
lists and rescore under the joint objective. Replaces string-level voting.

### 3.4 Optional noisy channel
Character confusion matrix P(ŷ_char | y_char) estimated on a *dev split*,
used to rescore N-best when only string outputs are available (frozen
PaddleOCR pipeline path). Kept optional; the lattice path is primary.

## 4. Experiment plan (all on the SAME data → controlled comparisons)

| Table | Content |
|---|---|
| Main | CSD-747: PaddleOCR, EasyOCR, PARSeq (zero-shot), TrOCR (zero-shot), SVTR, ABINet vs. PARSeq-ft, PARSeq-ft+GCLD, full system; exact-match + CER + Wilson 95% CI |
| Ablation | recognizer → +hard grammar mask → +weighted priors (RTO, lengths) → +TTA fusion → +noisy channel; each Δ with McNemar's test |
| Repair vs decode | Same recognizer + same grammar knowledge: IndianPlateFormatter repair vs GCLD. Key scientific table. Include "GT in recognizer top-k but final answer wrong" recovery analysis |
| Cross-dataset | ILPD "in the wild" (arXiv:2111.06054, 16k images) and, if downloadable, the Agrawal & Joshi truck set — answers the cross-dataset criticism head-on |
| Per-condition | day/night/blur/two-line splits of CSD-747 (existing metadata) |
| Edge | Pi 5 latency: PARSeq-tiny INT8 + GCLD (decoder is pure CPU, ~0 added cost) |
| Sensitivity | λ sweep, λ_rto sweep — replaces the unjustified 1000×/100× constants |

Data hygiene: the 747 CSD images remain a pure test set. All tuning (λ, priors,
confusion matrix) on a disjoint dev split carved from training-domain data.

## 5. Related work anchors (verify quotes before writing)

- Constrained decoding: Hokamp & Liu (ACL'17), Post & Vilar (NAACL'18),
  Control-DAG (NAACL'24, WFSA-constrained), grammar-constrained LLM decoding
  (Geng et al. '23). ASR contextual biasing via WFST shallow fusion.
- STR: CRNN (TPAMI'17), ABINet (CVPR'21), PARSeq (ECCV'22), SVTR (IJCAI'22),
  TrOCR (AAAI'23), CLIP4STR. LM refinement ≠ domain grammar: STR language
  models are generic English priors; registration grammars are exact,
  enumerable, and carry verifiable domain metadata (RTO database).
- LPR: CCPD/RPNet (ECCV'18), LPRNet, layout-independent LPR (Laroca et al.),
  Indian: ILPD (arXiv:2111.06054), Agrawal & Joshi (M2VIP'22) + the six methods
  already cited. Closest art: US patent 10,963,721 (3-D CTC beam search for
  plates) — cite and differentiate (no weighted registration grammar, no
  academic evaluation).
- Positioning sentence: "We provide the first systematic formulation and
  controlled evaluation of weighted registration-grammar decoding for license
  plate recognition, unifying format validation, RTO-database priors, and
  recognizer uncertainty in a single search objective."

## 6. Risks / honesty notes

- Gains may be modest on CSD-747 (ceiling: 20 errors). The cross-dataset and
  zero-shot-vs-decoded tables carry the argument even if CSD-747 moves ~1pp.
- PARSeq zero-shot may already be strong on clear plates; the story then
  becomes "compact VLM-distilled recognizer + GCLD matches/beats a heavier
  engine ensemble at lower edge cost" — still a good applications paper.
- Never claim cross-dataset superiority over prior published numbers; all
  superiority claims same-data only.
