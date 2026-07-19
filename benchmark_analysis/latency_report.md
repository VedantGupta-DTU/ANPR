# Latency Report — Laptop-CPU Reference Measurements

**Hardware:** AMD Ryzen 7 5700U (8C/16T), 16 GB RAM, CPU-only inference, Windows 11 · **Env:** Python 3.12.13, torch 2.5.1+cpu, paddlepaddle 3.3.1 · **Protocol:** per-crop wall-clock over the full 744-crop CSD-747 evaluation pass (steady state, first 5 excluded); identical crops and strip-split rule for every engine. Cold start = model-load time + first-image latency. Raw distributions: `benchmark_analysis/runs/latency_*.json`.

> Note: the paper's Table 8 numbers are Raspberry Pi 5 on-device measurements of the *full pipeline* (detection + 6–9 preprocessing variants × 2 engines + formatter, ~520 ms E2E). The rows below are *single-pass per-engine* costs on a laptop CPU — the reproducible reference the repo previously lacked; they are not directly comparable to Table 8 but bound the relative stage costs.

## 1. Per-engine latency (ms per plate crop, N=739 steady-state)

| Engine | Load (s) | Cold 1st (ms) | Mean | Median | Min | Max | Std | P90 | P95 | P99 | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IndianPlateFormatter (repair stage) | ~0 | — | **0.13** | 0.07 | 0.01 | 1.8 | 0.21 | 0.28 | 0.47 | 0.98 | ~7,440 |
| PARSeq-tiny greedy (zero-shot) | 103.5¹ | 268 | **189** | 182 | 91 | 1139 | 66 | 239 | 265 | 365 | 5.3 |
| EasyOCR (raw crops) | 18.4 | 319 | **348** | 301 | 84 | 2672 | 222 | 538 | 668 | 1381 | 2.9 |
| EasyOCR (+adaptive upscale) | 21.9 | 793 | **909** | 848 | 188 | 2954 | 407 | 1374 | 1648 | 2538 | 1.1 |
| PARSeq-tiny + GCLD-AR (beam 8) | 35.5 | 1243 | **991** | 939 | 346 | 2428 | 327 | 1424 | 1626 | 2042 | 1.0 |
| TrOCR-small-printed (AR generate)² | 33.4 | 2952 | (2686³) | 2685 | 776 | — | — | 5455 | 8397 | — | ~0.37 |
| PaddleOCR PP-OCRv5 (det+rec, MKLDNN off)⁴ | 27.7 | 1972 | **1472** | 1344 | 535 | 8660 | 613 | 2155 | 2458 | 3616 | 0.68 |

¹ includes one-time torch.hub GitHub fetch; subsequent loads ≈ 30 s.
² TrOCR ran concurrently with the (later-discarded) first PaddleOCR pass; its mean/max/P99 are contention-contaminated (one OS-level stall of ~100 min inflates the mean to 11.7 s). Median/min/P90 are reported as the robust statistics; a dedicated uncontended re-measurement is queued.
³ median used in place of mean (see ²).
⁴ The first PaddleOCR pass failed wholesale on a paddlepaddle 3.3.1 oneDNN/PIR bug (`ConvertPirAttribute2RuntimeAttribute not support`, every crop errored → 0%); fixed by `FLAGS_use_mkldnn=0`, legacy executor, pinned `ocr_version="PP-OCRv5"`, doc-orientation modules disabled. Row shows the clean, uncontended full re-run (N=739 steady-state). With the fix, PaddleOCR is the strongest and priciest single-pass engine: 38.71% exact (41.94% + repair) at 1.47 s/crop — ~7.8× PARSeq-tiny latency for +8.2 pts.

## 2. Stage findings

1. **Grammar/repair post-processing is free.** IndianPlateFormatter: 0.13 ms mean, 0.98 ms P99 (~7.4k plates/s) — three orders of magnitude below any OCR engine. The paper's Table 8 formatter figure (3±1 ms on Pi 5) is consistent with this scaled to Pi-class CPU.
2. **AR grammar-constrained decoding is NOT free on CPU.** GCLD-AR (beam 8) costs ~5.2× greedy PARSeq-tiny (991 vs 189 ms): each beam step re-runs the AR decoder head. The honest paper claim is: *CTC*-GCLD adds negligible cost (pure-numpy beam over an existing [T,C] lattice); *AR*-GCLD trades ~5× recognizer latency for +9.0 pts exact accuracy (30.5→39.5% zero-shot, measured). Batch beams or smaller beam width (4) reduce this substantially.
3. **Tail latency is heavy for detector-based engines.** EasyOCR P99/median ≈ 4.6 (raw) — driven by multi-box crops; PARSeq (fixed 32×128 input) is far tighter (P99/median ≈ 2.0). For an edge deployment with a frame deadline, recognizer-style engines give much better P99 guarantees than detector+recognizer stacks.
4. **Upscaling is a real cost driver.** EasyOCR mean rises 348→909 ms with 2.5–3× cubic upscale (larger detection canvas) — relevant because the deployed pipeline upscales every sub-300px crop; variant-count reduction (adaptive routing, novelty proposal A5) is where Pi-5 latency headroom lives, consistent with the paper's own 65%-OCR-share observation.
5. **Cold starts matter for duty-cycled edge use.** Model loads: PARSeq-tiny ~30–103 s (first load includes torch.hub fetch), EasyOCR ~18–22 s; first-image latencies 0.3–1.2 s. A gate camera that sleeps between vehicles must keep engines resident (or use the compact PARSeq path).

## 3. Throughput summary (single core-set, steady state)

| Engine | FPS | Notes |
|---|---|---|
| Formatter | ~7,440 | negligible |
| PARSeq-tiny greedy | 5.3 | best accuracy/latency ratio of single-pass engines |
| EasyOCR raw | 2.9 | accuracy collapses on small crops (3.2%) |
| EasyOCR upscaled | 1.1 | still 4.3% — engine unsuited to these crops alone |
| PARSeq-tiny + GCLD-AR | 1.0 | +9.0 pts over greedy; beam-parallelizable |
| TrOCR-small | ~0.37 (median-based) | modern-STR baseline; AR generate dominates |
| PaddleOCR v5 (fixed cfg) | 0.68 | det+rec; best single-pass accuracy (38.7%, 41.9% + repair) |

Plots: `benchmark_analysis/plots/latency_bars.png`, `acc_vs_latency.png`.
