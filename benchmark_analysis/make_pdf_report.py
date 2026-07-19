"""
make_pdf_report.py — self-contained HTML progress report for the ANPR benchmark,
suitable for printing to PDF (Edge headless does the conversion).

Reads benchmark_metrics_kaggle.csv + plots/*.png (embedded as base64).
Writes benchmark_analysis/report.html.
"""
import base64
import csv
import datetime
import os

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "benchmark_metrics_kaggle.csv")
PLOTS = os.path.join(HERE, "plots")
OUT = os.path.join(HERE, "report.html")

STATUS_NOTE = os.environ.get("BENCH_STATUS", "Interim snapshot — benchmark chain still running")


def img64(name):
    p = os.path.join(PLOTS, name)
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        b = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="max-width:100%;margin:8px 0;"/>'


def load_rows():
    if not os.path.exists(METRICS):
        return []
    with open(METRICS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v):
    return v if v not in ("", None) else "N/A"


def results_table(rows):
    full = [r for r in rows if float(r["n"]) >= 2000]
    partial = [r for r in rows if float(r["n"]) < 2000]

    def tbl(rs, caption):
        if not rs:
            return ""
        h = f"<h3>{caption}</h3><table><tr><th>#</th><th>Model</th><th>n</th><th>Acc %</th><th>95% CI</th><th>CER %</th><th>ED≤1 %</th><th>State %</th><th>F1</th><th>Lat ms</th><th>P99 ms</th><th>FPS</th><th>Acc easy</th><th>Acc hard</th></tr>"
        for i, r in enumerate(rs, 1):
            ci = f"[{r['ci_lo']}, {r['ci_hi']}]"
            cls = ' class="rec"' if "recorded" in r["model"] else ""
            h += (f"<tr{cls}><td>{i}</td><td><b>{r['model']}</b></td><td>{r['n']}</td>"
                  f"<td><b>{r['acc']}</b></td><td>{ci}</td><td>{r['cer']}</td>"
                  f"<td>{r['ed1']}</td><td>{r['state_acc']}</td><td>{r['f1']}</td>"
                  f"<td>{fmt(r['lat_mean'])}</td><td>{fmt(r['lat_p99'])}</td><td>{fmt(r['fps'])}</td>"
                  f"<td>{fmt(r.get('acc_easy'))}</td><td>{fmt(r.get('acc_hard'))}</td></tr>")
        return h + "</table>"

    out = tbl(full, "Full-coverage models (n ≥ 2000 of 2105 crops)")
    out += tbl(partial, "Partial / recorded-subset models (not directly comparable)")
    return out


rows = load_rows()
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>ANPR Model Benchmark Report</title>
<style>
 body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 36px 48px; color:#1a1a1a; font-size: 11.5px; line-height: 1.45; }}
 h1 {{ font-size: 21px; border-bottom: 3px solid #4062BB; padding-bottom: 6px; }}
 h2 {{ font-size: 15px; color:#4062BB; margin-top: 26px; border-bottom: 1px solid #ccd; padding-bottom: 3px;}}
 h3 {{ font-size: 12.5px; margin-bottom: 4px; }}
 table {{ border-collapse: collapse; width: 100%; margin: 8px 0 14px; font-size: 10px; }}
 th, td {{ border: 1px solid #bbb; padding: 3px 6px; text-align: left; }}
 th {{ background: #eef1fa; }}
 tr.rec td {{ background: #fff4ee; }}
 .badge {{ background:#E4572E; color:#fff; padding:2px 8px; border-radius:4px; font-size:10px; }}
 .ok {{ background:#2E7D32; }}
 .note {{ background:#f6f7fb; border-left: 4px solid #4062BB; padding: 8px 12px; margin: 10px 0; }}
 .caveat {{ background:#fff7ed; border-left: 4px solid #E4572E; padding: 8px 12px; margin: 10px 0; }}
 li {{ margin: 2px 0; }}
 .pagebreak {{ page-break-before: always; }}
</style></head><body>

<h1>ANPR / OCR Model Benchmark on ANPR_DATASET.csv</h1>
<p><b>Generated:</b> {now} &nbsp;·&nbsp; <span class="badge">{STATUS_NOTE}</span><br>
<b>Machine:</b> Windows 11, AMD Ryzen 7 5700U (CPU-only), Python 3.14.6 ·
<b>Dataset:</b> 2,105 Indian license-plate crops (Kaggle set), all images verified present.</p>

<h2>1 · Objective &amp; methodology</h2>
<p>Reproduce the evaluation methodology of the paper <i>"Edge-Deployed Ensemble OCR for
Real-Time Indian ANPR"</i> and benchmark <b>every runnable ANPR/OCR model in the repository</b>
on the provided <code>ANPR_DATASET.csv</code> under identical conditions: same crops, same
normalization (uppercase, non-alphanumerics stripped), same metrics, per-image latency
instrumentation, no model-specific preprocessing advantages.</p>
<div class="note"><b>Metrics implemented (full paper catalog):</b> full-plate exact-match
accuracy (primary), CER, character accuracy, mean edit distance, ED≤1 rate, state-code
accuracy, precision / recall / F1, Wilson 95% confidence interval, latency mean·std·P90·P99,
throughput (FPS), per-condition splits (easy/hard label, scene/license source).
Per-vehicle-type and detection mAP are <b>N/A</b> for this dataset (pre-cropped plates,
no vehicle labels).</div>

<h2>2 · Key engineering finding: the repo's engines were un-runnable — now fixed</h2>
<ul>
<li>The previous benchmark report stated this machine <i>cannot execute the OCR engines</i>.
Root cause found: the base CPython 3.14 directory shipped MSVC <b>14.29</b> runtimes, while
<code>torch</code> / <code>onnxruntime</code> binaries need MSVC ≥ 14.40 → DLL init failure
(<code>WinError 1114</code> on <code>c10.dll</code>).</li>
<li><b>Fix:</b> copied MSVC 14.44 redistributable DLLs into
<code>%LOCALAPPDATA%\\Python\\pythoncore-3.14-64</code> (the process EXE directory that wins
DLL search). After this, PyTorch 2.12, ONNX Runtime 1.27, EasyOCR, RapidOCR, PARSeq and
TrOCR all run live on Python 3.14.</li>
<li>Tesseract 5.4 installed via winget. Native PaddlePaddle remains impossible
(no Python-3.14 Windows wheel) — RapidOCR's <b>PP-OCRv4 ONNX</b> models (the same PaddleOCR
models, ONNX-exported) stand in for it.</li>
</ul>

<h2>3 · Model inventory (discovered automatically)</h2>
<table>
<tr><th>#</th><th>Model</th><th>Source / weights</th><th>Status</th></tr>
<tr><td>1</td><td>PARSeq-tiny zero-shot (+repair)</td><td>torch.hub baudm/parseq</td><td>✅ live</td></tr>
<tr><td>2</td><td>PARSeq-base zero-shot (+repair)</td><td>torch.hub baudm/parseq</td><td>✅ live</td></tr>
<tr><td>3</td><td>PARSeq-tiny + GCLD (grammar-constrained decoding)</td><td>gcd/parseq_gcd.py + plate DFA</td><td>✅ live</td></tr>
<tr><td>4</td><td>PARSeq-base + GCLD</td><td>gcd/parseq_gcd.py</td><td>✅ live</td></tr>
<tr><td>5</td><td>EasyOCR 1.7.2 (+repair)</td><td>pip weights</td><td>✅ live</td></tr>
<tr><td>6</td><td>RapidOCR PP-OCRv4 ONNX (+repair) — PaddleOCR stand-in</td><td>pip weights</td><td>✅ live</td></tr>
<tr><td>7</td><td>TrOCR-small-printed (+repair)</td><td>HF microsoft/trocr-small-printed</td><td>✅ live</td></tr>
<tr><td>8</td><td>TrOCR-base-printed (+repair)</td><td>HF microsoft/trocr-base-printed</td><td>✅ live</td></tr>
<tr><td>9</td><td>Tesseract 5.4 (+repair)</td><td>winget UB-Mannheim</td><td>✅ live</td></tr>
<tr><td>10</td><td>Eq.1 confidence-weighted ensemble (RapidOCR+EasyOCR)</td><td>paper §4.4 scoring re-implementation</td><td>✅ derived</td></tr>
<tr><td>11</td><td>IndianPlateFormatter repair variants of all engines</td><td>indian_plate_formatter.py</td><td>✅ derived</td></tr>
<tr><td>12</td><td>Netra deployed pipeline (recorded pseudo-labels)</td><td>trocr_training_data/labels.csv</td><td>⚠️ recorded</td></tr>
<tr><td>13</td><td>PaddleOCR PP-OCRv5 + GCLD teacher (recorded)</td><td>labels_paddle_gcld.csv</td><td>⚠️ recorded, GT-correlated</td></tr>
<tr><td>14</td><td>Gemini-2.5-flash VLM labeler (recorded, partial)</td><td>labels_gemini.csv</td><td>⚠️ recorded partial</td></tr>
<tr><td>15</td><td>YOLOv8s plate detector</td><td>best.mlpackage (CoreML)</td><td>❌ macOS-only format; best.pt/.onnx absent</td></tr>
<tr><td>16</td><td>Fine-tuned PARSeq / TrOCR checkpoints</td><td>gcd/checkpoints, trocr_indian_model</td><td>❌ weights not in repo (only train log)</td></tr>
<tr><td>17</td><td>PaddleOCR (native paddle)</td><td>—</td><td>❌ no cp314 Windows wheel</td></tr>
</table>

<div class="caveat"><b>Ground-truth provenance caveat:</b> ANPR_DATASET.csv labels were
bootstrapped from the PaddleOCR+GCLD teacher and then corrected — the two "recorded"
teacher rows are correlated with the ground truth and must be read as upper bounds,
not independent results. All live engine rows are unaffected.</div>

<div class="pagebreak"></div>
<h2>4 · Results to date</h2>
{results_table(rows)}

<h2>5 · Charts</h2>
{img64("accuracy.png")}
{img64("cer.png")}
{img64("latency_vs_accuracy.png")}
{img64("fps.png")}
{img64("confusions_parseq_base.png") or img64("confusions_rapidocr.png")}

<h2>6 · Findings so far</h2>
<ul>
<li><b>Grammar repair is highly effective on this dataset:</b> IndianPlateFormatter adds
<b>+10.1 accuracy points</b> to PARSeq-tiny (59.4% → 69.6%) — versus only +0.4 pts on the
night-heavy CSD-747 set. Daytime Kaggle crops leave mostly single-character,
grammar-recoverable errors.</li>
<li><b>The recorded PaddleOCR+GCLD teacher (94.6%)</b> tops the table but seeded the ground
truth (upper bound). The best <i>independent</i> live model so far is PARSeq-tiny+repair.</li>
<li><b>The deployed Netra pipeline's recorded pseudo-labels</b> score 60.4% on the 1,788 crops
it labeled — evidence that these crops are much harder than its 97.3% campus deployment
(smaller plates, multi-plate scenes, heavy occlusions).</li>
<li><b>Gemini-1.5/2.5-flash labeling</b> (recorded, partial) performs poorly on tight crops
(28% on its 155-row subset) — VLM labeling needed the full-scene context it did not get.</li>
<li>Latency (CPU laptop): PARSeq-tiny ≈ 124 ms/crop (8 FPS) — comfortably inside the paper's
520 ms Raspberry Pi 5 envelope even before quantisation.</li>
</ul>

<h2>7 · Remaining work (running now)</h2>
<ul>
<li>Benchmark chain in progress: parseq_base → rapidocr → easyocr → trocr_small →
parseq_tiny_gcld → parseq_base_gcld → trocr_base → tesseract (+ ensemble &amp; repair variants).</li>
<li>Final deliverables: complete ranking tables, per-condition analysis, failure/confusion
analysis per model, plots, and <code>evaluation_report.md</code>.</li>
</ul>

<p style="color:#777;margin-top:24px;">Artifacts: benchmark_analysis/run_model.py ·
bench_lib.py · compute_metrics.py · make_plots.py · preds/preds_&lt;model&gt;.csv ·
benchmark_metrics_kaggle.csv · ANPR_BENCHMARK_REPORT.md</p>
</body></html>"""

with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
print("wrote", OUT)
