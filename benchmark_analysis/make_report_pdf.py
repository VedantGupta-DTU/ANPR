"""
make_report_pdf.py — compile the full analysis (all markdown deliverables +
plots) into one presentation-ready PDF via styled HTML + Edge headless.

Run with the repo venv (Python 3.14) from the ANPR repo root:
    python benchmark_analysis/make_report_pdf.py
Output: benchmark_analysis/ANPR_Analysis_Report.pdf
"""
import base64
import os
import subprocess
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BA = os.path.join(ROOT, "benchmark_analysis")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

SECTIONS = [
    ("Executive Summary", "executive_summary.md"),
    ("1 · Environment Report", "environment_report.md"),
    ("2 · Discovered Models", "discovered_models.md"),
    ("3 · Benchmark Report (CSD-747)", "ANPR_BENCHMARK_REPORT.md"),
    ("4 · Latency Report", "latency_report.md"),
    ("5 · Reviewer Analysis", "review_analysis.md"),
    ("6 · Gap Analysis", "gap_analysis.md"),
    ("7 · Novelty & Evaluation Proposals", "novelty_proposals.md"),
    ("8 · Research Improvement Plan", "research_improvement_plan.md"),
]

CSS = """
@page { size: A4; margin: 18mm 15mm; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5px;
       color: #1a232e; line-height: 1.45; margin: 0; }
.cover { text-align: center; padding-top: 220px; page-break-after: always; }
.cover h1 { font-size: 30px; margin-bottom: 6px; color: #0b3d66; }
.cover .sub { font-size: 15px; color: #445; }
.cover .meta { margin-top: 40px; font-size: 12px; color: #667; }
.section { page-break-before: always; }
h1 { font-size: 19px; color: #0b3d66; border-bottom: 2.5px solid #0b3d66;
     padding-bottom: 4px; margin-top: 4px;}
h2 { font-size: 14.5px; color: #14507f; margin-top: 18px; }
h3 { font-size: 12.5px; color: #1a5f8a; }
table { border-collapse: collapse; margin: 8px 0; width: 100%;
        font-size: 9.3px; }
th { background: #0b3d66; color: #fff; padding: 4px 6px; text-align: left; }
td { border: 1px solid #c9d4de; padding: 3px 6px; }
tr:nth-child(even) td { background: #f2f6fa; }
code { background: #eef2f6; padding: 1px 4px; border-radius: 3px;
       font-family: Consolas, monospace; font-size: 9.3px; }
pre { background: #f4f6f8; border: 1px solid #dde4ea; border-radius: 4px;
      padding: 8px; font-size: 9px; overflow-x: hidden;
      white-space: pre-wrap; word-wrap: break-word; }
pre code { background: none; padding: 0; }
blockquote { border-left: 3px solid #4a90c2; margin: 8px 0;
             padding: 2px 12px; color: #345; background: #f4f8fb; }
img { max-width: 100%; }
strong { color: #10314d; }
"""


def img_b64(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def main():
    md = markdown.Markdown(extensions=["tables", "fenced_code"])
    parts = [f"<style>{CSS}</style>"]
    parts.append(
        '<div class="cover">'
        "<h1>Indian ANPR — Full System Analysis</h1>"
        '<div class="sub">Controlled Benchmarks · Latency Profiling · '
        "Reviewer Response · Novelty Roadmap</div>"
        '<div class="sub" style="margin-top:10px">Edge-Deployed Ensemble OCR '
        "for Real-Time Indian ANPR (ICDAR-WML 2026 #17) — resubmission "
        "package</div>"
        '<div class="meta">Campus Surveillance Dataset CSD-747 · '
        "18 July 2026</div></div>")

    for title, fname in SECTIONS:
        path = os.path.join(BA, fname)
        if not os.path.exists(path):
            print(f"skip (missing): {fname}")
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        html = md.convert(text)
        md.reset()
        parts.append(f'<div class="section">{html}</div>')

    # plots appendix
    plots_dir = os.path.join(BA, "plots")
    if os.path.isdir(plots_dir):
        imgs = [f for f in sorted(os.listdir(plots_dir)) if f.endswith(".png")]
        if imgs:
            block = '<div class="section"><h1>Appendix · Plots</h1>'
            for f in imgs:
                block += (f"<h3>{f}</h3>"
                          f'<img src="{img_b64(os.path.join(plots_dir, f))}"/>')
            block += "</div>"
            parts.append(block)

    html_path = os.path.join(BA, "ANPR_Analysis_Report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><meta charset='utf-8'>"
                "<title>ANPR Analysis Report</title></head><body>"
                + "\n".join(parts) + "</body></html>")
    print(f"html -> {html_path}")

    pdf_path = os.path.join(BA, "ANPR_Analysis_Report.pdf")
    subprocess.run([EDGE, "--headless", "--disable-gpu",
                    f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer",
                    "file:///" + html_path.replace("\\", "/")],
                   check=True, timeout=180)
    size = os.path.getsize(pdf_path)
    print(f"pdf -> {pdf_path} ({size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
