"""
relabel_crops.py — Regenerate training-crop labels with a stronger teacher.

Teachers:
  paddle_gcld — PP-OCRv5 lattice + grammar-constrained CTC beam search
                (local, fast; corrects the original pipeline labels'
                in-grammar errors, see gcd/DESIGN.md)
  gemini      — Gemini 2.5 Flash via REST (needs GEMINI_API_KEY env var).
                Resumable: already-labelled paths are skipped, output is
                appended after every image, adaptive backoff on 429/5xx.

Both teachers emit: image_path, text, conf/status. A grammar flag column
records whether the label parses under the plate DFA (labels are NOT
filtered here — filtering is the training script's decision).

Usage:
    python -m gcd.relabel_crops --teacher paddle_gcld
    GEMINI_API_KEY=... python -m gcd.relabel_crops --teacher gemini
"""
import argparse
import base64
import csv
import json
import os
import re
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcd.plate_dfa import PlateDFA  # noqa: E402

CROPS_DIR = "trocr_training_data/crops"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              f"{GEMINI_MODEL}:generateContent")
PROMPT = (
    "Read this Indian vehicle license plate crop. Reply with ONLY the plate "
    "characters: uppercase letters and digits, no spaces, no punctuation, no "
    "explanation. If it is unreadable or not a license plate, reply UNREADABLE."
)


def list_crops():
    return sorted(
        os.path.join(CROPS_DIR, f) for f in os.listdir(CROPS_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def load_done(out_csv):
    if not os.path.exists(out_csv):
        return set()
    with open(out_csv, newline="") as f:
        return {r["image_path"] for r in csv.DictReader(f)}


def open_writer(out_csv, fieldnames):
    exists = os.path.exists(out_csv)
    f = open(out_csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if not exists:
        w.writeheader()
        f.flush()
    return f, w


# ----------------------------------------------------------------------
def run_paddle_gcld(out_csv):
    from gcd.paddle_lattice import PaddleRecLattice, GCD_CHARSET
    from gcd.ctc_decoder import ctc_gcd_beam_search
    from gcd.eval_paddle_gcd import crop_lattice

    lat = PaddleRecLattice()
    dfa = PlateDFA()
    done = load_done(out_csv)
    f, w = open_writer(out_csv, ["image_path", "text", "conf", "grammar_ok"])

    todo = [p for p in list_crops() if p not in done]
    print(f"paddle_gcld teacher: {len(todo)} crops to label "
          f"({len(done)} already done)")
    for i, path in enumerate(todo, 1):
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        lp = crop_lattice(lat, bgr)
        hyps = ctc_gcd_beam_search(lp, GCD_CHARSET, 0, dfa=dfa,
                                   lambda_g=1.0, beam_width=24, nbest=1)
        if hyps:
            text = hyps[0].text
            conf = round(float(hyps[0].am_score) / max(1, len(text)), 4)
        else:
            text, conf = "", 0.0
        w.writerow({"image_path": path, "text": text, "conf": conf,
                    "grammar_ok": int(bool(text) and dfa.accepts(text))})
        if i % 200 == 0:
            f.flush()
            print(f"  [{i}/{len(todo)}]", flush=True)
    f.close()
    print(f"done -> {out_csv}")


# ----------------------------------------------------------------------
def gemini_call(api_key, img_b64, max_retries=6):
    import requests
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
            {"text": PROMPT},
        ]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
    }
    delay = 2.0
    for _ in range(max_retries):
        resp = requests.post(f"{GEMINI_URL}?key={api_key}", json=body,
                             timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts).strip(), "ok"
            except (KeyError, IndexError):
                return "", f"empty:{json.dumps(data)[:120]}"
        if resp.status_code in (429, 500, 503):
            time.sleep(delay)
            delay = min(delay * 2, 60)
            continue
        return "", f"http{resp.status_code}:{resp.text[:120]}"
    return "", "retries_exhausted"


def run_gemini(out_csv):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not set")
    dfa = PlateDFA()
    done = load_done(out_csv)
    f, w = open_writer(out_csv, ["image_path", "text", "status", "grammar_ok"])

    todo = [p for p in list_crops() if p not in done]
    print(f"gemini teacher: {len(todo)} crops to label ({len(done)} done)")
    for i, path in enumerate(todo, 1):
        with open(path, "rb") as imgf:
            b64 = base64.b64encode(imgf.read()).decode()
        raw, status = gemini_call(api_key, b64)
        text = re.sub(r"[^A-Z0-9]", "", raw.upper())
        if "UNREADABLE" in raw.upper():
            text = "UNREADABLE"
        w.writerow({"image_path": path, "text": text, "status": status,
                    "grammar_ok": int(bool(text) and text != "UNREADABLE"
                                      and dfa.accepts(text))})
        f.flush()
        if i % 50 == 0:
            print(f"  [{i}/{len(todo)}] last={text} ({status})", flush=True)
        time.sleep(1.2)  # stay under free-tier RPM; backoff handles the rest
    f.close()
    print(f"done -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["paddle_gcld", "gemini"],
                    required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"trocr_training_data/labels_{args.teacher}.csv"
    if args.teacher == "paddle_gcld":
        run_paddle_gcld(out)
    else:
        run_gemini(out)


if __name__ == "__main__":
    main()
