"""
eval_recognizer.py — Controlled evaluation of recognizers on the CSD-747 crops.

All methods see the *same* uncontaminated plate crops (gcd/eval_crops), so the
resulting table is the controlled comparison the reviewers asked for.

Metrics: exact-match accuracy, CER (Levenshtein / GT length), Wilson 95% CI.
Per-image predictions are written next to the manifest for later analysis
(McNemar tests between systems, failure inspection).

Tall crops (aspect > 0.7) are two-line candidates: they are split into
overlapping horizontal strips (same rule as the deployed system), the strips
are recognized separately, and the concatenation is used.

Usage:
    python -m gcd.eval_recognizer --arch parseq_tiny                # zero-shot
    python -m gcd.eval_recognizer --arch parseq_tiny --ckpt gcd/checkpoints/parseq_tiny_plates.pt
"""
import argparse
import csv
import math
import os
import sys

import torch
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            t = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = t
    return dp[n]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


import cv2
import numpy as np


def _enhance_variants(img: Image.Image):
    """Inference-time enhancement variants, mirroring the deployed system's
    preprocessing: raw, CLAHE (contrast), gamma-brightened (night)."""
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    out = [img]

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    clahe = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    out.append(Image.fromarray(cv2.cvtColor(clahe, cv2.COLOR_BGR2RGB)))

    inv = 1.0 / 0.4  # gamma 0.4 = strong brightening
    table = (np.arange(256) / 255.0) ** (1.0 / inv) * 255
    bright = cv2.LUT(bgr, table.astype("uint8"))
    out.append(Image.fromarray(cv2.cvtColor(bright, cv2.COLOR_BGR2RGB)))
    return out


class ParseqRecognizer:
    def __init__(self, arch: str, ckpt: str = None, device: str = None,
                 pad: int = 0, tta: bool = False):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.pad = pad
        self.tta = tta
        self.model = torch.hub.load("baudm/parseq", arch, pretrained=True,
                                    trust_repo=True)
        self.name = arch + ("_zeroshot" if not ckpt else "_ft")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu")
            self.model.load_state_dict(state["state_dict"])
            self.name = f"{arch}_ft_ep{state.get('epoch', '?')}"
        if pad:
            self.name += f"_pad{pad}"
        if tta:
            self.name += "_tta"
        self.model = self.model.to(self.device).eval()
        self.tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])

    def _prep(self, img: Image.Image) -> Image.Image:
        if self.pad:
            arr = cv2.copyMakeBorder(np.array(img), self.pad, self.pad,
                                     self.pad, self.pad, cv2.BORDER_REPLICATE)
            img = Image.fromarray(arr)
        return img

    @torch.no_grad()
    def _read_one(self, img: Image.Image):
        x = self.tf(img).unsqueeze(0).to(self.device)
        logits = self.model(x)
        text, probs = self.model.tokenizer.decode(logits.softmax(-1))
        conf = float(probs[0].prod()) if len(probs[0]) else 0.0
        return text[0].upper(), conf

    @torch.no_grad()
    def read(self, img: Image.Image) -> str:
        img = self._prep(img)
        variants = _enhance_variants(img) if self.tta else [img]
        best_text, best_conf = "", -1.0
        for v in variants:
            t, c = self._read_one(v)
            if c > best_conf:
                best_text, best_conf = t, c
        return best_text


def read_with_strip_split(rec, img: Image.Image, aspect_thr: float = 0.7) -> str:
    w, h = img.size
    if w > 0 and h / w > aspect_thr:
        overlap = max(int(h * 0.25), 8)
        mid = h // 2
        top = img.crop((0, 0, w, min(h, mid + overlap)))
        bottom = img.crop((0, max(0, mid - overlap), w, h))
        return (rec.read(top) + rec.read(bottom)).upper()
    return rec.read(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="ANPR DATASET - Sheet1 (1).csv")
    ap.add_argument("--crops", default="gcd/eval_crops")
    ap.add_argument("--arch", default="parseq_tiny")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pad", type=int, default=0,
                    help="replicate-pad crops by N px before recognition")
    ap.add_argument("--tta", action="store_true",
                    help="confidence-max over raw/CLAHE/gamma variants")
    ap.add_argument("--out", default=None, help="per-image prediction CSV")
    args = ap.parse_args()

    gt = {}
    cond = {}
    for r in csv.DictReader(open(args.gt)):
        iid = int(r["image_id"])
        gt[iid] = r["ground_truth_plate"].strip().upper().replace(" ", "")
        cond[iid] = r["condition"].strip().upper()

    rec = ParseqRecognizer(args.arch, args.ckpt, pad=args.pad, tta=args.tta)
    print(f"recognizer: {rec.name}  device: {rec.device}")

    rows = []
    n = correct = 0
    edit_sum = len_sum = 0
    for iid in sorted(gt):
        path = os.path.join(args.crops, f"{iid:03d}.jpg")
        if not os.path.exists(path):
            continue
        img = Image.open(path).convert("RGB")
        pred = read_with_strip_split(rec, img).replace(" ", "")
        g = gt[iid]
        ok = pred == g
        n += 1
        correct += ok
        ed = edit_distance(g, pred)
        edit_sum += ed
        len_sum += max(len(g), 1)
        rows.append({"image_id": iid, "gt": g, "pred": pred,
                     "correct": int(ok), "edit": ed, "condition": cond[iid]})
        if n % 100 == 0:
            print(f"  [{n}] acc so far {100*correct/n:.2f}%", flush=True)

    acc = correct / max(1, n)
    cer = edit_sum / max(1, len_sum)
    lo, hi = wilson_ci(correct, n)
    print(f"\n=== {rec.name} on CSD crops (n={n}) ===")
    print(f"exact-match: {correct}/{n} = {100*acc:.2f}%  "
          f"(Wilson 95% CI [{100*lo:.1f}, {100*hi:.1f}])")
    print(f"CER: {100*cer:.2f}%")

    out = args.out or os.path.join(args.crops, f"preds_{rec.name}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"per-image predictions -> {out}")


if __name__ == "__main__":
    main()
