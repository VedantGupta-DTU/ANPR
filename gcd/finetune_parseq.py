"""
finetune_parseq.py — Adapt PARSeq-tiny to Indian license plates on Apple MPS.

Training data: pipeline pseudo-labels (trocr_training_data/labels.csv) cleaned
by two filters motivated by the label audit:

  1. Grammar gate      — label must be accepted by the plate DFA.
  2. Disagreement gate — crops cut from the same source image whose labels
                         are near-duplicates (edit distance 1-3) but not equal
                         indicate teacher noise on that plate; the whole group
                         is dropped. Distant labels = genuinely different
                         plates in one photo, kept.

Two-line (tall) crops are excluded for v1; at inference tall crops go through
the existing dual-strip split before recognition.

Split is by source-image stem so near-duplicate crops never straddle
train/val.

Usage:
    python -m gcd.finetune_parseq --epochs 20 --batch-size 32
    python -m gcd.finetune_parseq --limit 64 --epochs 1   # smoke test
"""
import argparse
import csv
import os
import random
import re
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F  # noqa: F401  (kept for future loss variants)
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcd.plate_dfa import PlateDFA  # noqa: E402

CKPT_DIR = "gcd/checkpoints"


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


def source_stem(path: str) -> str:
    """kaggle_License (296)_0.jpg -> kaggle_License (296)"""
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_\d+$", "", stem)


def load_clean_samples(labels_csv: str, max_aspect: float = 0.7):
    dfa = PlateDFA()
    rows = [r for r in csv.DictReader(open(labels_csv)) if os.path.exists(r["image_path"])]

    kept, stats = [], defaultdict(int)
    by_stem = defaultdict(list)
    for r in rows:
        text = r["text"].strip().upper().replace(" ", "")
        if not (7 <= len(text) <= 11):
            stats["len"] += 1
            continue
        if not dfa.accepts(text):
            stats["grammar"] += 1
            continue
        by_stem[source_stem(r["image_path"])].append((r["image_path"], text))

    for stem, items in by_stem.items():
        labels = [t for _, t in items]
        noisy = any(
            0 < edit_distance(a, b) <= 3
            for i, a in enumerate(labels) for b in labels[i + 1:]
        )
        if noisy:
            stats["disagreement"] += len(items)
            continue
        for path, text in items:
            try:
                w, h = Image.open(path).size
            except Exception:
                stats["unreadable"] += 1
                continue
            if h / max(1, w) > max_aspect:
                stats["two_line"] += 1
                continue
            kept.append((path, text, stem))

    print(f"samples kept: {len(kept)}   dropped: {dict(stats)}")
    return kept


class NightAug:
    """Synthesize the CSD night-camera domain from daylight crops: IR-style
    green monochrome, contrast squash, sensor noise, blur, and the
    downscale-upscale footprint of a distant CCTV plate. Applied to half the
    training samples so the day domain is preserved."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        import cv2
        import numpy as np
        arr = np.asarray(img).astype(np.float32)
        lum = arr.mean(axis=2)
        c = random.uniform(0.35, 0.7)
        lum = (lum - lum.mean()) * c + lum.mean() * random.uniform(0.7, 1.1)
        g = lum * random.uniform(0.85, 1.10)
        rb = random.uniform(0.35, 0.75)
        out = np.stack([lum * rb, g, lum * rb * random.uniform(0.8, 1.2)], axis=2)
        out += np.random.normal(0, random.uniform(4, 14), out.shape)
        out = np.clip(out, 0, 255).astype(np.uint8)
        if random.random() < 0.6:
            k = random.choice([3, 5])
            out = cv2.GaussianBlur(out, (k, k), 0)
        if random.random() < 0.6:
            h, w = out.shape[:2]
            s = random.uniform(0.35, 0.7)
            small = cv2.resize(out, (max(8, int(w * s)), max(6, int(h * s))))
            out = cv2.resize(small, (w, h))
        from PIL import Image as _I
        return _I.fromarray(out)


class PlateCrops(Dataset):
    def __init__(self, samples, augment: bool):
        self.samples = samples
        base = [T.Resize((32, 128), T.InterpolationMode.BICUBIC),
                T.ToTensor(), T.Normalize(0.5, 0.5)]
        aug = [
            NightAug(p=0.5),
            T.RandomApply([T.RandomRotation(4, fill=127)], p=0.4),
            T.RandomApply([T.RandomPerspective(0.15, p=1.0, fill=127)], p=0.3),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
            T.RandomApply([T.GaussianBlur(3, (0.1, 1.6))], p=0.3),
        ]
        self.tf = T.Compose((aug if augment else []) + base)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, text, _ = self.samples[i]
        img = Image.open(path).convert("RGB")
        # PARSeq charsets are lowercase; predictions are uppercased downstream
        return self.tf(img), text.lower()


def collate(batch):
    imgs, labels = zip(*batch)
    return torch.stack(imgs), list(labels)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = correct = 0
    for imgs, labels in loader:
        logits = model(imgs.to(device))
        preds, _ = model.tokenizer.decode(logits.softmax(-1))
        for p, g in zip(preds, labels):
            n += 1
            correct += (p.lower() == g.lower())
    return correct / max(1, n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="trocr_training_data/labels.csv")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap sample count")
    ap.add_argument("--arch", default="parseq_tiny")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}")

    samples = load_clean_samples(args.labels)
    if args.limit:
        samples = samples[: args.limit]

    stems = sorted({s for _, _, s in samples})
    random.shuffle(stems)
    val_stems = set(stems[: max(1, len(stems) // 10)])
    train = [s for s in samples if s[2] not in val_stems]
    val = [s for s in samples if s[2] in val_stems]
    print(f"train: {len(train)}   val: {len(val)} (split by source image)")

    model = torch.hub.load("baudm/parseq", args.arch, pretrained=True, trust_repo=True)
    model = model.to(device).train()

    train_dl = DataLoader(PlateCrops(train, augment=True), batch_size=args.batch_size,
                          shuffle=True, num_workers=0, collate_fn=collate)
    val_dl = DataLoader(PlateCrops(val, augment=False), batch_size=64,
                        shuffle=False, num_workers=0, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(train_dl)),
        pct_start=0.1)

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{args.arch}_plates.pt")
    best_acc = -1.0

    zs_acc, n_val = evaluate(model, val_dl, device)
    print(f"zero-shot val exact-match: {zs_acc*100:.2f}% (n={n_val})")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, (imgs, labels) in enumerate(train_dl, 1):
            imgs = imgs.to(device)
            # plain AR cross-entropy (base-class loss; no Lightning trainer needed)
            _, loss, _ = model.forward_logits_loss(imgs, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 20 == 0:
                print(f"  ep{epoch} step {step}/{len(train_dl)} "
                      f"loss={running/step:.4f}", flush=True)

        acc, _ = evaluate(model, val_dl, device)
        print(f"epoch {epoch}: train_loss={running/max(1,len(train_dl)):.4f} "
              f"val_acc={acc*100:.2f}%  ({time.time()-t0:.0f}s)")
        if acc > best_acc:
            best_acc = acc
            torch.save({"arch": args.arch, "state_dict": model.state_dict(),
                        "val_acc": acc, "epoch": epoch}, ckpt_path)
            print(f"  ✓ saved {ckpt_path} (val_acc={acc*100:.2f}%)")

    print(f"\nbest val exact-match: {best_acc*100:.2f}%  -> {ckpt_path}")


if __name__ == "__main__":
    main()
