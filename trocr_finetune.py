"""
trocr_finetune.py — Fine-tune TrOCR on Indian License Plate Crops

Fine-tunes microsoft/trocr-base-printed on prepared Indian license plate
training data for use as a third OCR engine in the Netra AI ensemble.

Usage:
    python trocr_finetune.py \
        --csv trocr_training_data/labels.csv \
        --output-dir trocr_indian_model \
        --epochs 15 \
        --batch-size 8

Requirements:
    pip install transformers datasets evaluate jiwer pillow torch
"""

import os
import sys
import argparse
import csv
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────────
# Custom Dataset
# ─────────────────────────────────────────────────────────────────

class IndianPlateDataset(Dataset):
    """Dataset for (plate_crop_image, plate_text) pairs."""

    def __init__(self, csv_path, processor, max_target_length=16):
        self.processor = processor
        self.max_target_length = max_target_length
        self.data = []

        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = row['image_path']
                text = row['text'].strip()
                if os.path.exists(img_path) and 4 <= len(text) <= 14:
                    self.data.append((img_path, text))

        print(f"Loaded {len(self.data)} training samples from {csv_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, text = self.data[idx]

        # Load and preprocess image
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        # Encode text labels
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        # Replace padding token id with -100 so it's ignored by loss
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


# ─────────────────────────────────────────────────────────────────
# Compute Metrics
# ─────────────────────────────────────────────────────────────────

def compute_cer(pred_texts, label_texts):
    """Compute Character Error Rate."""
    total_chars = 0
    total_errors = 0
    for pred, label in zip(pred_texts, label_texts):
        # Simple edit distance
        m, n = len(pred), len(label)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred[i-1] == label[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        total_errors += dp[m][n]
        total_chars += max(n, 1)
    return total_errors / max(total_chars, 1)


# ─────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────

def train(args):
    from transformers import (
        TrOCRProcessor,
        VisionEncoderDecoderModel,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        default_data_collator,
    )

    print("=" * 60)
    print("TrOCR Fine-Tuning for Indian License Plates")
    print("=" * 60)

    # ── Load model and processor ──
    print(f"\nLoading base model: {args.base_model}")
    processor = TrOCRProcessor.from_pretrained(args.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.base_model)

    # Set special tokens
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # Generation config
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = 16
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.length_penalty = 2.0
    model.config.num_beams = 4

    # ── Prepare datasets ──
    print(f"\nLoading training data from: {args.csv}")
    full_dataset = IndianPlateDataset(args.csv, processor, max_target_length=16)

    # Split: 90% train, 10% validation
    total = len(full_dataset)
    val_size = max(int(total * 0.1), 10)
    train_size = total - val_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=generator
    )

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # ── Device ──
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  Device: {device}")

    # ── Training arguments ──
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=(device == "cuda"),
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=0,  # Safe for all platforms
        report_to="none",
        seed=42,
    )

    # ── Custom compute_metrics for Trainer ──
    def compute_metrics_fn(pred):
        labels_ids = pred.label_ids
        pred_ids = pred.predictions

        # Replace -100 with pad token for decoding
        labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

        # Clean
        pred_str = [s.replace(' ', '').upper() for s in pred_str]
        label_str = [s.replace(' ', '').upper() for s in label_str]

        # Exact match accuracy
        correct = sum(1 for p, l in zip(pred_str, label_str) if p == l)
        accuracy = correct / max(len(pred_str), 1)

        # CER
        cer = compute_cer(pred_str, label_str)

        return {"accuracy": accuracy, "cer": cer}

    # ── Train ──
    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=processor,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics_fn,
        data_collator=default_data_collator,
    )

    print(f"\nStarting training for {args.epochs} epochs...")
    trainer.train()

    # ── Save final model ──
    final_path = os.path.join(args.output_dir, "final")
    print(f"\nSaving final model to: {final_path}")
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)

    # ── Final evaluation ──
    print("\nFinal evaluation on validation set:")
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print(f"\n{'='*60}")
    print(f"Training complete! Model saved to: {final_path}")
    print(f"To use in the pipeline: python ocr_reader.py --engine trocr --model-path {final_path}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────
# Quick Inference Test
# ─────────────────────────────────────────────────────────────────

def test_inference(args):
    """Quick test of the fine-tuned model on a few images."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    model_path = os.path.join(args.output_dir, "final")
    print(f"\nLoading fine-tuned model from: {model_path}")

    processor = TrOCRProcessor.from_pretrained(model_path)
    model = VisionEncoderDecoderModel.from_pretrained(model_path)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)

    # Read first 10 samples from CSV
    with open(args.csv, 'r') as f:
        reader = csv.DictReader(f)
        samples = []
        for i, row in enumerate(reader):
            if i >= 10:
                break
            samples.append((row['image_path'], row['text']))

    print(f"\nTesting on {len(samples)} samples:")
    print(f"{'GT':<15} {'Predicted':<15} {'Match'}")
    print("-" * 45)

    correct = 0
    for img_path, gt_text in samples:
        image = Image.open(img_path).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_length=16, num_beams=4)

        pred_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        pred_clean = pred_text.replace(' ', '').upper()
        gt_clean = gt_text.replace(' ', '').upper()

        match = "✓" if pred_clean == gt_clean else "✗"
        if pred_clean == gt_clean:
            correct += 1
        print(f"{gt_clean:<15} {pred_clean:<15} {match}")

    print(f"\nAccuracy: {correct}/{len(samples)} ({correct/max(len(samples),1)*100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR for Indian plates")
    parser.add_argument("--csv", required=True, help="Training CSV from prepare_kaggle_data.py")
    parser.add_argument("--output-dir", default="trocr_indian_model",
                        help="Directory to save checkpoints and final model")
    parser.add_argument("--base-model", default="microsoft/trocr-base-printed",
                        help="HuggingFace base model name")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=4e-5, help="Learning rate")
    parser.add_argument("--test-only", action="store_true",
                        help="Skip training, just test the saved model")
    args = parser.parse_args()

    if args.test_only:
        test_inference(args)
    else:
        train(args)
        test_inference(args)
