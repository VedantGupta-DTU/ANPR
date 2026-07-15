"""
trocr_reader.py — TrOCR-based OCR Reader for Indian License Plates

Integrates a fine-tuned TrOCR model as a third OCR engine in the
Netra AI ensemble. Can be used standalone or as a Tier-2 escalation
engine when PaddleOCR + EasyOCR disagree.

Usage (standalone):
    python trocr_reader.py --input test_images/ --model-path trocr_indian_model/final

Integration:
    from trocr_reader import TrOCRReader
    reader = TrOCRReader(model_path="trocr_indian_model/final")
    text = reader.read_plate("plate_crop.jpg")
"""

import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from typing import Optional, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indian_plate_formatter import IndianPlateFormatter
from ocr_reader import preprocess_plate_image, is_bike_plate_image
import re


class TrOCRReader:
    """Fine-tuned TrOCR reader for Indian license plates."""

    def __init__(self, model_path: str = "trocr_indian_model/final",
                 format_indian: bool = True, device: str = None):
        self.model_path = model_path
        self.format_indian = format_indian
        self.indian_formatter = IndianPlateFormatter() if format_indian else None
        self.model = None
        self.processor = None
        self._loaded = False

        # Auto-detect device
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

    def load_model(self):
        if self._loaded:
            return
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        print(f"Loading TrOCR from {self.model_path} on {self.device}...")
        self.processor = TrOCRProcessor.from_pretrained(self.model_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_path)
        self.model = self.model.eval().to(self.device)
        self._loaded = True
        print("TrOCR loaded!")

    def _ocr_image(self, img: np.ndarray) -> tuple:
        """
        Run TrOCR inference on a numpy image (BGR).
        Returns (text, confidence).
        """
        # Convert BGR numpy to RGB PIL
        if len(img.shape) == 2:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(img_rgb)

        pixel_values = self.processor(pil_image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                max_length=16,
                num_beams=4,
                output_scores=True,
                return_dict_in_generate=True,
            )

        # Decode text
        pred_ids = outputs.sequences
        text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        text = text.strip().upper()

        # Estimate confidence from sequence scores
        if hasattr(outputs, 'sequences_scores') and outputs.sequences_scores is not None:
            confidence = torch.exp(outputs.sequences_scores).item()
        else:
            confidence = 0.5  # default if scores unavailable

        return text, confidence

    def read_plate(self, image_path: str) -> str:
        """Read a plate crop image and return the recognized text."""
        if not self._loaded:
            self.load_model()

        bike_plate = is_bike_plate_image(image_path)
        variants = preprocess_plate_image(image_path)

        best_text = ""
        best_score = -1
        half_texts = []

        for idx, variant in enumerate(variants):
            raw, conf = self._ocr_image(variant)
            if not raw:
                continue

            # Track half-image results for bike plates
            if bike_plate and idx >= 6:
                half_texts.append(raw.strip())

            if self.indian_formatter:
                is_valid, formatted = self.indian_formatter.validate_plate(raw)

                clean_fmt = formatted.replace(' ', '')
                clean_raw = re.sub(r'[^A-Z0-9]', '', raw.upper())
                diff = abs(len(clean_raw) - len(clean_fmt))

                # Score: validity bonus + length + confidence
                score = (100 + len(clean_fmt) - (diff * 2)) if is_valid else len(clean_fmt)
                score += int(conf * 10)  # add confidence bonus

                # Character similarity bonus
                if is_valid and len(clean_raw) == len(clean_fmt):
                    matching = sum(1 for a, b in zip(clean_raw, clean_fmt) if a == b)
                    score += matching

                if score > best_score:
                    best_score = score
                    best_text = formatted
            else:
                if len(raw) > len(best_text) and len(raw) < 16:
                    best_text = raw

        # Bike plate: try combining halves
        if bike_plate and len(half_texts) >= 2 and self.indian_formatter:
            for i in range(0, len(half_texts) - 1, 2):
                combined = half_texts[i] + ' ' + half_texts[i + 1]
                is_valid, formatted = self.indian_formatter.validate_plate(combined)

                clean_fmt = formatted.replace(' ', '')
                clean_raw = re.sub(r'[^A-Z0-9]', '', combined.upper())
                diff = abs(len(clean_raw) - len(clean_fmt))
                score = (100 + len(clean_fmt) - (diff * 2)) if is_valid else len(clean_fmt)

                if score > best_score:
                    best_score = score
                    best_text = formatted

        return best_text if best_text else "UNREADABLE"

    def read_plate_with_validation(self, image_path: str) -> dict:
        """Read plate and return detailed validation info."""
        if not self._loaded:
            self.load_model()

        img = cv2.imread(image_path)
        if img is None:
            return {'raw': '', 'formatted': '', 'is_valid': False, 'confidence': 0.0}

        raw, confidence = self._ocr_image(img)

        if self.indian_formatter:
            is_valid, formatted = self.indian_formatter.validate_plate(raw)
            return {
                'raw': raw,
                'formatted': formatted,
                'is_valid': is_valid,
                'confidence': confidence,
                'engine': 'trocr'
            }

        return {
            'raw': raw,
            'formatted': raw,
            'is_valid': False,
            'confidence': confidence,
            'engine': 'trocr'
        }


# ─────────────────────────────────────────────────────────────────
# Upgraded Ensemble: PaddleOCR + EasyOCR + TrOCR
# ─────────────────────────────────────────────────────────────────

class TripleEnsembleOCRReader:
    """
    Three-engine ensemble OCR reader.

    Tier-1: PaddleOCR + EasyOCR (fast, run on every frame)
    Tier-2: TrOCR (heavier, invoked only when Tier-1 engines disagree
            or produce low-confidence / invalid results)

    This tiered approach ensures edge-deployable latency while
    providing transformer-based recognition for difficult plates.
    """

    def __init__(self, trocr_model_path: str = "trocr_indian_model/final",
                 format_indian: bool = True,
                 confidence_threshold: float = 0.7):
        self.format_indian = format_indian
        self.indian_formatter = IndianPlateFormatter() if format_indian else None
        self.confidence_threshold = confidence_threshold

        # Tier-1 engines
        from ocr_reader import PaddleOCRReader, EasyOCRReader
        self.paddle = PaddleOCRReader(format_indian=format_indian)
        self.easyocr = EasyOCRReader(format_indian=format_indian)

        # Tier-2 engine
        self.trocr = TrOCRReader(
            model_path=trocr_model_path,
            format_indian=format_indian
        )

        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        print("Loading Triple Ensemble OCR (PaddleOCR + EasyOCR + TrOCR)...")
        self.paddle.load_model()
        self.easyocr.load_model()
        self.trocr.load_model()
        self._loaded = True
        print("All engines loaded!")

    def _should_escalate_to_tier2(self, paddle_result: dict, easy_result: dict) -> bool:
        """
        Determine whether to invoke TrOCR (Tier-2) based on Tier-1 results.

        Escalation triggers:
        1. Neither engine produces a valid Indian plate
        2. Engines disagree (different formatted outputs)
        3. Both produce very short output (< 6 chars)
        """
        paddle_valid = paddle_result.get('is_valid', False)
        easy_valid = easy_result.get('is_valid', False)

        # Trigger 1: neither valid
        if not paddle_valid and not easy_valid:
            return True

        # Trigger 2: disagreement
        p_text = paddle_result.get('formatted', '').replace(' ', '')
        e_text = easy_result.get('formatted', '').replace(' ', '')
        if paddle_valid and easy_valid and p_text != e_text:
            return True

        # Trigger 3: very short output from both
        if len(p_text) < 6 and len(e_text) < 6:
            return True

        return False

    def read_plate(self, image_path: str) -> str:
        if not self._loaded:
            self.load_model()

        # ── Tier-1: PaddleOCR + EasyOCR ──
        paddle_result = self.paddle.read_plate_with_validation(image_path)
        easy_result = self.easyocr.read_plate_with_validation(image_path)

        # Quick resolution if Tier-1 agrees
        if (paddle_result.get('is_valid') and easy_result.get('is_valid')
                and paddle_result['formatted'].replace(' ', '') ==
                easy_result['formatted'].replace(' ', '')):
            # Both valid AND agree → high confidence, skip Tier-2
            return paddle_result['formatted']

        # ── Tier-2: TrOCR escalation ──
        if self._should_escalate_to_tier2(paddle_result, easy_result):
            trocr_result = self.trocr.read_plate_with_validation(image_path)
        else:
            trocr_result = {'is_valid': False, 'formatted': '', 'raw': ''}

        # ── Final selection: pick best across all three ──
        candidates = [
            (paddle_result, 'paddle'),
            (easy_result, 'easyocr'),
            (trocr_result, 'trocr'),
        ]

        best_text = ""
        best_score = -1

        for result, engine_name in candidates:
            if not result.get('formatted'):
                continue

            text = result['formatted']
            is_valid = result.get('is_valid', False)
            conf = result.get('confidence', 0.5)
            clean = text.replace(' ', '')

            # Scoring formula (Equation 1 from paper)
            sim = 1.0  # within-engine, similarity is 1
            score = (1000 * conf * (0.5 + sim) + len(clean)) if is_valid \
                else (100 * conf * (0.5 + sim) + len(clean))

            if score > best_score:
                best_score = score
                best_text = text

        return best_text if best_text else "UNREADABLE"

    def read_plate_with_validation(self, image_path: str) -> dict:
        if not self._loaded:
            self.load_model()

        paddle_result = self.paddle.read_plate_with_validation(image_path)
        easy_result = self.easyocr.read_plate_with_validation(image_path)

        # Check escalation
        if self._should_escalate_to_tier2(paddle_result, easy_result):
            trocr_result = self.trocr.read_plate_with_validation(image_path)
        else:
            trocr_result = {'is_valid': False, 'formatted': '', 'raw': '',
                            'engine': 'trocr'}

        # Pick best
        for result in [paddle_result, easy_result, trocr_result]:
            if result.get('is_valid'):
                return result

        # None valid — pick longest
        candidates = [paddle_result, easy_result, trocr_result]
        candidates = [c for c in candidates if c.get('formatted')]
        if candidates:
            return max(candidates, key=lambda c: len(c.get('formatted', '')))

        return {'raw': '', 'formatted': 'UNREADABLE', 'is_valid': False,
                'engine': 'none'}


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import config

    parser = argparse.ArgumentParser(description="TrOCR plate reader")
    parser.add_argument("--input", "-i", required=True, help="Image or directory")
    parser.add_argument("--model-path", default="trocr_indian_model/final",
                        help="Path to fine-tuned TrOCR model")
    parser.add_argument("--engine", choices=["trocr", "triple"],
                        default="trocr", help="Engine mode")
    args = parser.parse_args()

    if args.engine == "trocr":
        reader = TrOCRReader(model_path=args.model_path)
    else:
        reader = TripleEnsembleOCRReader(trocr_model_path=args.model_path)

    if os.path.isfile(args.input):
        images = [args.input]
    else:
        images = [os.path.join(args.input, f) for f in os.listdir(args.input)
                  if os.path.splitext(f)[1].lower() in config.IMAGE_EXTENSIONS]

    print(f"\nProcessing {len(images)} images with {args.engine}...")
    for img_path in images:
        text = reader.read_plate(img_path)
        print(f"  {os.path.basename(img_path)}: {text}")
