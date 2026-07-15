"""
prepare_kaggle_data.py — Prepare Kaggle Indian License Plates for TrOCR Training

This script:
1. Reads YOLO-format bounding box labels from the Kaggle dataset
2. Crops license plate regions from full images
3. Runs our existing PaddleOCR pipeline to generate text pseudo-labels
4. Validates labels with IndianPlateFormatter (keeps only valid plates)
5. Outputs a clean CSV: (crop_path, plate_text) for TrOCR fine-tuning

Usage:
    python prepare_kaggle_data.py \
        --images-dir kaggle_data/images \
        --labels-dir kaggle_data/labels \
        --output-dir trocr_training_data \
        --output-csv trocr_training_data/labels.csv
"""

import os
import sys
import csv
import cv2
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_yolo_label(label_path, img_w, img_h):
    """Parse YOLO format label file and return list of (x1, y1, x2, y2) bboxes."""
    bboxes = []
    if not os.path.exists(label_path):
        return bboxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            # YOLO format: class x_center y_center width height (all normalised)
            _, xc, yc, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = int((xc - w / 2) * img_w)
            y1 = int((yc - h / 2) * img_h)
            x2 = int((xc + w / 2) * img_w)
            y2 = int((yc + h / 2) * img_h)
            # Clamp to image boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_w, x2)
            y2 = min(img_h, y2)
            if x2 - x1 > 10 and y2 - y1 > 5:  # minimum viable crop
                bboxes.append((x1, y1, x2, y2))
    return bboxes


def main():
    parser = argparse.ArgumentParser(description="Prepare Kaggle data for TrOCR training")
    parser.add_argument("--images-dir", required=True, help="Path to Kaggle images folder")
    parser.add_argument("--labels-dir", required=True, help="Path to Kaggle labels folder")
    parser.add_argument("--output-dir", default="trocr_training_data/crops",
                        help="Directory to save cropped plate images")
    parser.add_argument("--output-csv", default="trocr_training_data/labels.csv",
                        help="Output CSV with (image_path, plate_text)")
    parser.add_argument("--also-use-campus", default=None,
                        help="Path to campus dataset CSV (ANPR DATASET - Sheet1 (1).csv) to include verified labels")
    parser.add_argument("--campus-images-dir", default=None,
                        help="Path to campus plate crop images (e.g., output/uploads)")
    parser.add_argument("--skip-ocr", action="store_true",
                        help="Skip OCR pseudo-labeling (only process campus data)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)

    # ── Phase 1: Crop plates from Kaggle images using YOLO labels ──
    print("=" * 60)
    print("Phase 1: Cropping plates from Kaggle dataset")
    print("=" * 60)

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    crop_paths = []

    if os.path.isdir(args.images_dir):
        image_files = sorted([
            f for f in os.listdir(args.images_dir)
            if os.path.splitext(f)[1].lower() in image_extensions
        ])
        print(f"Found {len(image_files)} images in {args.images_dir}")

        for img_file in image_files:
            img_path = os.path.join(args.images_dir, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            base_name = os.path.splitext(img_file)[0]
            label_path = os.path.join(args.labels_dir, base_name + '.txt')

            bboxes = parse_yolo_label(label_path, w, h)

            for idx, (x1, y1, x2, y2) in enumerate(bboxes):
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crop_name = f"kaggle_{base_name}_{idx}.jpg"
                crop_path = os.path.join(args.output_dir, crop_name)
                cv2.imwrite(crop_path, crop)
                crop_paths.append(crop_path)

        print(f"Cropped {len(crop_paths)} plate regions")
    else:
        print(f"WARNING: Images directory not found: {args.images_dir}")

    # ── Phase 2: Run OCR + IndianPlateFormatter to get pseudo-labels ──
    if not args.skip_ocr and crop_paths:
        print("\n" + "=" * 60)
        print("Phase 2: Generating pseudo-labels via PaddleOCR + Formatter")
        print("=" * 60)

        from ocr_reader import PaddleOCRReader
        reader = PaddleOCRReader(format_indian=True)
        reader.load_model()

        labeled_pairs = []  # (crop_path, text)
        valid_count = 0
        total_count = 0

        for i, crop_path in enumerate(crop_paths):
            if i % 100 == 0:
                print(f"  Processing {i}/{len(crop_paths)}...")

            try:
                result = reader.read_plate_with_validation(crop_path)
                total_count += 1

                if result.get('is_valid') and result.get('formatted'):
                    formatted = result['formatted'].replace(' ', '')
                    # Additional quality filter: must be 8-12 chars (typical Indian plate)
                    if 8 <= len(formatted) <= 12:
                        labeled_pairs.append((crop_path, formatted))
                        valid_count += 1
            except Exception as e:
                continue

        print(f"\nPseudo-labeling complete:")
        print(f"  Total crops processed: {total_count}")
        print(f"  Valid Indian plates found: {valid_count}")
        print(f"  Yield rate: {valid_count/max(total_count,1)*100:.1f}%")
    else:
        labeled_pairs = []

    # ── Phase 3: Include campus dataset (verified ground truth) ──
    if args.also_use_campus and args.campus_images_dir:
        print("\n" + "=" * 60)
        print("Phase 3: Adding verified campus dataset labels")
        print("=" * 60)

        campus_count = 0
        if os.path.exists(args.also_use_campus):
            with open(args.also_use_campus, 'r') as f:
                csv_reader = csv.DictReader(f)
                for row in csv_reader:
                    # Try different column name patterns
                    img_id = (row.get('Image ID') or row.get('image_id') or
                              row.get('ID') or row.get('id', '')).strip()
                    gt_text = (row.get('Ground Truth') or row.get('ground_truth') or
                               row.get('GT') or row.get('Actual Plate Number') or
                               row.get('Number Plate', '')).strip()

                    if not img_id or not gt_text:
                        continue

                    # Clean up the ground truth
                    gt_clean = gt_text.replace(' ', '').upper()
                    if len(gt_clean) < 6:
                        continue

                    # Find the corresponding image
                    for ext in ['.jpg', '.jpeg', '.png']:
                        candidate = os.path.join(args.campus_images_dir, f"{img_id}{ext}")
                        if os.path.exists(candidate):
                            # Copy to training dir for consistency
                            dst_name = f"campus_{img_id}{ext}"
                            dst_path = os.path.join(args.output_dir, dst_name)
                            if not os.path.exists(dst_path):
                                img = cv2.imread(candidate)
                                if img is not None:
                                    cv2.imwrite(dst_path, img)
                            labeled_pairs.append((dst_path, gt_clean))
                            campus_count += 1
                            break

            print(f"  Added {campus_count} verified campus plate labels")

    # ── Phase 4: Write final CSV ──
    print("\n" + "=" * 60)
    print("Phase 4: Writing training labels CSV")
    print("=" * 60)

    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'text'])
        for crop_path, text in labeled_pairs:
            writer.writerow([crop_path, text])

    print(f"  Total training pairs: {len(labeled_pairs)}")
    print(f"  Saved to: {args.output_csv}")

    # ── Summary stats ──
    if labeled_pairs:
        lengths = [len(t) for _, t in labeled_pairs]
        print(f"\n  Plate length stats:")
        print(f"    Min: {min(lengths)}, Max: {max(lengths)}, "
              f"Mean: {sum(lengths)/len(lengths):.1f}")

        # Count unique state codes
        state_codes = set()
        for _, text in labeled_pairs:
            if len(text) >= 2 and text[:2].isalpha():
                state_codes.add(text[:2])
        print(f"    Unique state codes: {len(state_codes)} — {sorted(state_codes)}")

    print("\nDone! Next step: python trocr_finetune.py --csv", args.output_csv)


if __name__ == "__main__":
    main()
