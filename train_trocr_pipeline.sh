#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# train_trocr_pipeline.sh — Complete TrOCR Training Pipeline
# ═══════════════════════════════════════════════════════════════
#
# This script automates the full workflow:
#   1. Download Kaggle dataset
#   2. Crop plates and generate pseudo-labels
#   3. Fine-tune TrOCR
#   4. Evaluate on campus dataset
#
# Prerequisites:
#   pip install transformers datasets torch pillow kaggle
#   export KAGGLE_USERNAME=your_username
#   export KAGGLE_KEY=your_api_key
#
# Usage:
#   chmod +x train_trocr_pipeline.sh
#   ./train_trocr_pipeline.sh
# ═══════════════════════════════════════════════════════════════

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "═══════════════════════════════════════════════════════════"
echo "Step 0: Install dependencies"
echo "═══════════════════════════════════════════════════════════"
pip install transformers datasets torch pillow kaggle 2>/dev/null || true

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Step 1: Download Kaggle dataset"
echo "═══════════════════════════════════════════════════════════"

KAGGLE_DIR="$PROJECT_DIR/kaggle_data"
if [ ! -d "$KAGGLE_DIR/images" ]; then
    mkdir -p "$KAGGLE_DIR"
    echo "Downloading from Kaggle..."
    kaggle datasets download -d kedarsai/indian-license-plates-with-labels -p "$KAGGLE_DIR" --unzip
    echo "Downloaded to $KAGGLE_DIR"
else
    echo "Kaggle data already exists at $KAGGLE_DIR, skipping download"
fi

# List what we got
echo "Contents:"
ls -la "$KAGGLE_DIR/"
echo "Images count: $(ls "$KAGGLE_DIR/images/" 2>/dev/null | wc -l)"
echo "Labels count: $(ls "$KAGGLE_DIR/labels/" 2>/dev/null | wc -l)"

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Step 2: Crop plates + generate pseudo-labels"
echo "═══════════════════════════════════════════════════════════"

python prepare_kaggle_data.py \
    --images-dir "$KAGGLE_DIR/images" \
    --labels-dir "$KAGGLE_DIR/labels" \
    --output-dir trocr_training_data/crops \
    --output-csv trocr_training_data/labels.csv \
    --also-use-campus "ANPR DATASET - Sheet1 (1).csv" \
    --campus-images-dir output/uploads

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Step 3: Fine-tune TrOCR"
echo "═══════════════════════════════════════════════════════════"

python trocr_finetune.py \
    --csv trocr_training_data/labels.csv \
    --output-dir trocr_indian_model \
    --epochs 15 \
    --batch-size 8 \
    --lr 4e-5

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Step 4: Quick evaluation on campus dataset"
echo "═══════════════════════════════════════════════════════════"

python trocr_reader.py \
    --input output/uploads \
    --model-path trocr_indian_model/final \
    --engine trocr

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Pipeline complete!"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "Next steps:"
echo "  1. Run full ablation: python netra_ablation_runner.py --config trocr"
echo "  2. Run triple ensemble: python trocr_reader.py --engine triple --input output/uploads"
echo "  3. Update paper with new results"
