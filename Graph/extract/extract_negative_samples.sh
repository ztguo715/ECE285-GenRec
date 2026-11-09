#!/bin/bash

# Extract negative samples (wrong d1 candidates) from TIGER teacher
# For prefix-contrastive training

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

export CUDA_VISIBLE_DEVICES=2

CKPT="${PROJECT_ROOT}/downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth"
CATEGORY="Musical_Instruments"
TOP_K=10  # Extract top-10 wrong d1 per sample (excluding GT)
BATCH_SIZE=512
OUTPUT_DIR="Graph/negative_samples"

echo "=========================================="
echo "Extracting Negative Samples"
echo "=========================================="
echo "Checkpoint: $CKPT"
echo "Category: $CATEGORY"
echo "Top-K wrong d1: $TOP_K"
echo "Batch size: $BATCH_SIZE"
echo "Output dir: $OUTPUT_DIR"
echo "=========================================="

conda run -n TIGER_env python3 Graph/extract/extract_negative_samples.py \
    --checkpoint "$CKPT" \
    --category "$CATEGORY" \
    --batch_size "$BATCH_SIZE" \
    --top_k "$TOP_K" \
    --output_dir "$OUTPUT_DIR"

echo ""
echo "Done! Output saved to: $OUTPUT_DIR"
echo "Files:"
echo "  - sample_data.pt: negative samples data"
echo "  - metadata.json: extraction metadata"
