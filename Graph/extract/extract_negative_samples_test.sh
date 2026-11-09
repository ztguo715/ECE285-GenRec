#!/bin/bash

# Test extraction with small batch for verification
# Only processes 5 batches (~2560 samples)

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
TOP_K=10
BATCH_SIZE=512
OUTPUT_DIR="Graph/negative_samples_test"

echo "=========================================="
echo "TEST MODE - Extracting Negative Samples"
echo "=========================================="
echo "Checkpoint: $CKPT"
echo "Category: $CATEGORY"
echo "Top-K wrong d1: $TOP_K"
echo "Batch size: $BATCH_SIZE"
echo "Output dir: $OUTPUT_DIR"
echo "Mode: TEST (5 batches only)"
echo "=========================================="

conda run -n TIGER_env python3 Graph/extract/extract_negative_samples.py \
    --checkpoint "$CKPT" \
    --category "$CATEGORY" \
    --batch_size "$BATCH_SIZE" \
    --top_k "$TOP_K" \
    --output_dir "$OUTPUT_DIR" \
    --test

echo ""
echo "=========================================="
echo "Verifying extracted data..."
echo "=========================================="

conda run -n TIGER_env python3 Graph/extract/verify_negative_samples.py \
    --data_dir "$OUTPUT_DIR"

echo ""
echo "Test complete!"
