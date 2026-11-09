#!/bin/bash

# Extract logits from TIGER model for offline reranking (方案A)
# This runs in parallel with online reranking validation

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

CATEGORY="Musical_Instruments"
CHECKPOINT="${PROJECT_ROOT}/downloaded_models/TIGER-AmazonReviews2023-category_${CATEGORY}.pth"
PYTHON="python3"
OUTPUT_DIR="Graph/logits"

echo "========================================="
echo "Extracting TIGER Logits for Offline Reranking"
echo "========================================="
echo ""
echo "Output: ${OUTPUT_DIR}/logits.pt"
echo "Expected size: ~5.6GB (24,524 items × 14 contexts × 4 positions × 1027 vocab)"
echo ""

# Use GPU 5 to avoid conflict with GPU 3 running reranking
CUDA_VISIBLE_DEVICES=5 $PYTHON Graph/extract/extract_logits.py \
  --checkpoint "$CHECKPOINT" \
  --category "$CATEGORY" \
  --batch_size 256 \
  --output_dir "$OUTPUT_DIR"

echo ""
echo "Done! Logits saved to ${OUTPUT_DIR}/logits.pt"
