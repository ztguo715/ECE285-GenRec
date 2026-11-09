#!/bin/bash

# Test Teacher-Forcing Reranking (方案B) on Musical_Instruments dataset
# This script validates the two-stage approach:
#   Stage 1: Hybrid scoring (alpha=0.3) retrieves Top-50 candidates
#   Stage 2: TIGER teacher-forcing reranks Top-50 → Top-10

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

CATEGORY="Musical_Instruments"
CHECKPOINT="${PROJECT_ROOT}/downloaded_models/TIGER-AmazonReviews2023-category_${CATEGORY}.pth"
PROJECTOR="${PROJECT_ROOT}/Graph/projector/conditional_projector_cosine_h512_l2_best.pth"
PYTHON="python3"

echo "========================================="
echo "Testing Online Teacher-Forcing Reranking"
echo "========================================="
echo ""
echo "Expected behavior:"
echo "  - Baseline (hybrid only): R@10 ≈ 0.0227 (from previous experiments)"
echo "  - With reranking: R@10 should improve toward TIGER baseline (~0.06)"
echo ""

# Quick test on 5 batches (640 samples)
echo "Running quick test (5 batches)..."
CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking.py \
  --checkpoint "$CHECKPOINT" \
  --category "$CATEGORY" \
  --projector_path "$PROJECTOR" \
  --alpha 0.3 \
  --top_k 50 \
  --top_n 50 \
  --rerank_top_n 10 \
  --batch_size 128 \
  --test

echo ""
echo "========================================="
echo "If results look promising, run full validation:"
echo ""
echo "CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking.py \\"
echo "  --checkpoint \"$CHECKPOINT\" \\"
echo "  --category \"$CATEGORY\" \\"
echo "  --projector_path \"$PROJECTOR\" \\"
echo "  --alpha 0.3 \\"
echo "  --top_k 50 \\"
echo "  --top_n 50 \\"
echo "  --rerank_top_n 10 \\"
echo "  --batch_size 128"
echo "========================================="
