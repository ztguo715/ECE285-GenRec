#!/bin/bash

# online Vectorized Reranking Script
# Uses GPU tensor lookup instead of Python dict for maximum speed

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

CATEGORY="Musical_Instruments"
CHECKPOINT="${PROJECT_ROOT}/downloaded_models/TIGER-AmazonReviews2023-category_${CATEGORY}.pth"
# PROJECTOR="${PROJECT_ROOT}/Graph/projector/conditional_projector_cosine_h512_l2_best.pth"
# PROJECTOR="${PROJECT_ROOT}/Graph/attention_projector/attention_projector_h4_f512_best.pth"
PROJECTOR="${PROJECT_ROOT}/Graph/attention_projector/attention_projector_h8_f1024_best.pth"
SCORES="${PROJECT_ROOT}/Graph/logits/item_scores.pt"
PYTHON="python3"

echo "=========================================="
echo "online Vectorized Offline Reranking"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT"
echo "Projector: $PROJECTOR"
echo "Scores: $SCORES"
echo "Alpha: 0.3"
echo "Stage 1: Top-50 (Hybrid Scoring)"
echo "Stage 2: Top-10 (TIGER Reranking via GPU Lookup)"
echo "=========================================="

CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_online.py \
  --checkpoint "$CHECKPOINT" \
  --category "$CATEGORY" \
  --projector_path "$PROJECTOR" \
  --scores_path "$SCORES" \
  --alpha 0.3 \
  --top_k 50 \
  --top_n 50 \
  --rerank_top_n 10 \
  --batch_size 256 \
  2>&1
