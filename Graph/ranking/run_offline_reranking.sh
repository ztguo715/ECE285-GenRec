#!/bin/bash

# Offline Logits Reranking (方案A) - Fast Production Version
# This uses precomputed logits for instant reranking (100x faster than online method)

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
SCORES="${PROJECT_ROOT}/Graph/logits/item_scores.pt"
PYTHON="python3"

echo "========================================="
echo "Offline Logits Reranking (方案A)"
echo "========================================="
echo ""
echo "Stage 1: Hybrid scoring → Top-50 candidates"
echo "Stage 2: Precomputed logits → Top-10 reranked"
echo ""
echo "Advantages:"
echo "  - 100x faster than online teacher-forcing"
echo "  - O(1) score lookup (288KB vs 5.3GB)"
echo "  - Production-ready speed"
echo ""

CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_offline.py \
  --checkpoint "$CHECKPOINT" \
  --category "$CATEGORY" \
  --projector_path "$PROJECTOR" \
  --scores_path "$SCORES" \
  --alpha 0.3 \
  --top_k 50 \
  --top_n 50 \
  --rerank_top_n 10 \
  --batch_size 256

echo ""
echo "Done!"
