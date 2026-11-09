#!/bin/bash
# Multi-alpha evaluation script for ConditionalProjector
# Tests different alpha values to find optimal T5 vs Projector weight

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

CUDA_DEVICE=3
CHECKPOINT="downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth"
CATEGORY="Musical_Instruments"
PROJECTOR_PATH="Graph/projector/conditional_projector_cosine_best.pth"
BATCH_SIZE=128

# Alpha values to test
ALPHAS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

echo "======================================"
echo "Multi-Alpha Evaluation for ConditionalProjector"
echo "======================================"
echo "Alpha values to test: ${ALPHAS[@]}"
echo "GPU: $CUDA_DEVICE"
echo "Batch size: $BATCH_SIZE"
echo ""

for alpha in "${ALPHAS[@]}"
do
    echo "--------------------------------------"
    echo "Running evaluation with alpha=$alpha"
    echo "--------------------------------------"
    
    LOG_FILE="eval_alpha${alpha//.}.log"
    
    CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python Graph/ranking/hybrid_ranking.py \
        --checkpoint $CHECKPOINT \
        --category $CATEGORY \
        --projector_path $PROJECTOR_PATH \
        --alpha $alpha \
        --batch_size $BATCH_SIZE \
        2>&1 | tee "Graph/ranking/$LOG_FILE"
    
    # Extract Recall@10 from log
    RECALL10=$(grep "Recall@10:" "Graph/ranking/$LOG_FILE" | tail -1 | awk '{print $NF}')
    echo "Alpha=$alpha → Recall@10=$RECALL10"
    echo ""
done

echo "======================================"
echo "Multi-Alpha Evaluation Complete!"
echo "======================================"
echo ""
echo "Summary of Recall@10 for all alpha values:"
echo "Alpha  Recall@10"
echo "-----  ---------"

for alpha in "${ALPHAS[@]}"
do
    LOG_FILE="eval_alpha${alpha//.}.log"
    RECALL10=$(grep -E "^\s+10\s+" "Graph/ranking/$LOG_FILE" | tail -1 | awk '{print $2}')
    printf "%5s  %9s\n" "$alpha" "$RECALL10"
done
