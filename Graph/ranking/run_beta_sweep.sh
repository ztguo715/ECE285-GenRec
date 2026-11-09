#!/bin/bash
# Score Fusion Beta Sweep + Top-N Expansion
# GPU3: 4 jobs, GPU5: 3 jobs — ALL parallel

# ======================================================
# Project root — auto-detected from script location.
# Only change this line when moving to a new machine
# if auto-detection fails for some reason.
# ======================================================
PROJECT_ROOT="$(cd "$(dirname "$0")/../.."; pwd)"
cd "$PROJECT_ROOT"

CHECKPOINT="downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth"
PROJECTOR="Graph/attention_projector/attention_projector_h8_f1024_best.pth"
PYTHON="python3"
LOGDIR="Graph/ranking/logs_beta"
rm -rf $LOGDIR
mkdir -p $LOGDIR

echo "=========================================="
echo "Score Fusion Beta Sweep (GPU3 x4 + GPU5 x3)"
echo "=========================================="

# --- GPU 3: 4 jobs ---
CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.0 --top_n 200 --batch_size 32 \
  > "$LOGDIR/beta0.0_n200.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.2 --top_n 200 --batch_size 32 \
  > "$LOGDIR/beta0.2_n200.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.3 --top_n 200 --batch_size 32 \
  > "$LOGDIR/beta0.3_n200.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.5 --top_n 200 --batch_size 32 \
  > "$LOGDIR/beta0.5_n200.log" 2>&1 &

# --- GPU 5: 3 jobs ---
CUDA_VISIBLE_DEVICES=5 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.7 --top_n 200 --batch_size 32 \
  > "$LOGDIR/beta0.7_n200.log" 2>&1 &

CUDA_VISIBLE_DEVICES=5 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.0 --top_n 300 --batch_size 32 \
  > "$LOGDIR/beta0.0_n300.log" 2>&1 &

CUDA_VISIBLE_DEVICES=5 $PYTHON Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint "$CHECKPOINT" --projector_path "$PROJECTOR" \
  --alpha 0.1 --beta 0.3 --top_n 300 --batch_size 32 \
  > "$LOGDIR/beta0.3_n300.log" 2>&1 &

echo "Launched 7 parallel jobs:"
echo "  GPU3: beta=0.0/n200, beta=0.2/n200, beta=0.3/n200, beta=0.5/n200"
echo "  GPU5: beta=0.7/n200, beta=0.0/n300, beta=0.3/n300"
echo ""
echo "Waiting for all jobs to finish..."
wait

echo ""
echo "=========================================="
echo "Results Summary:"
echo "=========================================="

for LOG in "$LOGDIR"/*.log; do
  NAME=$(basename "$LOG" .log)
  echo ""
  echo "--- $NAME ---"
  grep -E "(Wall-clock|Digit1|Recall@|Stage)" "$LOG" | head -15
done
