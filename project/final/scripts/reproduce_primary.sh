#!/usr/bin/env bash
set -euo pipefail

FINAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$FINAL_DIR"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export GLP_OUTPUT_DIR="${GLP_OUTPUT_DIR:-$FINAL_DIR/outputs/primary}"
PYTHON="${PYTHON:-python}"

echo "data:    ${GLP_DATA_ARCHIVE:-$FINAL_DIR/data/Instruments.zip}"
echo "outputs: $GLP_OUTPUT_DIR"

"$PYTHON" train_teacher.py
"$PYTHON" train_projection.py
"$PYTHON" evaluate.py
"$PYTHON" evaluate.py --timing
"$PYTHON" summarize.py

