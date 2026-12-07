#!/usr/bin/env bash
set -euo pipefail

FINAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$FINAL_DIR"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export PYTHONPATH="$FINAL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export GLP_OUTPUT_DIR="${GLP_OUTPUT_DIR:-$FINAL_DIR/results}"
export GLP_ABLATION_DIR="${GLP_ABLATION_DIR:-$FINAL_DIR/outputs/diagnostics}"
PYTHON="${PYTHON:-python}"
mkdir -p "$GLP_ABLATION_DIR"

"$PYTHON" diagnostics/synth.py
"$PYTHON" diagnostics/synth.py overlap
"$PYTHON" diagnostics/diag.py test 8,32 50,100,300
"$PYTHON" diagnostics/latent_diag.py
"$PYTHON" diagnostics/lme_probe.py valid

for beta in 0.1 0.3 1.0 3.0 10.0; do
  "$PYTHON" diagnostics/ablate.py "$beta" learned
done
for beta in 0.3 1.0; do
  "$PYTHON" diagnostics/ablate.py "$beta" std
done

"$PYTHON" diagnostics/d2_diag.py
"$PYTHON" diagnostics/d2_final.py
"$PYTHON" diagnostics/mdn.py
"$PYTHON" diagnostics/mdn_extra.py
"$PYTHON" diagnostics/mdn_k64.py
"$PYTHON" diagnostics/capacity.py
"$PYTHON" diagnostics/optional.py

timing_inputs=()
for run in 1 2 3; do
  "$PYTHON" diagnostics/timing_all.py
  target="$GLP_ABLATION_DIR/timing_run_${run}.json"
  cp "$GLP_ABLATION_DIR/timing_all.json" "$target"
  timing_inputs+=("$target")
done

"$PYTHON" scripts/aggregate_timings.py "${timing_inputs[@]}" \
  --output "$GLP_ABLATION_DIR/timing_all_3runs.json"

GLP_DIAGNOSTIC_RESULTS="$GLP_ABLATION_DIR" \
GLP_FIGURE_DIR="$GLP_ABLATION_DIR" \
  "$PYTHON" diagnostics/make_figs.py

