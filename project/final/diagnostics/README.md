# Diagnostics and ablations

These scripts implement the synthetic study and the analyses in Sections 5.4–5.6 of the final report. They reuse the frozen primary teacher, prototype bank, projector checkpoints, and fixed panels from `../results/`.

Run commands from `project/final`:

```bash
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=.
mkdir -p "${GLP_ABLATION_DIR:-ablation}"
```

## Table 1: synthetic catalog

```bash
python diagnostics/synth.py
python diagnostics/synth.py overlap
```

Each command runs ten seeds with 4,096 training, 1,024 validation, and 2,048 test contexts for 40 epochs.

## Figure 1, Table 4, and Table 5

```bash
python diagnostics/diag.py test 8,32 50,100,300
python diagnostics/latent_diag.py
python diagnostics/lme_probe.py valid

for beta in 0.1 0.3 1.0 3.0 10.0; do
  python diagnostics/ablate.py "$beta" learned
done
for beta in 0.3 1.0; do
  python diagnostics/ablate.py "$beta" std
done

python diagnostics/make_figs.py
```

## Second-token controls

```bash
python diagnostics/d2_diag.py
python diagnostics/d2_final.py
```

`d2_diag.py` trains the second-token-conditioned projector before `d2_final.py` loads it.

## vMF mixture and capacity control

```bash
python diagnostics/mdn.py
python diagnostics/mdn_extra.py
python diagnostics/mdn_k64.py
python diagnostics/capacity.py
```

The validation sweep selects `K=64`. `capacity.py` trains the matched `K=1` regression control with the same two-layer 192-unit trunk.

## Table 6 and Table 2 timing

```bash
python diagnostics/optional.py

for run in 1 2 3; do
  python diagnostics/timing_all.py
  cp "${GLP_ABLATION_DIR:-ablation}/timing_all.json" \
     "${GLP_ABLATION_DIR:-ablation}/timing_run_${run}.json"
done
```

`optional.py` requires the trained second-token checkpoints. `timing_all.py` additionally requires the trained `K=64` vMF checkpoint. The published latency file retains all three same-machine runs and reports the median of the per-run ratios to beam.

## Published outputs

The committed files in [`results/`](results/) are the frozen outputs used by the final report. Fresh reruns should use `GLP_ABLATION_DIR` to avoid overwriting them.
