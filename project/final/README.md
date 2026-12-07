# ECE 285 final experiment guide

This directory contains the implementation, fixed evaluation panels, saved model states, per-seed predictions, and diagnostics used in the [final report](report/Generative_Latent_Projection.pdf).

## Report-to-code index

| Report section | Implementation | Published artifacts |
| --- | --- | --- |
| Section 3, teacher and prototypes | [`common.py`](common.py), [`retrieval.py`](retrieval.py), [`train_teacher.py`](train_teacher.py) | [`results/teacher.pt`](results/teacher.pt), [`results/bank.pt`](results/bank.pt) |
| Section 3, deterministic/CVAE projectors | [`train_projection.py`](train_projection.py), [`retrieval.py`](retrieval.py) | `results/det_*.pt`, `results/cvae_*.pt`, [`results/projection_history.json`](results/projection_history.json) |
| Algorithm 1, retrieve then verify | [`evaluate.py`](evaluate.py), [`retrieval.py`](retrieval.py) | [`results/predictions.npz`](results/predictions.npz), [`results/summary.json`](results/summary.json) |
| Table 1, synthetic catalog | [`diagnostics/synth.py`](diagnostics/synth.py) | [`synthetic_10seeds.json`](diagnostics/results/synthetic_10seeds.json), [`synthetic_10seeds_overlap.json`](diagnostics/results/synthetic_10seeds_overlap.json) |
| Tables 2–3, main comparison | [`evaluate.py`](evaluate.py), [`summarize.py`](summarize.py) | [`summary.json`](results/summary.json), [`metrics_by_seed.csv`](results/metrics_by_seed.csv), [`timing_all_3runs.json`](diagnostics/results/timing_all_3runs.json) |
| Figure 1 and Table 4 | `diagnostics/latent_diag.py`, `ablate.py`, `make_figs.py` | [`diagnostics/results/`](diagnostics/results/) |
| Table 5, gate/budget grid | [`diagnostics/diag.py`](diagnostics/diag.py) | [`diag_test_8-32_50-100-300.json`](diagnostics/results/diag_test_8-32_50-100-300.json) |
| Table 6, wide gate | [`diagnostics/optional.py`](diagnostics/optional.py) | [`optional_agreement.json`](diagnostics/results/optional_agreement.json), [`mdn_k64.json`](diagnostics/results/mdn_k64.json) |
| Section 5.5, second-token controls | `diagnostics/d2_diag.py`, `d2_final.py` | `diagnostics/results/d2_*.json` |
| Section 5.5, vMF mixture | `diagnostics/mdn.py`, `mdn_extra.py`, `mdn_k64.py`, `capacity.py` | `diagnostics/results/mdn*.json`, [`capacity_k1.json`](diagnostics/results/capacity_k1.json) |
| Table 2 latency | [`diagnostics/timing_all.py`](diagnostics/timing_all.py) | [`timing_all_3runs.json`](diagnostics/results/timing_all_3runs.json) |

## Reproduction order

Commands assume the repository root is the current checkout and the archive path is configured as described in the root README.

### Primary experiment

```bash
cd project/final
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export GLP_OUTPUT_DIR="${GLP_OUTPUT_DIR:-$PWD/outputs/primary}"
python train_teacher.py
python train_projection.py
python evaluate.py
python summarize.py
```

The final Table 2 latency comes from the all-method diagnostic, not the earlier platform-specific primary timing code.

### Diagnostics and ablations

See [`diagnostics/README.md`](diagnostics/README.md) for the ordered commands. The vMF and second-token timing step depends on their trained diagnostic checkpoints.

### Non-destructive reruns

The committed `results/` directory is the frozen evidence used by the report. Point reruns elsewhere:

```bash
export GLP_OUTPUT_DIR=/tmp/glp-primary
export GLP_ABLATION_DIR=/tmp/glp-ablation
```

The Python entry points retain the original `results/` and `ablation/` defaults for backward compatibility. The documented commands and launcher scripts redirect fresh runs to `outputs/` so that the published evidence is not overwritten.

## Fixed protocol

- 24,772 users, 9,922 items, 206,153 interactions.
- Last interaction for test; penultimate interaction for validation.
- Fixed panels: 2,048 validation users and 4,096 test users.
- Teacher dimension 48, history window 16, four semantic-ID tokens.
- Projector seeds 11, 22, and 33; 12 epochs; checkpoints selected at epochs 4, 8, or 12 by validation Recall@300.
- Default gate `k=8`, per-direction return depth `R=64`, shortlist `M=300`.
- Frozen-teacher path score for final verification.

The complete precommitted design is recorded in [`protocol.md`](protocol.md).
