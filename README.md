# Generative Latent Projection for Retrieve-then-Verify Recommendation

Official implementation and result artifacts for the UC San Diego ECE 285 final project by Zitian Guo, Yixian Wang, and Minghong Sun.

**[Final report](project/final/report/Generative_Latent_Projection.pdf)** · **[Experiment guide](project/final/README.md)** · **[Results and provenance](project/final/RESULTS.md)**

## Overview

Autoregressive recommenders generate an item's semantic ID one token at a time. This project studies a retrieve-then-verify alternative: predict one or more directions in a frozen decoder's hidden-state space, retrieve nearby item prototypes, and let the frozen teacher rerank the shortlist.

The central question is whether a generative projector builds a better shortlist than deterministic cosine regression. The answer depends on the target uncertainty:

- A continuous CVAE helps in a synthetic catalog when distractors cluster around the conditional mean, improving Recall@4 by up to 18.13 percentage points.
- On Amazon Instruments, the CVAE does not improve candidate retrieval: Recall@300 is 20.04%, compared with 21.04% for deterministic regression.
- A 64-component von Mises-Fisher mixture matches the categorical structure better and raises candidate Recall@300 from 20.55% to 23.01% under matched exhaustive scoring.
- The shortlist gain does not improve the final top ten. Beam search remains both more accurate and faster for the small 48-dimensional teacher used in this study.

## Main Instruments results

Results use 4,096 fixed test users, projector seeds 11/22/33, first-token gate width `k=8`, and shortlist budget `M=300`. Latency is the median over three interleaved runs on one 2-core Linux CPU, in milliseconds per batch of eight users.

| Method | Stage-1 Recall@300 | Final Recall@10 | Final NDCG@10 | Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Beam search, width 20 | — | 8.72 | 6.41 | 6.08 |
| Deterministic, `R=64` | 21.04 | 8.14 | 6.18 | 17.37 |
| Gaussian, `S=4` | 21.01 | 8.16 | 6.18 | 21.18 |
| CVAE, `S=4` | 20.04 | 8.08 | 6.15 | 22.77 |
| Second-token enumeration | 22.95 | 8.13 | 6.17 | 26.91 |
| Deterministic, exhaustive | 20.55 | 8.19 | 6.19 | 31.79 |
| vMF mixture, `K=64` | **23.01** | 8.10 | 6.17 | 49.05 |

These values reproduce Table 2 of the report. See [RESULTS.md](project/final/RESULTS.md) for the source file behind every table and figure.

## Repository layout

```text
.
├── README.md
├── CITATION.cff
├── environment.yml
├── requirements.txt
└── project/final/
    ├── common.py                 # Data split, teacher, metrics, shared constants
    ├── retrieval.py              # Prototype bank, deterministic and CVAE retrieval
    ├── train_teacher.py          # Frozen four-token teacher training
    ├── train_projection.py       # Deterministic and CVAE projectors
    ├── evaluate.py               # Candidate retrieval, verification, and timing
    ├── summarize.py              # Metrics, paired bootstrap, and primary plot
    ├── diagnostics/              # Synthetic, ablation, d2, vMF, and timing studies
    ├── results/                  # Fixed panels, checkpoints, predictions, and metrics
    ├── report/                   # Team-adopted final report
    └── scripts/                  # Reproduction and consistency checks
```

The repository intentionally excludes unrelated TIGER/CSE 240B experiments, presentation files, intermediate logs, and superseded timing runs.

## Installation

The primary run used PyTorch 2.6.0, NumPy 1.26.4, and Matplotlib 3.9.2.

```bash
conda env create -f environment.yml
conda activate ece285-genrec
```

or:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download `Instruments.zip` from the [LC-Rec dataset release](https://github.com/RUCAIBox/LC-Rec#dataset). The expected archive is 13,612,638 bytes with SHA-256:

```text
96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453
```

By default, place it at:

```text
project/final/data/Instruments.zip
```

You can keep data and generated outputs outside the repository:

```bash
export GLP_DATA_ARCHIVE=/path/to/Instruments.zip
export GLP_OUTPUT_DIR=/path/to/primary-results
export GLP_ABLATION_DIR=/path/to/diagnostic-results
```

## Verify the published artifacts

The alignment check requires only the committed JSON/CSV/PDF artifacts, not the dataset:

```bash
python project/final/scripts/check_report_alignment.py
```

To regenerate Figure 1 from committed results:

```bash
cd project/final
python diagnostics/make_figs.py
```

## Reproduce the experiments

Run the primary teacher, deterministic projector, CVAE, evaluation, and summary:

```bash
bash project/final/scripts/reproduce_primary.sh
```

Run the synthetic experiment and all report diagnostics:

```bash
bash project/final/scripts/reproduce_diagnostics.sh
```

Full diagnostics are CPU-only but retrain several models. Commands and dependencies between steps are documented in [project/final/diagnostics/README.md](project/final/diagnostics/README.md).

## Scope and limitations

This repository reports one product category, one small frozen teacher, and exact search within first-token groups. It does not claim an inference speedup: for this teacher, beam search is the fastest measured method. The report identifies testing on a large backbone such as TIGER as future work.

## License

Released under the [MIT License](LICENSE).
