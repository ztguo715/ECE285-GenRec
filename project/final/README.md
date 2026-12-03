# ECE 285 final report and experiment guide

**[Final report adopted by the team](report/Generative_Latent_Projection.pdf)** · Zitian Guo, Yixian Wang and Minghong Sun, UC San Diego. Section 5.1 uses synthetic retrieval. Sections 5.2–5.6 evaluate a locally trained 48-dimensional teacher on the LC-Rec Instruments data and semantic IDs. The recommendation panel has 4,096 returning users and three projector seeds share one frozen teacher.

## Trace a result from the paper

| Paper location | Saved results | Implementation |
| --- | --- | --- |
| Table 1 · synthetic Recall@4 and paired intervals over ten seeds | [Single and orthogonal modes](diagnostics/results/synthetic_10seeds.json), [overlap and distractor spread](diagnostics/results/synthetic_10seeds_overlap.json) | [Synthetic generator, training and exact search](diagnostics/synth.py) |
| Table 2 · recommendation quality | [Beam and original retrieval methods](results/summary.json), [second-token enumeration](diagnostics/results/d2_final.json), [exhaustive regression](diagnostics/results/mdn.json), [vMF mixture](diagnostics/results/mdn_k64.json) | [Primary evaluation](evaluate.py), [enumeration](diagnostics/d2_final.py), [mixture model and exhaustive scoring](diagnostics/mdn.py) |
| Table 2 · batch latency and ratios to beam | [Three same-machine interleaved runs](diagnostics/results/timing_all_3runs.json) | [All-method timing](diagnostics/timing_all.py). The relative latency is the median of the three per-run ratios. |
| Table 3 · paired differences | [Paired user-bootstrap intervals](results/summary.json), [per-user primary predictions](results/predictions.npz) | [Aggregation and bootstrap](summarize.py) |
| Figure 1 · shortlist coverage, KL weight and prior samples | [Vector figure](diagnostics/results/fig_analysis.pdf), [latent diagnostics](diagnostics/results/latent_diag_test.json), [grid and ablation JSONs](diagnostics/results/) | [Plot from saved results](diagnostics/make_figs.py) |
| Table 4 · KL-weight and prior ablations | [Per-configuration result files](diagnostics/results/) named by beta and prior, e.g. [learned prior at beta 1](diagnostics/results/beta1.0_learned.json) and [standard normal at beta 1](diagnostics/results/beta1.0_std.json) | [Ablation training and evaluation](diagnostics/ablate.py) |
| Table 5 · candidate recall at six gate/shortlist budgets | [Gate, controls and target-informed oracle](diagnostics/results/diag_test_8-32_50-100-300.json) | [Grid evaluation](diagnostics/diag.py) |
| Table 6 · wide-gate recall and beam agreement | [Regression, CVAE and enumeration](diagnostics/results/optional_agreement.json), [mixture by seed](diagnostics/results/mdn_k64.json) | [Verifier agreement](diagnostics/optional.py), [mixture evaluation](diagnostics/mdn_k64.py) |
| Single-component mixture control and latent interpretation | [K=1 control](diagnostics/results/capacity_k1.json), [K=64 assignments and permutation control](diagnostics/results/mdn_k64.json), [second-token oracle](diagnostics/results/d2_diag.json) | [Single-component training](diagnostics/capacity.py), [second-token diagnostic](diagnostics/d2_diag.py) |

The default gate admits eight first-token groups and the shortlist budget is 300. Table 2 compares the mixture with regression under exhaustive scoring (23.01% versus 20.55% candidate recall). The original top-64-per-direction regression baseline reaches 21.04%. Use the primary run for Table 2 and the separately sampled grid run for Table 5. The earlier [Mac timing](results/timing.json) and [Linux timing without the mixture](diagnostics/results/timing_with_d2.json) document earlier measurements.

**Table 6 precision note.** Averaging the three saved K=64 seed values before rounding gives 8.15% for final Recall@10 at M=100 and 25.50% for Stage-1 recall at M=300. The adopted PDF prints 8.14% and 25.51%, respectively.

## Inspect or reproduce

The linked JSONs can be inspected on GitHub without downloading the dataset, checkpoints or a Python environment. To regenerate Figure 1 from the recorded JSONs, run from the repository root with NumPy and Matplotlib installed:

```sh
cd project/final
python diagnostics/make_figs.py
```

The plotter writes fresh PDF and PNG copies in `diagnostics/`; the published figure is in `diagnostics/results/`.

For the recommendation experiments, obtain the original Instruments.zip from the [LC-Rec authors' dataset link](https://github.com/RUCAIBox/LC-Rec#dataset) and place it at `project/final/data/Instruments.zip`. Its SHA-256 is `96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453`. The [protocol](protocol.md) specifies splits, model selection and valid targets. The [primary experiment notes](RESULTS.md) give environment details and commands for teacher training, projector training, evaluation and timing. Use a separate checkout for reruns that write checkpoints or replace results.

The [follow-up experiment notes](diagnostics/README.md) give commands for the synthetic study, grid, ablations, second-token and vMF models. Model-dependent diagnostics use the data archive plus the saved teacher and bank under [results](results/). Train the second-token and mixture models before running their downstream diagnostics. The [verification record](verification.json) applies to the original primary run.

## Materials from earlier stages

The [presentation](ECE285_Talk_Ready.pptx), [speaker notes](ECE285_3min_Speaker_Script.docx) and [earlier report with its compilable LaTeX bundle](archive/earlier-report/) reflect earlier stages. The adopted final edition is distributed here as the team-supplied PDF.
