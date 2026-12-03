# Generative Latent Projection for Retrieve-then-Verify Recommendation

UC San Diego · ECE 285 Deep Generative Models

Zitian Guo · Yixian Wang · Minghong Sun

**[Read the team's final report (PDF)](project/final/report/Generative_Latent_Projection.pdf)** · **[Find the code and data behind each table and figure](project/final/README.md)**

We compare a conditional VAE and a discrete von Mises–Fisher mixture as candidate generators for a frozen recommender. The report studies a controlled synthetic catalog separately from next-item recommendation on Amazon Instruments.

| To inspect | Start here |
| --- | --- |
| Synthetic results and uncertainty | [Table 1 results](project/final/diagnostics/results/synthetic_10seeds.json) · [distractor-spread sweep](project/final/diagnostics/results/synthetic_10seeds_overlap.json) |
| Recommendation accuracy | [Primary evaluation](project/final/results/summary.json) · [matched deterministic control](project/final/diagnostics/results/mdn.json) · [64-component mixture](project/final/diagnostics/results/mdn_k64.json) |
| Runtime comparison, including the mixture | [Three interleaved Linux runs used in Table 2](project/final/diagnostics/results/timing_all_3runs.json) |
| Data, models and reproduction | [Experiment guide](project/final/README.md) · [data split and training protocol](project/final/protocol.md) |

## Project history

The [earlier ECE 285 report and its LaTeX sources](project/final/archive/earlier-report/) are archived for version history. The [CSE 240B project guide](README-CSE240B.md) documents the earlier TIGER code under the repository root and its separate experiments. All ECE 285 final-report experiments are under [project/final](project/final/).
