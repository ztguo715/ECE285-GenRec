# ECE 285 final experiments on Amazon Instruments

The [experimental report](RESULTS.md) covers candidate retrieval, frozen-model reranking and CPU latency for our locally trained four-token recommender. The [protocol](protocol.md) records the split and model selection rules. The final test panel contains 4,096 returning users.

| Material | File |
| --- | --- |
| Recommendation quality and paired intervals | [Summary](results/summary.json) and [results by seed](results/metrics_by_seed.csv) |
| Quality and latency figure | [Instruments results](results/instruments_results.png) |
| Per-user predictions and raw batch timings | [Predictions](results/predictions.npz) and [timings](results/timing.json) |
| Presentation and timed speaker notes | [PowerPoint](ECE285_Talk_Ready.pptx) and [script](ECE285_3min_Speaker_Script.docx) |

## Reproducing the experiment

Run the commands in the reproduction section of [RESULTS.md](RESULTS.md) from this directory. The six Python scripts use a separate environment from the historical TIGER code at the repository root. The selected checkpoints, prototype bank, validation histories and fixed user panels are under [results](results/).

Obtain the original 13,612,638-byte Instruments.zip from the [LC-Rec authors’ dataset folder](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6) linked by their [official repository](https://github.com/RUCAIBox/LC-Rec#dataset). Place it at `data/Instruments.zip` inside this directory, keeping the archive compressed. Its SHA-256 is `96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453`.

To regenerate the tables and figure from the saved predictions without training, run `python summarize.py` after placing the archive. Use a separate checkout for reruns that overwrite recorded outputs. The paths and baseline commit in [the verification record](verification.json) describe the original experiment workspace. The machine-local cache location has been omitted from this copy.
