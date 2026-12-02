# Conditional latent retrieval on Amazon Instruments

A four-direction conditional variational autoencoder (CVAE) retrieved the next item for 20.04% of held-out users, compared with 21.04% for deterministic projection at the same 300-item shortlist size. Direct beam search from the small frozen teacher achieved the highest measured final Recall@10 and the lowest measured batch latency. These results test the midterm hypothesis on real interactions with a locally trained backbone.

## 1. Dataset and recommendation baseline

We used the Instruments archive linked by the LC-Rec authors. The files contain 24,772 user sequences, 9,922 mapped items and 206,153 events. We count the file contents directly. The four-token catalog mapping has 9,897 distinct codes. Forty-eight items participate in collisions. Evaluation compares exact item IDs, retaining colliding items and giving tied verifier scores a deterministic ID ordering. [Official implementation and data link](https://github.com/RUCAIBox/LC-Rec#dataset)

Following the released sequential recommendation loader, each user's final event is held out for test and the penultimate event for validation. The earlier events give 131,837 training examples with nonempty history. We use the latest 16 history items at most. We sample 2,048 validation users and 4,096 test users with separately fixed seeds. Test histories can include the penultimate interaction, which is observable by the next prediction. Users can occur in both panels at distinct prediction times. The resulting metrics concern returning users. We rely on the supplied sequence order. No global calendar cutoff was applied. [Upstream split implementation](https://github.com/RUCAIBox/LC-Rec/blob/main/data.py)

Our 48-dimensional encoder combines a recency-weighted history embedding and the last observed item. Its four-step autoregressive SID decoder uses a position-specific output head, a GRU update after each of the first three positions, catalog-valid continuation masks, and a smoothed training-frequency prior at each prefix. We trained from scratch and selected epoch 6 of 8 by validation beam-20 NDCG@10. On the test panel, the popular-item ranking yielded 4.52% Recall@10 and 2.07% NDCG@10. The teacher's direct beam search reached 8.72% and 6.41%, respectively.

## 2. Stage-1 candidate retrieval

We froze the teacher and averaged its third-position decoder state, after consuming the first two ground-truth SID tokens, over training occurrences of each target item. We centered item means within the first-token group and normalized them. Of 9,922 catalog items, 9,892 had training target occurrences and 9,891 had a usable centered prototype. During inference the teacher uses only the supplied history to select its eight most probable first-token groups. The projector conditions on the history state and each proposed first-token embedding. No target prefix is supplied at inference.

The deterministic projector learns a cosine objective. The CVAE learns a diagonal-Gaussian posterior conditioned on the target prototype and context, a context-only Gaussian prior, and a unit-direction decoder. It optimizes a cosine reconstruction term scaled by 20 and an analytic KL penalty with a four-epoch warm-up. All reported validation and test retrieval uses prior draws. The Gaussian control perturbs the normalized deterministic direction and renormalizes. Its scale is selected on validation separately for each training seed and hypothesis count; zero is permitted. Both projectors use 12 training epochs and the best of three validation checkpoints.

For each hypothesis we search all prototypes in its group by exact inner product and retain up to 64 neighbors. We take the union and rank by the group's log probability plus four times the best cosine across that group's hypotheses. We keep the top 300 unique item IDs. The wider deterministic control returns up to 256 neighbors from each group. This changes return depth. Exact similarity computation scans each admitted group at either depth. All runs produced 300 final candidates per query. More hypotheses require more similarity evaluations even at equal shortlist size.

## 3. Recommendation quality and measured serving cost

Accuracy entries are percentages on the same 4,096 users, averaged over three independently initialized projectors with one shared frozen teacher. P50 and p95 are milliseconds per batch of **eight** queries on the M5 Pro CPU. Timing uses the seed-11 models. The wider deterministic setting is a measured cost comparison with a different return depth.

| Method | S | Recall@300 | Final Recall@10 | Final NDCG@10 | Batch p50 ms | Batch p95 ms | Queries/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training popularity | – | – | 4.52 | 2.07 | – | – | – |
| Direct beam, width 20 | – | – | 8.72 | 6.41 | 0.627 | 0.762 | 12,303 |
| Deterministic | 1 | 21.04 | 8.14 | 6.18 | 2.588 | 2.947 | 3,038 |
| Wider deterministic | 1 | 20.55 | 8.19 | 6.19 | 2.823 | 3.178 | 2,788 |
| Gaussian | 1 | 21.00 | 8.15 | 6.18 | 2.685 | 3.125 | 2,931 |
| Gaussian | 4 | 21.01 | 8.16 | 6.18 | 3.496 | 3.916 | 2,259 |
| Gaussian | 8 | 21.11 | 8.19 | 6.19 | 4.546 | 4.897 | 1,752 |
| CVAE | 1 | 18.37 | 7.84 | 6.04 | 2.647 | 3.001 | 2,972 |
| CVAE | 4 | 20.04 | 8.08 | 6.15 | 3.577 | 3.980 | 2,214 |
| CVAE | 8 | 19.93 | 8.11 | 6.17 | 4.661 | 5.116 | 1,717 |

![Stage-1 seed variation and final quality versus measured latency](results/instruments_results.png)

Left bars give sample standard deviation over three projector seeds. Points within each family on the right connect S=1,4,8 in order of increasing measured latency. Quality uses all three seeds. Timing measures the full in-memory pipeline for one seed, including history encoding, group gating, direction generation, exact search, union, sorting, and teacher-forced scoring for that method's shortlist. Direct beam includes history encoding and constrained decoding. A fixed panel of 192 queries is evaluated twice after two warm-up batches per method. Method order is randomized within each eight-query batch. There are 48 timed batches per method. Throughput divides all timed queries by total time. Measurements exclude loading, training, network overhead and concurrent serving. Accuracy evaluation reuses identical teacher scores across methods for efficiency. Timing invokes each complete pipeline separately.

### What changed when we sampled more directions?

* **Sampling helped the CVAE recover from a weak single direction.** CVAE Recall@300 rose from 18.37% at S=1 to 20.04% at S=4 and reached 19.93% at S=8. Among the three tested counts, S=4 gave the highest mean Stage-1 coverage for CVAE.
* **Additional diversity did not translate into a stronger shortlist.** At S=4 the CVAE proposed an average of 771 distinct candidates before truncation. Gaussian perturbation proposed 524. Their final Recall@300 was 20.04% and 21.01%. Relative to deterministic projection, CVAE S=4 rescued 113/102/119 users and lost 150/158/149 across seeds 11/22/33. It changed which users were served successfully while reducing average coverage.
* **The first-token gate accounts for many misses.** A usable prototype existed for 4,084 of 4,096 targets. The true first-token group was admitted for 1,393 targets. Only 1,389 (33.91%) passed both checks, an empirical upper bound on Stage-1 recall for this teacher, test panel, bank and gate width. This bound does not explain the relative differences between the projectors, which shared the same gate.
* **Final ranking differences were smaller.** The four-direction CVAE's Stage-1 difference from deterministic was −1.00 percentage points (paired 95% bootstrap interval −1.60 to −0.41). Its final Recall@10 difference was −0.057 points (−0.220 to +0.106). CVAE minus Gaussian S=4 gave −0.97 points (−1.52 to −0.43) at Stage 1. Bootstrap intervals resample users 3,000 times after averaging the three paired seed outcomes per user. They condition on the teacher, trained projectors and test draws. They do not quantify variation from retraining a different backbone.
* **Direct generation was competitive on both axes.** Beam search had higher observed final ranking metrics than every tested retrieve-then-verify configuration and used 0.63 ms per batch at the median. Verifying 300 candidates and searching a 9,922-item catalog with this implementation offers no measured acceleration over this small decoder.

### Interpretation and limits

The midterm synthetic stress case showed that conditional sampling can help for a deliberately favorable arrangement of targets and distractors. On this real category, the same qualitative gain over deterministic projection did not carry over. This is evidence about the chosen model, objective, group gate, score aggregation and budget. The experiment does not identify a universal advantage or disadvantage of CVAEs. The catalog SID mapping was supplied upstream, and its construction was not independently verified as training-only. Prefix probabilities and prototype means used here were fitted from training targets. Cold items and gate failures remain in test denominators.

This is an independent small-backbone experiment. The teammate manuscript's LC-Rec 7B, SID-MLP, NEZHA and AtSpeed figures belong to that manuscript. We did not execute those models, use their prediction caches, or measure their runtime. The earlier synthetic data, original TIGER artifacts and midterm microbenchmark are separate. Our exact search over small groups, CPU batching, one category, and warm in-memory measurements limit transfer to ANN indexes, larger models or production latency. Cross-course reuse approval for any separate legacy material remains unverified.

### Reproduction and evidence

Run the commands below from this directory using an environment with PyTorch 2.6.0, NumPy 1.26.4 and matplotlib 3.9.2. They write to the results directory; use a copy to preserve the delivered checkpoints and timing observations.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python train_teacher.py
python train_projection.py
python evaluate.py
python evaluate.py --timing
python summarize.py
```

The original 13,612,638-byte archive is at `data/Instruments.zip`. Its SHA-256 is `96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453`. The run protocol, validation histories, selected weights, pre-test frozen input hashes, evaluation panels, per-user outputs, raw timings and machine-readable results are retained locally. A separate read-only reviewer checked all test targets against the source sequences and recomputed 14 users' deterministic shortlists and full teacher-forced top-ten rankings, matching all 140 ordered IDs. Recomputing the primary metrics from saved predictions recovered the reported values. [Run protocol](protocol.md) · [Metrics and intervals](results/summary.json) · [Per-seed metrics](results/metrics_by_seed.csv) · [Raw batch timings](results/timing.json) · [Frozen inputs](results/frozen_inputs.json)
