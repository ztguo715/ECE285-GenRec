# Follow-up diagnostics and ablations

[Adopted final report](../report/Generative_Latent_Projection.pdf) · [Paper-to-results index](../README.md)

These experiments reuse the frozen teacher, prototype bank, projector checkpoints and fixed panels in `../results/`.
New models (β/prior ablations, d2 projector) are trained exactly like `train_projection.py` (12 epochs, AdamW 1.5e-3,
batch 768, 3 seeds 11/22/33) and selected on **validation** Stage-1 Recall@300; the test panel is evaluated only after selection.
All runs are CPU-only and take seconds to a few minutes.

Run from `project/final` with the archive at `data/Instruments.zip`:

```sh
mkdir -p ablation
PYTHONPATH=. python diagnostics/diag.py test 8,32 50,100,300   # baselines + (k, M) grid
PYTHONPATH=. python diagnostics/latent_diag.py                  # KL, active units, posterior vs prior, best-of-S
PYTHONPATH=. python diagnostics/lme_probe.py valid              # max vs log-mean-exp aggregation (validation)
for b in 0.1 0.3 1.0 3.0 10.0; do PYTHONPATH=. python diagnostics/ablate.py $b learned; done
for b in 0.3 1.0; do PYTHONPATH=. python diagnostics/ablate.py $b std; done
PYTHONPATH=. python diagnostics/d2_diag.py && PYTHONPATH=. python diagnostics/d2_final.py
PYTHONPATH=. python diagnostics/optional.py          # verifier agreement + final metrics at k=8/32
PYTHONPATH=. python diagnostics/mdn.py && PYTHONPATH=. python diagnostics/mdn_extra.py && PYTHONPATH=. python diagnostics/mdn_k64.py
PYTHONPATH=. python diagnostics/capacity.py  # K=1 control
# After training the d2 and K=64 projectors, retain each timing run separately:
for run in 1 2 3; do
  PYTHONPATH=. python diagnostics/timing_all.py || exit 1
  cp ablation/timing_all.json "ablation/timing_run_${run}.json"
done
python diagnostics/make_figs.py   # redraw Figure 1 from the committed JSONs
```

Numbers are test-panel means over three projector seeds (4,096 users). Original setting: gate k=8, R=64, M=300.

## 1. The original setting barely exercises the projector

After taking up to 64 neighbors per group, deterministic retrieval pools about 484 items per user across the eight admitted groups and keeps 300. The 484 count is measured after per-group pruning.

| Stage-1 Recall@M (%) | k=8, M=50 | k=8, M=100 | k=8, M=300 | k=32, M=50 | k=32, M=100 | k=32, M=300 |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic pool after per-group pruning | 484 | 484 | 484 | 1,817 | 1,817 | 1,817 |
| Gate only (no projector, rank by log p(d1)) | 7.89 | 11.06 | 19.19 | 7.89 | 11.06 | 19.19 |
| Random directions | 2.76 | 5.05 | 11.18 | 3.17 | 5.00 | 10.94 |
| Deterministic | 10.10 | 13.20 | 21.04 | 10.81 | 14.75 | 24.80 |
| Gaussian S=4 | 10.08 | 13.12 | 21.05 | 10.73 | 14.51 | 24.48 |
| CVAE S=1 | 8.54 | 11.39 | 18.60 | 9.00 | 12.08 | 21.00 |
| CVAE S=4 | 9.73 | 12.24 | 20.04 | 9.85 | 13.15 | 22.49 |
| CVAE S=8 | 9.68 | 12.50 | 20.13 | 9.94 | 13.30 | 22.48 |
| Oracle direction (true target prototype) | 33.72 | 33.89 | 33.91 | 62.92 | 64.33 | 64.67 |

* At the original setting the deterministic projector adds only +1.85 points over using no projector at all.
* The oracle shows large headroom (33.9% at k=8, 64.7% at k=32): projection quality, not the search, limits coverage once the gate is widened.
* CVAE is below deterministic in **every** (k, M) cell, so the negative result is not an artefact of the shortlist regime.

## 2. Why the CVAE loses: not collapse, but a prior–posterior gap

Ranking of the target inside its own first-token group (no gate), β=1 checkpoints:

| Direction(s) | Target cosine | In-group MRR | In-group top-10 |
|---|---:|---:|---:|
| Random | 0.00 | 0.070 | 0.156 |
| Deterministic | 0.234 | 0.226 | 0.391 |
| CVAE prior mean | 0.236 | 0.225 | 0.389 |
| CVAE prior, S=1 | 0.167 | 0.182 | 0.328 |
| CVAE prior, best of S=8 | 0.401 | 0.219 | 0.382 |
| CVAE prior, best of S=32 | 0.480 | 0.228 | 0.401 |
| Gaussian, best of S=8 | 0.288 | 0.225 | 0.390 |
| CVAE **posterior** mean (oracle, sees target) | 0.539 | 0.565 | 0.827 |

* No posterior collapse at β=1: KL ≈ 2.1 nats, 8/8 active units.
* The latent is informative (posterior MRR 0.565 vs 0.226), but the context-only prior cannot select the right region.
* More samples raise the best cosine to the target (0.17 → 0.48) but raise competitors equally under max aggregation, so rank barely moves. This is the shortlist-competition term t_j(S) in the midterm's Eq. (10).
* Log-mean-exp aggregation with the training concentration (a Monte-Carlo estimate of the model's own density) helps only slightly (validation MRR +0.002 to +0.010; see `lme_probe.py`).

## 3. KL weight and prior type (proposal ablations)

| Config | KL (nats) | Active units | Posterior MRR | Prior S=8 MRR | Stage-1 k8/M300, S=4 | Stage-1 k32/M100, S=4 |
|---|---:|---:|---:|---:|---:|---:|
| β=0.1, learned prior | 10.72 | 8.0 | 0.813 | 0.205 | 19.08 ± 0.43 | 12.74 |
| β=0.3, learned prior | 6.07 | 8.0 | 0.761 | 0.207 | 19.21 ± 0.18 | 12.77 |
| β=1, learned prior | 2.12 | 8.0 | 0.565 | 0.218 | 20.12 ± 0.11 | 13.33 |
| β=3, learned prior | 0.22 | 2.3 | 0.270 | 0.228 | 20.48 ± 0.13 | 13.81 |
| β=10, learned prior | 0.00 | 0.0 | 0.226 | 0.226 | 21.21 ± 0.12 | 14.71 |
| β=0.3, N(0, I) prior | 6.14 | 8.0 | 0.756 | 0.191 | 18.63 ± 0.24 | 11.87 |
| β=1, N(0, I) prior | 2.00 | 8.0 | 0.537 | 0.216 | 19.48 ± 0.30 | 13.02 |
| Deterministic (reference) | – | – | – | 0.226 | 21.04 | 14.75 |

Monotone trade-off: the more information the latent carries, the worse prior-sampled retrieval gets. When the CVAE collapses (β=10) it becomes the deterministic projector. The learned conditional prior beats N(0, I) at matched β.

## 4. The multimodality is real and lives in d2

**Interpretation caveat.** In this catalog the SID tree is wide right after d1: a first-token group holds a median of 49
indexed items but ~43 distinct d2 values (median 40), so (d1, d2) nearly identifies the item. "Knowing d2" is therefore close
to knowing the item, and d2 enumeration is close to scoring each admitted item with the teacher's two-step probability. The
correct reading is that the target uncertainty given (history, d1) is item-level (~40-way) and categorical, which an 8-d
Gaussian latent sampled S ≤ 32 times cannot cover; it does not show that d2 is special beyond that.

A deterministic projector given the true second token d2 (teacher forcing, in-group oracle):
target cosine 0.234 → **0.637**, MRR 0.224 → **0.763**, top-10 0.391 → **0.930**.

Enumerating d2 with one extra teacher step (score = log p(d1|U) + log p(d2|U,d1) + 4·cos(f(U,d1,d2), v)) gives a discrete latent whose components and weights come from the teacher:

| Stage-1 Recall (%) | k=8, M=300 | k=32, M=100 |
|---|---:|---:|
| Deterministic | 21.04 | 14.75 |
| Two-step teacher prior only (no projector) | 21.46 | 15.41 |
| Old deterministic projector + two-step prior | 22.05 | – |
| **d2 enumeration + d2-conditioned projector** | **22.95 ± 0.13** | **19.25 ± 0.16** |

Final Recall@10 / NDCG@10 after frozen-teacher reranking is 8.13% / 6.17% for both d2 variants (deterministic 8.14 / 6.18, beam 8.72 / 6.41). The extra Stage-1 hits are targets the verifier ranks below its top 10, so final quality is capped by the verifier and the 8-group gate rather than by coverage.

![analysis](results/fig_analysis.png)

## 5. Latency including d2 enumeration (re-measured, one machine)

Same protocol as `evaluate.timing()` (192 fixed test users, batch 8, two warm-up batches, two rounds, randomized
interleaving, preparation excluded, candidate generation + frozen-teacher verification + top-10). Measured here on a
2-core Linux CPU (PyTorch 2.15) for **all** methods, so only ratios should be compared with the Mac numbers in `../results/timing.json`.
`d2_timing.py --check` confirms the batched d2 implementation reproduces the Stage-1 numbers above exactly.

| ms / batch of 8 | median | p95 | ratio to beam |
|---|---:|---:|---:|
| Beam search (width 20) | 3.12 | 4.70 | 1.0× |
| Two-step teacher prior (no projector) | 7.39 | 10.12 | 2.4× |
| Deterministic | 9.18 | 12.26 | 2.9× |
| Gaussian S=4 | 11.19 | 14.24 | 3.6× |
| CVAE S=4 | 11.47 | 14.51 | 3.7× |
| CVAE S=8 | 13.91 | 17.55 | 4.5× |
| d2 enumeration | 15.76 | 19.76 | 5.0× |

d2 enumeration costs ~1.7× deterministic. With a 48-dim GRU teacher, beam search stays fastest; speed claims need a large backbone.

## 6. Synthetic coverage study, 10 seeds (re-implementation of midterm Sec. 5)

The midterm's synthetic script is not in this repository, so `synth.py` re-implements the protocol from the midterm text
(10-d context, 8 groups × 4 modes, 32-d bank, exact retrieval R=M=4, Det 10-160-160-32 MLP, CVAE latent 8, κ=20,
Adam 2e-3, batch 256, 40 epochs, validation-selected checkpoints and Gaussian σ). Two deliberate changes:
CVAE checkpoints are only eligible **after** KL warm-up (the midterm's orthogonal CVAEs were selected at epoch 5 mid-warm-up),
and the overlap geometry is swept by distractor spread. With spread 0.15, distractors are *not* closer to the mode mean than the
modes are (cos 0.72 vs 0.86); at 0.05 they are (0.90 vs 0.86), which is the intended stress case.
Absolute numbers therefore differ from the midterm table. Recall@4 (%), mean ± SD over 10 seeds; last column is the paired
CVAE S=4 − Det difference with a 95% t-interval.

| Scenario | Det S=1 | Gaussian S=4 | CVAE S=4 | CVAE S=8 | True conditional mean | CVAE4 − Det |
|---|---:|---:|---:|---:|---:|---:|
| Single mode | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | +0.00 [+0.00, +0.00] |
| Orthogonal modes | 99.82 ± 0.18 | 99.80 ± 0.21 | 96.69 ± 0.42 | 99.05 ± 0.23 | 100.00 ± 0.00 | -3.13 [-3.44, -2.83] |
| Overlap, distractor spread 0.15 | 86.77 ± 1.51 | 86.77 ± 1.51 | 92.23 ± 0.83 | 95.32 ± 0.72 | 86.71 ± 0.72 | +5.46 [+4.71, +6.20] |
| Overlap, spread 0.10 | 69.23 ± 1.25 | 69.14 ± 1.28 | 85.36 ± 1.56 | 90.51 ± 1.61 | 68.38 ± 1.06 | +16.13 [+14.99, +17.26] |
| Overlap, spread 0.05 (stress) | 58.09 ± 1.27 | 58.06 ± 1.36 | 76.22 ± 3.49 | 82.41 ± 3.84 | 55.95 ± 1.28 | +18.13 [+15.57, +20.69] |

The deterministic projector matches the *true* conditional mean in every case, so its failure in the overlap cases is a property
of the mean direction (it lands among center-adjacent hubs), not an estimation error. Learned samples help exactly there, and the
gain grows as the hubs move toward the mean; isotropic noise never helps. On the real data the mean is not hub-dominated
(Section 1: gate-only already gets most of det's coverage), and the multimodality is discrete and token-aligned (Section 4),
which is why the continuous CVAE does not transfer.

Run: `python diagnostics/synth.py` (single/orthogonal/overlap-0.15) and `python diagnostics/synth.py overlap` (spread sweep); ~1.5 min each on 2 CPU cores.

## 7. Optional experiments

### 7a. Why Stage-1 gains do not reach Recall@10: the first-token gate

Final top-10 = the 10 shortlist items with the highest teacher path score, i.e. beam's ranking restricted to the shortlist.
"Agree@10" = share of beam's top-10 inside the shortlist; "Contain" = share of users whose whole beam top-10 is inside.
Mean over projector seeds; beam: Recall@10 8.72%, NDCG@10 6.41%.

| Setting | Method | Stage-1 | Agree@10 | Contain | Recall@10 | NDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| k=8, M=300 | Gate only | 19.19 | 61.1 | 4.4 | 7.91 | 6.07 |
| | Deterministic | 21.04 | 71.0 | 7.0 | 8.14 | 6.18 |
| | Gaussian S=4 | 21.04 | 71.1 | 7.3 | 8.15 | 6.18 |
| | CVAE S=4 | 20.25 | 66.9 | 6.6 | 8.19 | 6.20 |
| | Two-step prior | 21.46 | 75.9 | 13.8 | 8.13 | 6.17 |
| | d2 enumeration | 22.95 | 75.9 | 13.8 | 8.13 | 6.17 |
| | vMF mixture K=64 | 23.01 | 74.5 | – | 8.10 | 6.17 |
| k=32, M=100 | Deterministic | 14.75 | 68.1 | 7.9 | 8.53 | 6.36 |
| | CVAE S=4 | 13.18 | 54.6 | 2.1 | 8.06 | 6.11 |
| | Two-step prior | 15.41 | 98.5 | 91.8 | 8.94 | 6.53 |
| | d2 enumeration | 19.25 | 99.3 | 94.2 | 8.89 | 6.51 |
| | vMF mixture K=64 | 15.35 | 68.5 | – | 8.14 | 6.18 |
| k=32, M=300 | Deterministic | 24.80 | 90.1 | 41.6 | 8.98 | 6.54 |
| | Gaussian S=4 | 24.53 | 89.9 | 41.2 | 9.00 | 6.55 |
| | CVAE S=4 | 22.40 | 81.2 | 22.3 | 8.71 | 6.43 |
| | Two-step prior | 25.51 | 100.0 | 100.0 | 8.91 | 6.52 |
| | d2 enumeration | 29.91 | 100.0 | 99.7 | 8.91 | 6.52 |
| | vMF mixture K=64 | 25.51 | 93.0 | – | 8.69 | 6.43 |

* At k=8, d2 enumeration misses about 24% of beam's top ten. Deterministic retrieval misses about 29%, and CVAE misses about 33%. Gate exclusions and selection within admitted groups both matter.
* Widening the gate fixes this: at k=32 the two-step prior and d2 enumeration contain beam's top-10 for 92–100% of users, and
  final Recall@10 reaches 8.9–9.0%, slightly **above** width-20 beam (8.72%), because exact reranking of the shortlist is a
  better search than an approximate beam.
* Stage-1 gains beyond the verifier's top-10 do not move Recall@10 (d2 enumeration: Stage-1 29.9% vs 25.5%, same Recall@10).
* The marginal standard error of Recall@10 on 4,096 users is about 0.44 points. Use paired user-level differences to assess comparisons on the same panel.

### 7b. Discrete-latent generative projector: vMF mixture density network

`mdn.py`: p(v | c) = Σ_k π_k(c) vMF(v; μ_k(c), κ=20), trained by exact marginal likelihood (a categorical latent; no
sampling, no posterior collapse). Items in admitted groups are scored by the model's own log-density,
(1/κ) log Σ_k π_k exp(κ cos(μ_k, v_i)), plus log p(d1). K chosen on validation Stage-1 from {8, 16, 32, 64}
(seed 11: 24.6 / 25.5 / 26.2 / 26.6%) → K=64. The matched reference is the deterministic projector scored the same
exhaustive way (it gets 20.55% at k=8/M=300, slightly below its R=64 search value of 21.04%).

| Test, mean of 3 seeds | Deterministic (matched) | vMF mixture K=64 | d2 enumeration |
|---|---:|---:|---:|
| Stage-1, k=8, M=300 | 20.55 | **23.01** | 22.95 |
| Stage-1, k=32, M=100 | 14.53 | 15.35 | **19.25** |
| Stage-1, k=32, M=300 | 24.80* | 25.51 | **29.91** |
| In-group MRR | 0.226 | **0.247** | – |
| In-group top-10 | 0.391 | **0.453** | – |
| Best-component cosine to target | 0.234 | 0.860 | – |
| Extra teacher decode step | no | no | yes |

\* R=64 search value.

* The discrete-latent model beats the deterministic projector by +2.5 points at k=8 (per-seed +2.7 / +2.5 / +2.2) and matches
  d2 enumeration there **without** an extra teacher step. At wider gates d2 enumeration stays clearly ahead.
* All components are used (usage perplexity 60.4 of 64). Unsupervised, the components align with the second token: in-group
  NMI between the most responsible component and the target's d2 is 0.916, against 0.655 when assignments are permuted within
  groups (the permuted value is high because each group has few test targets). Since d2 is nearly item-level (Section 4),
  this mostly says the components specialise to individual items or small item clusters.
* Together with Sections 2–4: a generative projector helps on this task when its latent matches the categorical, item-level
  structure of the target; a continuous Gaussian latent does not.

## 8. Latency of every method in one interleaved run (supersedes Section 5)

`timing_all.py`: same protocol (192 fixed test users, batch 8, 2 warm-up batches per method, 2 rounds, randomized order),
now with the vMF mixture (K=64, seed 11) and its exhaustive deterministic control in the **same** run. Repeated three
times on the same 2-core Linux CPU; median over runs, [min–max] of the per-run ratio. k=8, M=300.

| Method | median ms / batch of 8 | p95 ms | ratio to beam |
|---|---:|---:|---:|
| Beam search (width 20) | 6.08 | 7.91 | 1.00× |
| Deterministic (R=64) | 17.37 | 22.23 | 2.88× [2.85–3.10] |
| Gaussian S=4 | 21.18 | 25.97 | 3.46× [3.29–3.51] |
| CVAE S=4 | 22.77 | 26.22 | 3.67× [3.54–3.77] |
| d2 enumeration | 26.91 | 33.39 | 4.46× [4.29–4.48] |
| Deterministic, exhaustive (mixture control) | 31.79 | 42.63 | 5.27× [5.09–5.46] |
| vMF mixture K=64 | 49.05 | 61.82 | 8.13× [7.90–8.20] |

The machine was slower in absolute terms than during Section 5, so use these numbers (not Section 5's) for any table, and
compare ratios only. The mixture costs ~1.5× its matched exhaustive control and ~1.8× d2 enumeration. Both exhaustive
scorers (`mdn.Shortlist`) loop over users and groups in Python, while d2 enumeration is batched, so part of their cost is
implementation overhead; the mixture-vs-control ratio is the like-for-like comparison.

## 9. Capacity-matched control for the vMF mixture

`capacity.py` trains the mixture network (two 192-unit hidden layers) with K=1. With one component the loss is
κ(1 − cos) and the item score is the cosine, so this is cosine regression with the mixture's architecture. Same training,
validation selection and exhaustive scoring as `mdn.py`; three seeds.

| k=8, M=300 unless noted | Regression (96–128–48) | Regression (mixture net, K=1) | vMF mixture K=64 |
|---|---:|---:|---:|
| Stage-1 Recall@300 | 20.55 | 20.70 | **23.01** |
| Stage-1, k=32, M=100 | 14.53 | 14.87 | **15.35** |
| In-group MRR | 0.226 | 0.222 | **0.247** |
| In-group top-10 | 0.391 | 0.403 | **0.453** |
| Final Recall@10 | 8.19 | 8.12 | 8.10 |

Changing the regression trunk adds 0.15 points. K=64 exceeds K=1 by 2.31 points at the same trunk width and depth; the output heads differ in size.
