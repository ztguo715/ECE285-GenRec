# Frozen experiment protocol

This protocol records decisions made before projector training and held-out evaluation. The final report is the canonical specification.

## Data and splits

- Use the LC-Rec `Instruments.zip` archive with SHA-256 `96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453`.
- Preserve the supplied per-user sequence order.
- Hold out the final event for test and the penultimate event for validation; use earlier events for training.
- Uniformly sample fixed panels of 2,048 validation users and 4,096 test users without replacement.
- Keep missing prototypes and first-token gate misses in the denominator.
- Retain distinct item IDs when semantic IDs collide and break final score ties by ascending item ID.
- Do not filter previously seen items.

## Teacher

- History window: 16.
- Hidden dimension: 48.
- Recency decay: 0.88, combined with the last-item embedding.
- Four autoregressive semantic-ID positions, 256 tokens per position.
- Three GRUCell prefix updates and position-specific output heads.
- Add `log(count + 0.2)` prefix priors computed from training targets only.
- Train with AdamW, learning rate `3e-3`, batch size 512, gradient clipping at 5, for at most eight epochs.
- Select by validation NDCG@10 using beam width 20, then freeze the teacher.

## Item prototypes and projectors

- Average the third-position teacher-forced state for each training-supported target item after consuming its first two semantic-ID tokens.
- Center item means within the first-token group and L2-normalize them.
- Condition projectors on the history state and a hypothesized first-token embedding.
- Deterministic projector: `96 → 128 → 48`, cosine regression.
- CVAE: learned context-only diagonal-Gaussian prior, target-conditioned posterior, eight-dimensional latent, `104 → 128 → 48` decoder.
- CVAE objective: concentration 20 cosine reconstruction plus KL, with beta ramped to 1 over four epochs.
- vMF mixture: two 192-unit hidden layers, 64 validation-selected components, concentration 20, exact negative log-likelihood.
- Projector optimizer: AdamW, learning rate `1.5e-3`, batch size 768, 12 epochs.
- Seeds: 11, 22, and 33.
- Select among epochs 4, 8, and 12 using validation Recall@300; break ties in favor of the earlier epoch.
- Select Gaussian noise independently for each sample count from `{0, 0.02, 0.06, 0.15}` on validation data.

## Retrieval and verification

- Default first-token gate width: `k=8`.
- Default shortlist budget: `M=300`.
- For directional methods, retrieve up to `R=64` prototypes per direction and admitted group by exact inner product.
- Rank the union by the first-token log probability plus four times the best cosine.
- Score the vMF mixture by its exact log density over every indexed item in each admitted group.
- Verify candidates with the frozen four-token teacher path score and return the top ten.
- Report Stage-1 Recall@M over all test users, plus final Recall@10 and NDCG@10.

## Uncertainty and timing

- Report projector-seed variation separately from paired user uncertainty.
- Use 3,000 paired user bootstrap resamples for the prespecified comparisons.
- Time all Table 2 methods in the same interleaved protocol: 192 fixed users, batches of eight, two warm-up batches per method, two measured rounds, randomized method order.
- Include history encoding, candidate generation, deduplication, verification, and top-ten selection.
- Exclude data loading, training, and network overhead.
- Use the median of per-run latency ratios over three runs on the same 2-core Linux machine.
