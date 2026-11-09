# CSE 240B Project Submission

**Project:** Breaking the Sequential Bottleneck in Autoregressive Inference via Compute-to-Memory Trading  
**Authors:** Zitian Guo (A69044402), Yixian Wang (A69044452)

This folder is the code-and-report submission package for the CSE 240B project. It contains the source code referenced by `report.md` while intentionally excluding datasets, model checkpoints, generated tensors, caches, and logs.

## Main result

The final two-stage method reaches Recall@10 = 0.0600 (99.0% of TIGER's 0.0606) in 194.4 seconds, a 1.84x speedup over TIGER beam search.

## Where to start

1. Read `report.md` for the method, experiments, results, and complete code index.
2. Read `Graph/ranking/hybrid_reranking_online_fast.py` for the final end-to-end implementation.
3. Read `Graph/attention_projector/train_attention_projector.py` for the best cosine-loss projector.
4. Read `Graph/extract/extract_hidden_states.py` and `Graph/extract/extract_encoder_sequence.py` for preprocessing.

## Directory layout

```text
.
├── report.md                         # Final report and complete code index
├── main.py                           # Original GenRec training entry point
├── requirements.txt                  # Python dependencies used by the repository
├── Graph/
│   ├── extract/                      # Hidden-state/logit/encoder extraction
│   ├── analysis/                     # Hidden-state analyses and ablations
│   ├── projector/                    # MLP projector experiments A-E
│   ├── attention_projector/          # Cross-attention projector and InfoNCE
│   ├── recall/                       # Coarse digit-1 recall
│   └── ranking/                      # Stage-1 ranking and Stage-2 reranking
└── genrec/                           # TIGER model and supporting framework
```

## Final pipeline

The final entry point is:

```bash
python Graph/ranking/hybrid_reranking_online_fast.py \
  --checkpoint /path/to/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
  --projector_path /path/to/attention_projector_h8_f1024_best.pth \
  --category Musical_Instruments \
  --alpha 0.3 \
  --top_k 40 \
  --top_n 300 \
  --rerank_top_n 10 \
  --batch_size 32 \
  --split test
```

The script performs:

1. One cached TIGER encoder pass and one decoder step.
2. Cross-attention projector retrieval over the top digit-1 groups.
3. Hybrid scoring to select 300 candidates.
4. Teacher-forced generative reranking with the cached encoder output.

## Reproduction order

Run commands from this folder so that relative paths resolve correctly.

### 1. Install dependencies

Python 3.9 and CUDA 11.8 were used in the original environment.

```bash
pip install -r requirements.txt
```

The auxiliary proposal-PDF generator in `Graph/analysis/generate_proposal_pdf.py` additionally requires `fpdf2`; it is not needed for the experiments or final pipeline.

### 2. Provide external artifacts

Large artifacts are not included in the submission package. The scripts expect:

```text
downloaded_models/
├── TIGER-AmazonReviews2023-category_Musical_Instruments.pth
└── semantic_ids/
    └── AmazonReviews2023-Musical_Instruments_sentence-t5-base_256,256,256,256.sem_ids
```

The AmazonReviews2023 Musical Instruments dataset is loaded by `genrec/datasets/AmazonReviews2023/dataset.py` and cached according to `genrec/default.yaml` and the dataset config.

### 3. Extract training representations

```bash
python Graph/extract/extract_hidden_states.py \
  --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
  --category Musical_Instruments

python Graph/extract/extract_encoder_sequence.py \
  --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
  --category Musical_Instruments
```

These generate the large files under `Graph/hidden_states/` that are required for projector training and offline analyses.

### 4. Train the best projector

```bash
python Graph/attention_projector/train_attention_projector.py \
  --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
  --num_heads 8 \
  --ffn_dim 1024
```

See each script's `--help` output and module docstring for additional arguments. The report records the exact experimental settings and results.

## Included versus excluded

Included:

- All Python source files explicitly indexed in the report.
- Helper shell scripts for the extraction/ranking experiments.
- The GenRec/TIGER framework source and YAML configs needed by those scripts.
- Experiment notes used to derive the final report.

Excluded:

- Amazon review data and downloaded model files.
- `.pth`, `.pt`, `.npy`, and other generated tensors/checkpoints.
- `Graph/hidden_states/` (about 942 GB in the working repository).
- `Graph/logits/` (about 184 GB in the working repository).
- Logs, caches, unrelated later experiments, and `__pycache__` directories.

The exclusion of large generated artifacts does not remove implementation code; their expected formats and generation scripts are documented in `report.md` and `Graph/extract/`.

## Packaging notes

The experiment and model implementation files are copied from the working repository. For a small standalone submission, the `genrec.models` and `genrec.datasets` registries expose only TIGER and AmazonReviews2023, and three extraction helper scripts use their corrected `Graph/extract/...` paths. These packaging-only adjustments do not change the reported algorithms or results.
