"""
Step 1: Coarse Selection (T5 Decode digit1)

Given a user context, run T5 encoder + decoder layer 1 to get:
  - Top-K digit1 IDs and their log-probabilities
  - The h1 hidden state for the Projector

This is the only Transformer computation in the entire pipeline.
The rest is matrix multiplication and lookup.

Usage:
  # Evaluate recall on validation set
  python Graph/recall/coarse_recall.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --category Musical_Instruments \
    --top_k 50

  # Quick test
  python Graph/recall/coarse_recall.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --category Musical_Instruments \
    --test
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def evaluate_coarse_recall(args):
    """Evaluate digit1 Recall@K on validation set."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load pipeline
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'AmazonReviews2023-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    sem_ids_path = os.path.abspath(sem_ids_path)

    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=os.path.abspath(args.checkpoint),
        config_dict={
            'category': args.category,
            'custom_sem_ids_path': sem_ids_path,
        },
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    model.eval()
    model.to(device)

    # Build token_tuple → item_idx mapping
    dataset = pipeline.raw_dataset
    item2id = dataset.item2id
    tokens_to_item_idx = {}
    item_to_digit1 = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        idx = item2id[item_str] - 1
        tokens_to_item_idx[token_tuple] = idx
        item_to_digit1[idx] = token_tuple[0]

    # Use validation set
    split = 'val' if 'val' in pipeline.tokenized_datasets else 'test'
    eval_dataset = pipeline.tokenized_datasets[split]
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn[split],
    )

    print(f"Evaluating on {split} set: {len(eval_dataset)} samples")
    print(f"Top-K: {args.top_k}")

    n_digit = tokenizer.n_digit
    recall_hits = 0
    total = 0
    recall_at_ks = defaultdict(int)
    test_ks = [10, 20, 50, 100]

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Forward pass with hidden states
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=True,
            )

            # Get logits at position 0 (predicts digit1)
            logits = outputs.logits[:, 0, :]  # [B, vocab_size]

            # Get ground truth digit1 from labels
            labels = batch_on_device['labels'][:, 0]  # [B]

            # Recall@K for various K
            for k in test_ks:
                top_k_ids = torch.topk(logits, k, dim=1).indices  # [B, K]
                hits = (top_k_ids == labels.unsqueeze(1)).any(dim=1)
                recall_at_ks[k] += hits.sum().item()

            total += labels.shape[0]

    print(f"\nResults (on {total} samples):")
    print(f"{'K':>6} {'Recall@K':>10} {'Hits':>8}")
    print(f"{'-'*6} {'-'*10} {'-'*8}")
    for k in test_ks:
        recall = recall_at_ks[k] / total
        print(f"{k:>6} {recall:>10.4f} {recall_at_ks[k]:>8}")


def extract_h1_and_digit1_logits(model, batch, device, top_k=50):
    """
    Core function for inference pipeline:
    Given a batch, return h1 hidden states and top-K digit1 predictions.

    Returns:
        h1: [B, 128] - decoder hidden state at position 0
        top_k_digit1: [B, K] - top-K digit1 token IDs
        top_k_log_probs: [B, K] - log probabilities of top-K digit1s
    """
    batch_on_device = {k: v.to(device) for k, v in batch.items()}

    outputs = model.t5(
        input_ids=batch_on_device['input_ids'],
        attention_mask=batch_on_device['attention_mask'],
        labels=batch_on_device['labels'],
        output_hidden_states=True,
    )

    # h1: last decoder layer, position 0
    h1 = outputs.decoder_hidden_states[-1][:, 0, :]  # [B, 128]

    # Logits at position 0 → digit1 predictions
    logits = outputs.logits[:, 0, :]  # [B, vocab_size]
    log_probs = F.log_softmax(logits, dim=-1)

    top_k_log_probs, top_k_digit1 = torch.topk(log_probs, top_k, dim=1)

    return h1, top_k_digit1, top_k_log_probs


def main():
    parser = argparse.ArgumentParser(description='Coarse Recall: T5 digit1 selection')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    evaluate_coarse_recall(args)


if __name__ == '__main__':
    main()
