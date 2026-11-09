"""
Extract T5 Encoder Output with FULL SEQUENCE (no mean pooling).

Unlike extract_encoder_output.py which mean-pools to [128], this script
preserves the full [seq_len, 128] sequence so that the AttentionAwareProjector
can use Cross-Attention to attend to individual token positions.

Output:
  - Graph/hidden_states/encoder_sequences.pt:
    {item_idx: list of tensors [seq_len_i, 128]}
    (each sample may have different seq_len due to variable-length user history)

Usage:
  python Graph/extract_encoder_sequence.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --category Musical_Instruments
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def extract(args):
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'{args.dataset}-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    sem_ids_path = os.path.abspath(sem_ids_path)
    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Initializing Pipeline...")
    print(f"  Dataset: {args.dataset}")
    print(f"  Category: {args.category}")
    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name=args.dataset,
        checkpoint_path=checkpoint_path,
        config_dict={
            'category': args.category,
            'custom_sem_ids_path': sem_ids_path,
        },
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    device = pipeline.config['device']
    model.eval()
    model.to(device)

    # Build reverse mapping
    item2id = dataset.item2id
    tokens_to_item_idx = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        tokens_to_item_idx[token_tuple] = item2id[item_str] - 1

    # DataLoader for the requested split
    split_name = args.split
    split_dataset = pipeline.tokenized_datasets[split_name]
    split_dataloader = DataLoader(
        split_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn[split_name],
    )

    print(f"Extracting encoder sequences (full, no pooling, split={split_name})...")
    print(f"  Total samples: {len(split_dataset)}")
    print(f"  Batch size: {args.batch_size}")

    n_digit = tokenizer.n_digit
    encoder_seqs_per_item = defaultdict(list)
    total_samples = 0
    seq_len_stats = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(split_dataloader, desc="Extracting")):
            if args.test and batch_idx >= 2:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Run encoder only
            encoder_out = model.t5.get_encoder()(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                return_dict=True,
            )

            # encoder_out.last_hidden_state: [B, seq_len, 128]
            enc_hs = encoder_out.last_hidden_state  # [B, seq_len, 128]
            attn_mask = batch_on_device['attention_mask']  # [B, seq_len]

            # Map labels → item index, save per-sample encoder sequence
            labels = batch_on_device['labels'].cpu()

            for i in range(enc_hs.shape[0]):
                label_tokens = tuple(labels[i, :n_digit].tolist())
                item_idx = tokens_to_item_idx.get(label_tokens)
                if item_idx is not None:
                    # Extract only non-padding positions
                    valid_len = attn_mask[i].sum().item()
                    seq = enc_hs[i, :valid_len, :].cpu()  # [valid_len, 128]
                    encoder_seqs_per_item[item_idx].append(seq)
                    seq_len_stats.append(valid_len)
                    total_samples += 1

            if args.test and batch_idx == 0:
                print(f"\n  [DEBUG] encoder hidden state shape: {enc_hs.shape}")
                print(f"  [DEBUG] attention_mask shape: {attn_mask.shape}")
                print(f"  [DEBUG] first sample valid_len: {attn_mask[0].sum().item()}")

    print(f"\n  Total samples: {total_samples}")
    print(f"  Items with encoder sequences: {len(encoder_seqs_per_item)}")
    if seq_len_stats:
        import numpy as np
        print(f"  Seq len stats: min={min(seq_len_stats)}, max={max(seq_len_stats)}, "
              f"mean={np.mean(seq_len_stats):.1f}, median={np.median(seq_len_stats):.0f}")

    # Save as dict of lists (each element is [seq_len_i, 128])
    # We keep it as a list of tensors per item (not stacked) because seq_len varies
    print("Saving...")
    out_path = os.path.join(output_dir, 'encoder_sequences.pt')
    torch.save(dict(encoder_seqs_per_item), out_path)
    file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.1f} MB")
    print("Done!")


def main():
    parser = argparse.ArgumentParser(description='Extract T5 Encoder Sequences (full)')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='AmazonReviews2023',
                        help='Dataset name (e.g. AmazonReviews2023, AmazonReviews2014)')
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'],
                        help='Which pipeline split to extract from (default: train)')
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    if args.output_dir is None:
        suffix = '' if args.split == 'train' else f'_{args.split}'
        args.output_dir = os.path.join(os.path.dirname(__file__), '..', 'hidden_states',
                                       f'{args.dataset}_{args.category}{suffix}')

    extract(args)


if __name__ == '__main__':
    main()
