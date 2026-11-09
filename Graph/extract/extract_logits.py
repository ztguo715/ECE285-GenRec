"""
Extract decoder logits from pre-trained TIGER model via teacher forcing.

For each training sample, runs the model forward pass, extracts the logits at 
positions 0-3 (predicting the 4 semantic ID digits), and groups them by target item.

Output:
  - logits/item_mapping.json: 0-based index → {original_id, semantic_id}
  - logits/logits.pt: {item_idx: tensor [n_contexts, 4, vocab_size]}

This can be used for offline reranking (方案A) by precomputing TIGER scores.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def build_reverse_mapping(tokenizer, dataset):
    """
    Build mappings:
      - tokens_to_item_idx: token_tuple → 0-based item index
      - item_idx_to_info: 0-based item index → {original_id, semantic_id}
    """
    id2item = dataset.id_mapping['id2item']  # 0=[PAD], 1=first item, ...
    item2id = dataset.item2id                # item_str → 1-based int

    tokens_to_item_idx = {}
    item_idx_to_info = {}

    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        one_based_id = item2id[item_str]
        zero_based_idx = one_based_id - 1
        tokens_to_item_idx[token_tuple] = zero_based_idx
        item_idx_to_info[zero_based_idx] = {
            'original_id': item_str,
            'semantic_id': list(token_tuple),
        }

    return tokens_to_item_idx, item_idx_to_info


def extract(args):
    # Resolve paths
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'{args.dataset}-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    sem_ids_path = os.path.abspath(sem_ids_path)

    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Initialize Pipeline (loads model, dataset, tokenizer)
    config_dict = {
        'category': args.category,
        'custom_sem_ids_path': sem_ids_path,
    }

    print(f"Initializing Pipeline...")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Category: {args.category}")
    print(f"  Semantic IDs: {sem_ids_path}")

    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name=args.dataset,
        checkpoint_path=checkpoint_path,
        config_dict=config_dict,
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    device = pipeline.config['device']

    model.eval()
    model.to(device)

    # Build reverse mapping
    print("Building reverse mapping (token_tuple → item_idx)...")
    tokens_to_item_idx, item_idx_to_info = build_reverse_mapping(tokenizer, dataset)
    print(f"  Mapped {len(tokens_to_item_idx)} items")

    # Save item mapping
    mapping_path = os.path.join(output_dir, 'item_mapping.json')
    # Convert int keys to str for JSON
    mapping_json = {str(k): v for k, v in item_idx_to_info.items()}
    with open(mapping_path, 'w') as f:
        json.dump(mapping_json, f, indent=2)
    print(f"  Saved item mapping to {mapping_path}")

    # DataLoader for the requested split
    split_name = args.split
    split_dataset = pipeline.tokenized_datasets[split_name]
    split_dataloader = DataLoader(
        split_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn[split_name],
    )

    # Extract logits
    print(f"\nExtracting logits (split={split_name})...")
    print(f"  Total samples: {len(split_dataset)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Test mode: {args.test}")

    n_digit = tokenizer.n_digit  # 4
    vocab_size = model.t5.config.vocab_size  # 1027
    logits_per_item = defaultdict(list)
    total_samples = 0
    unmapped_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(split_dataloader, desc="Extracting")):
            if args.test and batch_idx >= 2:
                break

            # Move batch to device
            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Forward pass to get logits
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=False,  # Don't need hidden states
            )

            # Extract logits: [B, seq_len, vocab_size]
            # We only need positions 0-3 (predicting the 4 semantic ID digits)
            logits = outputs.logits[:, :n_digit, :].cpu()  # [B, 4, vocab_size]

            # Map labels → item index
            labels = batch_on_device['labels'].cpu()  # [B, 5] = [digit1, digit2, digit3, digit4, eos]

            for i in range(logits.shape[0]):
                # Extract token tuple from labels (exclude eos)
                label_tokens = tuple(labels[i, :n_digit].tolist())
                item_idx = tokens_to_item_idx.get(label_tokens)
                if item_idx is not None:
                    logits_per_item[item_idx].append(logits[i])  # [4, vocab_size]
                    total_samples += 1
                else:
                    unmapped_count += 1

            if args.test and batch_idx == 0:
                # Print debug info for first batch
                print(f"\n  [DEBUG] First batch:")
                print(f"    Batch keys: {list(batch.keys())}")
                print(f"    input_ids shape: {batch['input_ids'].shape}")
                print(f"    labels shape: {batch['labels'].shape}")
                print(f"    logits shape: {outputs.logits.shape}")
                print(f"    extracted logits shape: {logits.shape}")
                sample_label = tuple(labels[0, :n_digit].tolist())
                sample_idx = tokens_to_item_idx.get(sample_label)
                print(f"    sample label tokens: {sample_label}")
                print(f"    mapped to item_idx: {sample_idx}")
                if sample_idx is not None:
                    print(f"    item info: {item_idx_to_info[sample_idx]}")

    print(f"\n  Total samples processed: {total_samples}")
    print(f"  Unmapped samples: {unmapped_count}")
    print(f"  Unique items with logits: {len(logits_per_item)}")

    # Convert to tensors: {item_idx: tensor [n_contexts, 4, vocab_size]}
    print(f"\nConverting to tensors...")
    logits_dict = {}
    for item_idx, logits_list in tqdm(logits_per_item.items(), desc="Stacking"):
        logits_dict[item_idx] = torch.stack(logits_list)  # [n_contexts, 4, vocab_size]

    # Print some stats
    context_counts = [v.shape[0] for v in logits_dict.values()]
    print(f"  Contexts per item - min: {min(context_counts)}, max: {max(context_counts)}, "
          f"avg: {sum(context_counts)/len(context_counts):.1f}")
    print(f"  Shape per item: [n_contexts, 4, {vocab_size}]")

    # Save
    logits_path = os.path.join(output_dir, 'logits.pt')
    print(f"\nSaving logits to {logits_path}...")
    torch.save(logits_dict, logits_path)

    file_size_mb = os.path.getsize(logits_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"\nDone!")


def main():
    parser = argparse.ArgumentParser(description='Extract TIGER decoder logits for offline reranking')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to TIGER model checkpoint (.pth)')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2023',
                        help='Dataset name (e.g. AmazonReviews2023, AmazonReviews2014)')
    parser.add_argument('--category', type=str, default='Musical_Instruments',
                        help='Dataset category')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for forward pass')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'],
                        help='Which pipeline split to extract from (default: train)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory. Default: Graph/logits/{dataset}_{category}/ '
                             'for train, Graph/logits/{dataset}_{category}_val/ for val.')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: only process 2 batches')
    args = parser.parse_args()

    if args.output_dir is None:
        suffix = '' if args.split == 'train' else f'_{args.split}'
        args.output_dir = os.path.join(os.path.dirname(__file__), 'logits',
                                       f'{args.dataset}_{args.category}{suffix}')

    extract(args)


if __name__ == '__main__':
    main()
