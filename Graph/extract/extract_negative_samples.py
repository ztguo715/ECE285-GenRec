"""
Extract negative samples (wrong d1 candidates) from TIGER teacher model.

For prefix-contrastive training, we need:
1. GT triplet (d1, d2, d3) - already in labels
2. Top-K wrong d1 candidates from teacher step1 logits (excluding GT d1)
3. Optional: teacher logprob for each wrong d1 (for weighted sampling)

Output structure:
  negative_samples/
    sample_data.pt: {
      'contexts': List[int],              # [N] - sample indices
      'gt_triplets': tensor [N, 3],       # GT (d1, d2, d3)
      'wrong_d1': tensor [N, K],          # Top-K wrong d1 tokens (padded with -1)
      'wrong_d1_logprob': tensor [N, K],  # Optional: teacher logprobs (for sampling weights)
      'n_wrong': tensor [N],              # Number of valid wrong d1 per sample
    }
    metadata.json: {
      'n_samples': int,
      'top_k': int,
      'vocab_size': int,
      'codebook_size': int,
      ...
    }

Storage efficiency:
  - Use int16 for token IDs (vocab < 32767)
  - Use float16 for logprobs
  - Store only non-zero entries (K << vocab_size)
  - Total: ~N * (3 + 2*K) * 2 bytes ≈ 6MB for N=300K, K=10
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

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def extract_negative_samples(args):
    """Extract Top-K wrong d1 candidates from teacher model."""
    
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

    # Initialize Pipeline
    config_dict = {
        'category': args.category,
        'custom_sem_ids_path': sem_ids_path,
    }

    print(f"Initializing Pipeline...")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Category: {args.category}")
    print(f"  Semantic IDs: {sem_ids_path}")
    print(f"  Top-K wrong d1: {args.top_k}")

    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name=args.dataset,
        checkpoint_path=checkpoint_path,
        config_dict=config_dict,
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    device = pipeline.config['device']

    model.eval()
    model.to(device)

    # Get codebook info
    codebook_size = tokenizer.codebook_sizes[0]  # 256 (all 4 digits use same size)
    vocab_size = model.t5.config.vocab_size  # 1027
    n_digit = tokenizer.n_digit  # 4

    print(f"\nModel info:")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Codebook size: {codebook_size}")
    print(f"  n_digit: {n_digit}")

    # Create training DataLoader
    train_dataset = pipeline.tokenized_datasets['train']
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn['train'],
    )

    print(f"\nExtracting negative samples...")
    print(f"  Total training samples: {len(train_dataset)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Test mode: {args.test}")

    # Storage lists
    all_gt_triplets = []
    all_wrong_d1 = []
    all_wrong_d1_logprob = []
    all_n_wrong = []
    total_samples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(train_dataloader, desc="Extracting")):
            if args.test and batch_idx >= 5:
                break

            batch_size = batch['input_ids'].shape[0]
            
            # Move batch to device
            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Forward pass to get step 1 logits
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=False,
            )

            # Extract digit1 logits: [B, vocab_size]
            digit1_logits = outputs.logits[:, 0, :].cpu()  # Position 0 = digit1 prediction
            
            # Get GT labels: [B, 5] = [d1, d2, d3, d4, eos]
            labels = batch_on_device['labels'].cpu()
            gt_d1 = labels[:, 0]  # [B]
            gt_d2 = labels[:, 1]  # [B]
            gt_d3 = labels[:, 2]  # [B]
            gt_triplets = torch.stack([gt_d1, gt_d2, gt_d3], dim=1)  # [B, 3]

            # Extract digit1 slice from logits (tokens 1 to 256)
            # Token 0 = PAD, tokens 1-256 = semantic ID codes
            digit1_slice = digit1_logits[:, 1:codebook_size+1]  # [B, 256]
            digit1_logprob = F.log_softmax(digit1_slice, dim=-1)  # [B, 256]

            # Get Top-K+1 (to ensure we have K after excluding GT)
            topk_logprob, topk_indices = torch.topk(
                digit1_logprob, 
                k=min(args.top_k + 1, codebook_size),
                dim=-1,
                largest=True,
                sorted=True
            )  # [B, K+1], indices in range [0, 255]

            # Convert indices from [0,255] to actual tokens [1,256]
            topk_tokens = topk_indices + 1  # [B, K+1]

            # Filter out GT d1 and keep top-K
            batch_wrong_d1 = []
            batch_wrong_logprob = []
            batch_n_wrong = []

            for i in range(batch_size):
                # Mask for non-GT tokens
                mask = topk_tokens[i] != gt_d1[i]
                wrong_tokens = topk_tokens[i][mask][:args.top_k]  # At most K
                wrong_logprobs = topk_logprob[i][mask][:args.top_k]

                n_wrong = wrong_tokens.shape[0]
                
                # Pad to K with -1 (invalid token marker)
                if n_wrong < args.top_k:
                    wrong_tokens_padded = torch.full((args.top_k,), -1, dtype=torch.int16)
                    wrong_logprobs_padded = torch.full((args.top_k,), -100.0, dtype=torch.float16)
                    wrong_tokens_padded[:n_wrong] = wrong_tokens.to(torch.int16)
                    wrong_logprobs_padded[:n_wrong] = wrong_logprobs.to(torch.float16)
                else:
                    wrong_tokens_padded = wrong_tokens.to(torch.int16)
                    wrong_logprobs_padded = wrong_logprobs.to(torch.float16)

                batch_wrong_d1.append(wrong_tokens_padded)
                batch_wrong_logprob.append(wrong_logprobs_padded)
                batch_n_wrong.append(n_wrong)

            # Stack batch results
            batch_wrong_d1 = torch.stack(batch_wrong_d1)  # [B, K]
            batch_wrong_logprob = torch.stack(batch_wrong_logprob)  # [B, K]
            batch_n_wrong = torch.tensor(batch_n_wrong, dtype=torch.int16)  # [B]

            # Append to global lists
            all_gt_triplets.append(gt_triplets.to(torch.int16))
            all_wrong_d1.append(batch_wrong_d1)
            all_wrong_d1_logprob.append(batch_wrong_logprob)
            all_n_wrong.append(batch_n_wrong)
            total_samples += batch_size

            # Debug info for first batch
            if batch_idx == 0:
                print(f"\n  [DEBUG] First batch:")
                print(f"    Batch size: {batch_size}")
                print(f"    digit1_logits shape: {digit1_logits.shape}")
                print(f"    digit1_slice shape: {digit1_slice.shape}")
                print(f"    GT triplets shape: {gt_triplets.shape}")
                print(f"    Sample 0:")
                print(f"      GT d1: {gt_d1[0].item()}")
                print(f"      GT triplet: {gt_triplets[0].tolist()}")
                print(f"      Top-5 d1 tokens: {topk_tokens[0, :5].tolist()}")
                print(f"      Top-5 d1 logprobs: {topk_logprob[0, :5].tolist()}")
                print(f"      Wrong d1 (first {min(5, batch_n_wrong[0])}): {batch_wrong_d1[0, :5].tolist()}")
                print(f"      Wrong logprobs: {batch_wrong_logprob[0, :5].tolist()}")
                print(f"      n_wrong: {batch_n_wrong[0].item()}")

    # Concatenate all batches
    print(f"\n  Total samples processed: {total_samples}")
    print(f"  Concatenating results...")
    
    all_gt_triplets = torch.cat(all_gt_triplets, dim=0)  # [N, 3]
    all_wrong_d1 = torch.cat(all_wrong_d1, dim=0)  # [N, K]
    all_wrong_d1_logprob = torch.cat(all_wrong_d1_logprob, dim=0)  # [N, K]
    all_n_wrong = torch.cat(all_n_wrong, dim=0)  # [N]

    # Statistics
    print(f"\n  Statistics:")
    print(f"    Shape - gt_triplets: {all_gt_triplets.shape}")
    print(f"    Shape - wrong_d1: {all_wrong_d1.shape}")
    print(f"    Shape - wrong_d1_logprob: {all_wrong_d1_logprob.shape}")
    print(f"    Shape - n_wrong: {all_n_wrong.shape}")
    print(f"    n_wrong - min: {all_n_wrong.min().item()}, "
          f"max: {all_n_wrong.max().item()}, "
          f"mean: {all_n_wrong.float().mean().item():.1f}")
    
    # Count samples by n_wrong
    wrong_counts = torch.bincount(all_n_wrong)
    print(f"    n_wrong distribution:")
    for k in range(min(args.top_k + 1, len(wrong_counts))):
        if k < len(wrong_counts) and wrong_counts[k] > 0:
            print(f"      {k} wrong d1: {wrong_counts[k].item()} samples")

    # Save data
    data_dict = {
        'gt_triplets': all_gt_triplets,
        'wrong_d1': all_wrong_d1,
        'wrong_d1_logprob': all_wrong_d1_logprob,
        'n_wrong': all_n_wrong,
    }

    data_path = os.path.join(output_dir, 'sample_data.pt')
    print(f"\n  Saving to {data_path}...")
    torch.save(data_dict, data_path)

    data_size_mb = os.path.getsize(data_path) / (1024 * 1024)
    print(f"    File size: {data_size_mb:.2f} MB")

    # Save metadata
    metadata = {
        'n_samples': total_samples,
        'top_k': args.top_k,
        'vocab_size': vocab_size,
        'codebook_size': codebook_size,
        'n_digit': n_digit,
        'category': args.category,
        'checkpoint': checkpoint_path,
        'test_mode': args.test,
    }

    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"    Saved metadata to {metadata_path}")

    # Memory usage estimate
    per_sample_bytes = (
        3 * 2 +  # gt_triplets (3 int16)
        args.top_k * 2 +  # wrong_d1 (K int16)
        args.top_k * 2 +  # wrong_d1_logprob (K float16)
        2  # n_wrong (1 int16)
    )
    total_mb = (total_samples * per_sample_bytes) / (1024 * 1024)
    print(f"\n  Storage efficiency:")
    print(f"    Per-sample bytes: {per_sample_bytes}")
    print(f"    Estimated total: {total_mb:.2f} MB")
    print(f"    Actual total: {data_size_mb:.2f} MB")
    print(f"    Compression ratio: {total_mb / data_size_mb:.2f}x")

    print(f"\nDone!")
    print(f"\nUsage in training:")
    print(f"  data = torch.load('{data_path}')")
    print(f"  gt_triplets = data['gt_triplets']  # [N, 3]")
    print(f"  wrong_d1 = data['wrong_d1']  # [N, {args.top_k}], padded with -1")
    print(f"  wrong_d1_logprob = data['wrong_d1_logprob']  # [N, {args.top_k}]")
    print(f"  n_wrong = data['n_wrong']  # [N]")


def main():
    parser = argparse.ArgumentParser(
        description='Extract negative samples (wrong d1 candidates) from TIGER teacher'
    )
    parser.add_argument(
        '--checkpoint', 
        type=str, 
        required=True,
        help='Path to TIGER model checkpoint (.pth)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='AmazonReviews2023',
        help='Dataset name (e.g. AmazonReviews2023, AmazonReviews2014)'
    )
    parser.add_argument(
        '--category',
        type=str,
        default='Musical_Instruments',
        help='Dataset category'
    )
    parser.add_argument(
        '--batch_size', 
        type=int, 
        default=512,
        help='Batch size for forward pass'
    )
    parser.add_argument(
        '--top_k', 
        type=int, 
        default=10,
        help='Number of top wrong d1 candidates to extract (after excluding GT)'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default=None,
        help='Output directory (default: Graph/negative_samples/)'
    )
    parser.add_argument(
        '--test', 
        action='store_true',
        help='Test mode: only process 5 batches'
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(__file__),
            'negative_samples',
            f'{args.dataset}_{args.category}'
        )

    extract_negative_samples(args)


if __name__ == '__main__':
    main()
