"""
Verify extracted negative samples data.

Load and analyze the negative samples data to ensure quality:
1. Check data shapes and types
2. Analyze wrong d1 distribution (by teacher rank)
3. Compare with Oracle penalty experiment expectations
4. Validate logprob ranges
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
import numpy as np


def verify(args):
    """Verify negative samples data."""
    
    data_path = os.path.join(args.data_dir, 'sample_data.pt')
    metadata_path = os.path.join(args.data_dir, 'metadata.json')
    
    print(f"Loading negative samples data...")
    print(f"  Data: {data_path}")
    print(f"  Metadata: {metadata_path}")
    
    if not os.path.exists(data_path):
        print(f"ERROR: Data file not found: {data_path}")
        return
    
    if not os.path.exists(metadata_path):
        print(f"ERROR: Metadata file not found: {metadata_path}")
        return
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"\n{'='*60}")
    print(f"METADATA")
    print(f"{'='*60}")
    for k, v in metadata.items():
        print(f"  {k}: {v}")
    
    # Load data
    data = torch.load(data_path)
    
    gt_triplets = data['gt_triplets']  # [N, 3]
    wrong_d1 = data['wrong_d1']  # [N, K]
    wrong_d1_logprob = data['wrong_d1_logprob']  # [N, K]
    n_wrong = data['n_wrong']  # [N]
    
    N = gt_triplets.shape[0]
    K = wrong_d1.shape[1]
    
    print(f"\n{'='*60}")
    print(f"DATA SHAPES")
    print(f"{'='*60}")
    print(f"  gt_triplets: {gt_triplets.shape} ({gt_triplets.dtype})")
    print(f"  wrong_d1: {wrong_d1.shape} ({wrong_d1.dtype})")
    print(f"  wrong_d1_logprob: {wrong_d1_logprob.shape} ({wrong_d1_logprob.dtype})")
    print(f"  n_wrong: {n_wrong.shape} ({n_wrong.dtype})")
    print(f"\n  N (samples): {N:,}")
    print(f"  K (top-k): {K}")
    
    # Analyze GT triplets
    print(f"\n{'='*60}")
    print(f"GT TRIPLET ANALYSIS")
    print(f"{'='*60}")
    
    gt_d1 = gt_triplets[:, 0]
    gt_d2 = gt_triplets[:, 1]
    gt_d3 = gt_triplets[:, 2]
    
    print(f"  d1 - min: {gt_d1.min().item()}, max: {gt_d1.max().item()}, "
          f"unique: {len(gt_d1.unique())}")
    print(f"  d2 - min: {gt_d2.min().item()}, max: {gt_d2.max().item()}, "
          f"unique: {len(gt_d2.unique())}")
    print(f"  d3 - min: {gt_d3.min().item()}, max: {gt_d3.max().item()}, "
          f"unique: {len(gt_d3.unique())}")
    
    # Count unique (d1,d2,d3) triplets
    triplet_tuples = [tuple(t.tolist()) for t in gt_triplets]
    unique_triplets = len(set(triplet_tuples))
    print(f"\n  Unique triplets: {unique_triplets:,} / {N:,} "
          f"({unique_triplets/N*100:.1f}%)")
    
    # Analyze n_wrong distribution
    print(f"\n{'='*60}")
    print(f"N_WRONG DISTRIBUTION")
    print(f"{'='*60}")
    
    print(f"  min: {n_wrong.min().item()}")
    print(f"  max: {n_wrong.max().item()}")
    print(f"  mean: {n_wrong.float().mean().item():.2f}")
    print(f"  median: {n_wrong.float().median().item():.1f}")
    
    wrong_counts = torch.bincount(n_wrong)
    print(f"\n  Distribution:")
    for k in range(min(K + 1, len(wrong_counts))):
        if k < len(wrong_counts) and wrong_counts[k] > 0:
            pct = wrong_counts[k].item() / N * 100
            print(f"    {k:2d} wrong d1: {wrong_counts[k].item():6,} ({pct:5.2f}%)")
    
    # Analyze wrong_d1 tokens
    print(f"\n{'='*60}")
    print(f"WRONG D1 ANALYSIS")
    print(f"{'='*60}")
    
    # Mask valid entries (not -1 padding)
    valid_mask = wrong_d1 != -1
    valid_wrong_d1 = wrong_d1[valid_mask]
    
    print(f"  Total wrong d1 entries: {valid_wrong_d1.numel():,}")
    print(f"  Token range: [{valid_wrong_d1.min().item()}, {valid_wrong_d1.max().item()}]")
    print(f"  Expected range: [1, {metadata['codebook_size']}]")
    
    # Check if any wrong d1 == GT d1 (should be 0)
    wrong_matches_gt = 0
    for i in range(N):
        n = n_wrong[i].item()
        if n > 0:
            if (wrong_d1[i, :n] == gt_d1[i]).any():
                wrong_matches_gt += 1
    
    print(f"\n  Samples where wrong d1 contains GT d1: {wrong_matches_gt}")
    print(f"    (Should be 0!)")
    
    # Analyze logprobs
    print(f"\n{'='*60}")
    print(f"LOGPROB ANALYSIS")
    print(f"{'='*60}")
    
    valid_logprob = wrong_d1_logprob[valid_mask]
    
    print(f"  Valid entries: {valid_logprob.numel():,}")
    print(f"  min: {valid_logprob.min().item():.4f}")
    print(f"  max: {valid_logprob.max().item():.4f}")
    print(f"  mean: {valid_logprob.float().mean().item():.4f}")
    print(f"  median: {valid_logprob.float().median().item():.4f}")
    
    # Percentiles
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    pcts = torch.tensor(
        [torch.quantile(valid_logprob.float(), p/100).item() for p in percentiles]
    )
    print(f"\n  Percentiles:")
    for p, val in zip(percentiles, pcts):
        print(f"    P{p:2d}: {val:.4f}")
    
    # Analyze rank positions
    print(f"\n{'='*60}")
    print(f"RANK POSITION ANALYSIS")
    print(f"{'='*60}")
    print(f"  (Position in top-K, where 0 = highest wrong d1)")
    
    # For each position k, compute statistics
    print(f"\n  Position | Mean logprob | Median logprob | Samples")
    print(f"  {'-'*58}")
    for k in range(min(5, K)):
        # Get logprobs at position k (only for samples with n_wrong > k)
        mask = n_wrong > k
        if mask.sum() > 0:
            pos_logprobs = wrong_d1_logprob[mask, k]
            mean_lp = pos_logprobs.float().mean().item()
            median_lp = pos_logprobs.float().median().item()
            count = mask.sum().item()
            print(f"  {k:8d} | {mean_lp:12.4f} | {median_lp:14.4f} | {count:7,}")
    
    # Compare with Oracle penalty expectations
    print(f"\n{'='*60}")
    print(f"ORACLE PENALTY COMPARISON")
    print(f"{'='*60}")
    print(f"  Based on SID-Lens analysis.md diagnostics:")
    print(f"")
    print(f"  Near-miss (rank 2-5) expected properties:")
    print(f"    - Beat GT in 90.9% of paths")
    print(f"    - Median score advantage: +2.31 logprob")
    print(f"    - Oracle penalty needed: 2.0-2.5")
    print(f"")
    print(f"  Our extracted data (rank 1-4, i.e., positions 0-3):")
    
    # Compute mean logprob for top-4 positions
    top4_mask = n_wrong >= 4
    if top4_mask.sum() > 0:
        top4_logprobs = wrong_d1_logprob[top4_mask, :4]  # [n, 4]
        mean_top4 = top4_logprobs.float().mean().item()
        median_top4 = top4_logprobs.float().median().item()
        print(f"    - Mean logprob (pos 0-3): {mean_top4:.4f}")
        print(f"    - Median logprob (pos 0-3): {median_top4:.4f}")
        print(f"    - Samples with ≥4 wrong d1: {top4_mask.sum().item():,} "
              f"({top4_mask.sum().item()/N*100:.1f}%)")
    
    # Sample inspection
    print(f"\n{'='*60}")
    print(f"SAMPLE INSPECTION (first 5 samples)")
    print(f"{'='*60}")
    
    for i in range(min(5, N)):
        print(f"\n  Sample {i}:")
        print(f"    GT triplet: {gt_triplets[i].tolist()}")
        n = n_wrong[i].item()
        print(f"    n_wrong: {n}")
        if n > 0:
            show_n = min(5, n)
            print(f"    Wrong d1 (top {show_n}):")
            for k in range(show_n):
                token = wrong_d1[i, k].item()
                logprob = wrong_d1_logprob[i, k].item()
                print(f"      [{k}] token={token}, logprob={logprob:.4f}")
    
    # File size info
    print(f"\n{'='*60}")
    print(f"STORAGE INFO")
    print(f"{'='*60}")
    
    data_size_mb = os.path.getsize(data_path) / (1024 * 1024)
    metadata_size_kb = os.path.getsize(metadata_path) / 1024
    
    print(f"  sample_data.pt: {data_size_mb:.2f} MB")
    print(f"  metadata.json: {metadata_size_kb:.2f} KB")
    print(f"  Total: {data_size_mb:.2f} MB")
    
    # Per-sample storage
    per_sample_bytes = data_size_mb * 1024 * 1024 / N
    print(f"\n  Per-sample: {per_sample_bytes:.1f} bytes")
    print(f"    (expected: ~{(3+2*K)*2} bytes for int16/float16)")
    
    print(f"\n{'='*60}")
    print(f"VERIFICATION COMPLETE")
    print(f"{'='*60}")
    
    if wrong_matches_gt > 0:
        print(f"\n  ⚠️  WARNING: Found {wrong_matches_gt} samples where wrong d1 contains GT!")
        print(f"      This should not happen. Check extraction logic.")
    else:
        print(f"\n  ✅ All checks passed!")
        print(f"  ✅ Data ready for prefix-contrastive training")


def main():
    parser = argparse.ArgumentParser(
        description='Verify extracted negative samples data'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='Directory containing sample_data.pt and metadata.json'
    )
    args = parser.parse_args()
    
    if args.data_dir is None:
        args.data_dir = os.path.join(
            os.path.dirname(__file__),
            'negative_samples'
        )
    
    args.data_dir = os.path.abspath(args.data_dir)
    verify(args)


if __name__ == '__main__':
    main()
