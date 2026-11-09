"""
Local Centering experiment:

For "Decode-1 + Lookup-rest", after digit1 is determined, KNN searches within
the same digit1 group. The question is: does LOCAL centering (per-digit1 group
mean subtraction) improve h2's ability to distinguish items within the group?

Compare three centering strategies for within-digit1 h2 discrimination:
  A) No centering (raw h2)
  B) Global centering (subtract global h2 mean)
  C) Local centering (subtract per-digit1-group h2 mean)

Also do the same for h3 within (d1,d2) groups.
"""

import os
import sys
import json
import random
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def compute_gap(items_with_data, center_vec, layer_idx, max_items=15, max_contexts=10):
    """
    Given a list of (item_idx, tensor) and a centering vector,
    compute intra-item vs inter-item cosine similarity gap.

    Returns (intra_mean, inter_mean, gap, n_items_used) or None if insufficient data.
    """
    # Filter items with enough contexts
    valid = [(idx, t) for idx, t in items_with_data if t.shape[0] >= 3]
    if len(valid) < 3:
        return None
    valid = valid[:max_items]

    intra_sims = []
    item_reps = []  # (idx, centered_vecs) for inter-item computation

    for idx, tensor in valid:
        vecs = tensor[:max_contexts, layer_idx, :] - center_vec
        vecs_n = F.normalize(vecs, dim=1)

        # Intra-item
        n = vecs.shape[0]
        if n >= 2:
            sim = torch.mm(vecs_n, vecs_n.t())
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            intra_sims.extend(sim[mask].tolist())

        item_reps.append(vecs_n)

    # Inter-item
    inter_sims = []
    for i in range(len(item_reps)):
        for j in range(i + 1, len(item_reps)):
            cross = torch.mm(item_reps[i], item_reps[j].t())
            inter_sims.extend(cross.flatten().tolist())

    if len(intra_sims) < 5 or len(inter_sims) < 5:
        return None

    intra_mean = np.mean(intra_sims)
    inter_mean = np.mean(inter_sims)
    return intra_mean, inter_mean, intra_mean - inter_mean, len(valid)


def main():
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')

    print("Loading data...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu')
    print(f"  Loaded {len(hs_dict)} items", flush=True)
    with open(mapping_path) as f:
        mapping = json.load(f)

    # Group items by semantic ID prefixes
    digit1_groups = defaultdict(list)
    digit12_groups = defaultdict(list)

    for idx_str, info in mapping.items():
        idx = int(idx_str)
        sem_id = info['semantic_id']
        digit1_groups[sem_id[0]].append(idx)
        digit12_groups[(sem_id[0], sem_id[1])].append(idx)

    # ============================================================
    # PART 1: h2 within-digit1 discrimination — 3 centering methods
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 1: h2 within-digit1 gap — No centering vs Global vs Local")
    print("=" * 70)

    # Compute global h2 mean
    all_h2 = []
    for idx, tensor in hs_dict.items():
        all_h2.append(tensor[0, 1, :])
    global_h2_mean = torch.stack(all_h2).mean(dim=0)
    zero_vec = torch.zeros_like(global_h2_mean)

    # Select digit1 groups with >= 20 items that have >= 3 contexts each
    large_d1_groups = {}
    for d1, items in digit1_groups.items():
        items_with_data = [(idx, hs_dict[idx]) for idx in items
                           if idx in hs_dict and hs_dict[idx].shape[0] >= 3]
        if len(items_with_data) >= 10:
            large_d1_groups[d1] = items_with_data

    print(f"  digit1 groups with >= 10 qualified items: {len(large_d1_groups)}")

    random.seed(42)
    sampled_d1_keys = random.sample(list(large_d1_groups.keys()),
                                     min(20, len(large_d1_groups)))

    results_no_center = []
    results_global = []
    results_local = []

    for gi, d1 in enumerate(sampled_d1_keys):
        items_with_data = large_d1_groups[d1]
        print(f"  Processing digit1 group {gi+1}/{len(sampled_d1_keys)}: d1={d1}, "
              f"{len(items_with_data)} items...", flush=True)

        # Compute local mean (per-digit1 group)
        local_h2_vecs = []
        for idx, tensor in items_with_data:
            local_h2_vecs.append(tensor[:, 1, :].mean(dim=0))
        local_h2_mean = torch.stack(local_h2_vecs).mean(dim=0)

        # A) No centering
        r = compute_gap(items_with_data, zero_vec, layer_idx=1)
        if r:
            results_no_center.append(r)

        # B) Global centering
        r = compute_gap(items_with_data, global_h2_mean, layer_idx=1)
        if r:
            results_global.append(r)

        # C) Local centering
        r = compute_gap(items_with_data, local_h2_mean, layer_idx=1)
        if r:
            results_local.append(r)

    print(f"\n  Results across {len(sampled_d1_keys)} digit1 groups:\n")
    print(f"  {'Method':<20} {'Intra':>8} {'Inter':>8} {'Gap':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")

    for name, results in [("No centering", results_no_center),
                           ("Global centering", results_global),
                           ("Local centering", results_local)]:
        if results:
            avg_intra = np.mean([r[0] for r in results])
            avg_inter = np.mean([r[1] for r in results])
            avg_gap = np.mean([r[2] for r in results])
            print(f"  {name:<20} {avg_intra:>8.4f} {avg_inter:>8.4f} {avg_gap:>8.4f}")

    # Per-group detail for local centering
    print(f"\n  Per-group detail (local centering):")
    for i, d1 in enumerate(sampled_d1_keys):
        if i < len(results_local):
            r = results_local[i]
            n_items = len(large_d1_groups[d1])
            print(f"    d1={d1:>4}: {r[3]:>3} items, "
                  f"intra={r[0]:.4f}, inter={r[1]:.4f}, gap={r[2]:.4f}")

    # ============================================================
    # PART 2: h3 within-(d1,d2) discrimination — 3 centering methods
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 2: h3 within-(d1,d2) gap — No centering vs Global vs Local")
    print("=" * 70)

    # Compute global h3 mean
    all_h3 = []
    for idx, tensor in hs_dict.items():
        all_h3.append(tensor[0, 2, :])
    global_h3_mean = torch.stack(all_h3).mean(dim=0)

    # Select (d1,d2) groups with >= 5 items
    large_d12_groups = {}
    for prefix, items in digit12_groups.items():
        items_with_data = [(idx, hs_dict[idx]) for idx in items
                           if idx in hs_dict and hs_dict[idx].shape[0] >= 3]
        if len(items_with_data) >= 4:
            large_d12_groups[prefix] = items_with_data

    print(f"  (d1,d2) groups with >= 4 qualified items: {len(large_d12_groups)}")

    sampled_d12_keys = random.sample(list(large_d12_groups.keys()),
                                      min(20, len(large_d12_groups)))

    results_no_center_h3 = []
    results_global_h3 = []
    results_local_h3 = []

    for prefix in sampled_d12_keys:
        items_with_data = large_d12_groups[prefix]

        # Local mean for this (d1,d2) group
        local_h3_vecs = []
        for idx, tensor in items_with_data:
            local_h3_vecs.append(tensor[:, 2, :].mean(dim=0))
        local_h3_mean = torch.stack(local_h3_vecs).mean(dim=0)

        r = compute_gap(items_with_data, zero_vec, layer_idx=2)
        if r:
            results_no_center_h3.append(r)

        r = compute_gap(items_with_data, global_h3_mean, layer_idx=2)
        if r:
            results_global_h3.append(r)

        r = compute_gap(items_with_data, local_h3_mean, layer_idx=2)
        if r:
            results_local_h3.append(r)

    print(f"\n  Results across {len(sampled_d12_keys)} (d1,d2) groups:\n")
    print(f"  {'Method':<20} {'Intra':>8} {'Inter':>8} {'Gap':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")

    for name, results in [("No centering", results_no_center_h3),
                           ("Global centering", results_global_h3),
                           ("Local centering", results_local_h3)]:
        if results:
            avg_intra = np.mean([r[0] for r in results])
            avg_inter = np.mean([r[1] for r in results])
            avg_gap = np.mean([r[2] for r in results])
            print(f"  {name:<20} {avg_intra:>8.4f} {avg_inter:>8.4f} {avg_gap:>8.4f}")

    # ============================================================
    # PART 3: Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
  Local centering subtracts the per-group mean instead of the global mean.
  If local centering significantly improves the gap compared to global centering,
  it means there's a group-specific bias beyond the global bias that obscures
  item-level discrimination.

  For "Decode-1 + Lookup-rest":
    - digit1 is decoded normally (beam search step 1)
    - h2 KNN searches within the digit1 group
    - Local centering = subtract mean of that digit1 group's h2 vectors
    - This is cheap: only 256 local means to precompute and store
""")


if __name__ == '__main__':
    main()
