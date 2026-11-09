"""
Using existing hidden_states.pt training data to verify:

1. When items share the same digit1 (ID1), do they also share digit2, digit3, and the final item?
   → Statistical analysis on semantic ID co-occurrence

2. Re-examine PART 2's h2 similarity claim:
   - Group items by their digit1 value
   - Within the same digit1 group: compute intra-group h2 similarity (these share ID1)
   - Across different digit1 groups: compute inter-group h2 similarity
   - Use CENTERED h2 to avoid the bias issue

3. Same analysis for h3 conditioned on (digit1, digit2) prefix
"""

import os
import sys
import json
import random
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict, Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def main():
    # Load data
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')

    print("Loading data...")
    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        mapping = json.load(f)

    # ============================================================
    # PART 1: Semantic ID structure analysis
    # How many items share the same digit1? Same (d1,d2)? Same (d1,d2,d3)?
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 1: Semantic ID structure - how many items per ID prefix?")
    print("=" * 70)

    # Group items by their semantic ID prefixes
    digit1_groups = defaultdict(list)      # digit1 -> [item_indices]
    digit12_groups = defaultdict(list)     # (d1,d2) -> [item_indices]
    digit123_groups = defaultdict(list)    # (d1,d2,d3) -> [item_indices]

    for idx_str, info in mapping.items():
        idx = int(idx_str)
        sem_id = info['semantic_id']  # [token_d1, token_d2, token_d3, token_d4]
        digit1_groups[sem_id[0]].append(idx)
        digit12_groups[(sem_id[0], sem_id[1])].append(idx)
        digit123_groups[(sem_id[0], sem_id[1], sem_id[2])].append(idx)

    print(f"\n  Total items: {len(mapping)}")
    print(f"\n  Unique digit1 values: {len(digit1_groups)}")
    sizes_d1 = [len(v) for v in digit1_groups.values()]
    print(f"    Items per digit1: min={min(sizes_d1)}, max={max(sizes_d1)}, "
          f"avg={np.mean(sizes_d1):.1f}, median={np.median(sizes_d1):.0f}")

    # Distribution of digit1 group sizes
    print(f"\n    Top 10 digit1 groups by size:")
    for d1, items in sorted(digit1_groups.items(), key=lambda x: len(x[1]), reverse=True)[:10]:
        print(f"      digit1={d1}: {len(items)} items")

    print(f"\n  Unique (digit1, digit2) prefixes: {len(digit12_groups)}")
    sizes_d12 = [len(v) for v in digit12_groups.values()]
    print(f"    Items per (d1,d2): min={min(sizes_d12)}, max={max(sizes_d12)}, "
          f"avg={np.mean(sizes_d12):.1f}, median={np.median(sizes_d12):.0f}")

    print(f"\n  Unique (digit1, digit2, digit3) prefixes: {len(digit123_groups)}")
    sizes_d123 = [len(v) for v in digit123_groups.values()]
    print(f"    Items per (d1,d2,d3): min={min(sizes_d123)}, max={max(sizes_d123)}, "
          f"avg={np.mean(sizes_d123):.1f}, median={np.median(sizes_d123):.0f}")

    # ============================================================
    # PART 2: h2 similarity - CENTERED, grouped by digit1
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 2: Centered h2 similarity grouped by digit1")
    print("=" * 70)

    # Compute global mean for h2
    all_h2 = []
    for idx, tensor in hs_dict.items():
        # Sample 1 context per item to avoid bias toward popular items
        all_h2.append(tensor[0, 1, :])  # h2 = layer index 1
    all_h2_t = torch.stack(all_h2)
    h2_global_mean = all_h2_t.mean(dim=0)
    print(f"\n  h2 global mean norm: {h2_global_mean.norm():.4f}")

    # For each digit1 group with enough items, compute:
    # - Intra-group h2 similarity (items sharing digit1)
    # - Compare with inter-group (items with different digit1)

    # Select digit1 groups with >= 20 items
    large_d1_groups = {d1: items for d1, items in digit1_groups.items() if len(items) >= 20}
    print(f"  digit1 groups with >= 20 items: {len(large_d1_groups)}")

    # Sample 10 groups
    random.seed(42)
    sampled_d1_keys = random.sample(list(large_d1_groups.keys()), min(10, len(large_d1_groups)))

    intra_d1_sims = []  # h2 sim between items sharing the same digit1
    inter_d1_sims = []  # h2 sim between items with different digit1

    for d1 in sampled_d1_keys:
        items = large_d1_groups[d1]
        # Get mean h2 per item (centered)
        reps = []
        for item_idx in items[:30]:  # cap at 30
            if item_idx not in hs_dict:
                continue
            h2_mean = hs_dict[item_idx][:, 1, :].mean(dim=0) - h2_global_mean
            reps.append(h2_mean)
        if len(reps) < 5:
            continue
        reps_t = torch.stack(reps)
        reps_norm = F.normalize(reps_t, dim=1)
        sim = torch.mm(reps_norm, reps_norm.t())
        n = reps_t.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        sims = sim[mask].tolist()
        intra_d1_sims.extend(sims)

        mean_sim = np.mean(sims)
        print(f"    digit1={d1}: {len(reps)} items, centered h2 intra-group sim = {mean_sim:.4f}")

    # Inter-group: pick items from different digit1 groups
    for i in range(len(sampled_d1_keys)):
        for j in range(i+1, len(sampled_d1_keys)):
            items_i = large_d1_groups[sampled_d1_keys[i]][:10]
            items_j = large_d1_groups[sampled_d1_keys[j]][:10]
            reps_i, reps_j = [], []
            for idx in items_i:
                if idx in hs_dict:
                    reps_i.append(hs_dict[idx][:, 1, :].mean(dim=0) - h2_global_mean)
            for idx in items_j:
                if idx in hs_dict:
                    reps_j.append(hs_dict[idx][:, 1, :].mean(dim=0) - h2_global_mean)
            if len(reps_i) < 3 or len(reps_j) < 3:
                continue
            ri = F.normalize(torch.stack(reps_i), dim=1)
            rj = F.normalize(torch.stack(reps_j), dim=1)
            cross = torch.mm(ri, rj.t())
            inter_d1_sims.extend(cross.flatten().tolist())

    intra_arr = np.array(intra_d1_sims)
    inter_arr = np.array(inter_d1_sims)
    print(f"\n  SUMMARY (centered h2):")
    print(f"    Intra-digit1 (same d1, different items): mean={intra_arr.mean():.4f}, std={intra_arr.std():.4f}")
    print(f"    Inter-digit1 (different d1):             mean={inter_arr.mean():.4f}, std={inter_arr.std():.4f}")
    print(f"    Gap: {intra_arr.mean() - inter_arr.mean():.4f}")

    # ============================================================
    # PART 3: h3 similarity - CENTERED, grouped by (digit1, digit2)
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 3: Centered h3 similarity grouped by (digit1, digit2)")
    print("=" * 70)

    # Compute global mean for h3
    all_h3 = []
    for idx, tensor in hs_dict.items():
        all_h3.append(tensor[0, 2, :])
    all_h3_t = torch.stack(all_h3)
    h3_global_mean = all_h3_t.mean(dim=0)

    large_d12_groups = {k: v for k, v in digit12_groups.items() if len(v) >= 5}
    print(f"  (d1,d2) groups with >= 5 items: {len(large_d12_groups)}")

    sampled_d12_keys = random.sample(list(large_d12_groups.keys()), min(10, len(large_d12_groups)))

    intra_d12_sims = []
    for prefix in sampled_d12_keys:
        items = large_d12_groups[prefix]
        reps = []
        for item_idx in items[:20]:
            if item_idx not in hs_dict:
                continue
            h3_mean = hs_dict[item_idx][:, 2, :].mean(dim=0) - h3_global_mean
            reps.append(h3_mean)
        if len(reps) < 3:
            continue
        reps_t = torch.stack(reps)
        reps_norm = F.normalize(reps_t, dim=1)
        sim = torch.mm(reps_norm, reps_norm.t())
        n = reps_t.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        sims = sim[mask].tolist()
        intra_d12_sims.extend(sims)
        print(f"    prefix={prefix}: {len(reps)} items, centered h3 intra-group sim = {np.mean(sims):.4f}")

    # Inter (d1,d2)-group
    inter_d12_sims = []
    for i in range(len(sampled_d12_keys)):
        for j in range(i+1, len(sampled_d12_keys)):
            items_i = large_d12_groups[sampled_d12_keys[i]][:10]
            items_j = large_d12_groups[sampled_d12_keys[j]][:10]
            reps_i, reps_j = [], []
            for idx in items_i:
                if idx in hs_dict:
                    reps_i.append(hs_dict[idx][:, 2, :].mean(dim=0) - h3_global_mean)
            for idx in items_j:
                if idx in hs_dict:
                    reps_j.append(hs_dict[idx][:, 2, :].mean(dim=0) - h3_global_mean)
            if len(reps_i) < 2 or len(reps_j) < 2:
                continue
            ri = F.normalize(torch.stack(reps_i), dim=1)
            rj = F.normalize(torch.stack(reps_j), dim=1)
            cross = torch.mm(ri, rj.t())
            inter_d12_sims.extend(cross.flatten().tolist())

    intra_d12_arr = np.array(intra_d12_sims)
    inter_d12_arr = np.array(inter_d12_sims)
    print(f"\n  SUMMARY (centered h3):")
    print(f"    Intra-(d1,d2) (same prefix, different items): mean={intra_d12_arr.mean():.4f}")
    print(f"    Inter-(d1,d2) (different prefix):             mean={inter_d12_arr.mean():.4f}")
    print(f"    Gap: {intra_d12_arr.mean() - inter_d12_arr.mean():.4f}")

    # ============================================================
    # PART 4: Revisit PART 2's claim - is h2 similarity across users
    # just because of shared bias, not because digit1 dominates?
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 4: Recheck - among items with SAME digit1,")
    print("        is h2 still discriminative for individual items?")
    print("=" * 70)

    # Pick the largest digit1 group
    largest_d1, largest_items = max(digit1_groups.items(), key=lambda x: len(x[1]))
    print(f"\n  Largest digit1 group: digit1={largest_d1}, {len(largest_items)} items")

    # Among these items (all sharing digit1), compute centered h2 intra-item vs inter-item similarity
    # "intra-item" = same item, different user contexts
    # "inter-item" = different items (but same digit1!)
    items_with_multi = [(idx, hs_dict[idx]) for idx in largest_items
                        if idx in hs_dict and hs_dict[idx].shape[0] >= 5]
    print(f"  Items with >= 5 contexts in this group: {len(items_with_multi)}")

    if len(items_with_multi) >= 5:
        sampled = random.sample(items_with_multi, min(10, len(items_with_multi)))

        # Compute h2 global mean within this digit1 group
        group_h2_vecs = []
        for idx in largest_items:
            if idx in hs_dict:
                group_h2_vecs.append(hs_dict[idx][0, 1, :])
        group_h2_mean = torch.stack(group_h2_vecs).mean(dim=0)

        # Intra-item (same item, same digit1, different user contexts)
        intra_item_sims = []
        for idx, tensor in sampled:
            vecs = tensor[:, 1, :] - group_h2_mean  # centered within group
            vecs_n = F.normalize(vecs, dim=1)
            sim = torch.mm(vecs_n, vecs_n.t())
            n = vecs.shape[0]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            intra_item_sims.extend(sim[mask].tolist())

        # Inter-item (different items, same digit1)
        inter_item_sims = []
        for i in range(len(sampled)):
            for j in range(i+1, len(sampled)):
                vi = sampled[i][1][:20, 1, :] - group_h2_mean
                vj = sampled[j][1][:20, 1, :] - group_h2_mean
                vi_n = F.normalize(vi, dim=1)
                vj_n = F.normalize(vj, dim=1)
                cross = torch.mm(vi_n, vj_n.t())
                inter_item_sims.extend(cross.flatten().tolist())

        intra_item_arr = np.array(intra_item_sims)
        inter_item_arr = np.array(inter_item_sims)
        print(f"\n  Within digit1={largest_d1} group (centered by group mean):")
        print(f"    Intra-item sim (same item, diff contexts): mean={intra_item_arr.mean():.4f}")
        print(f"    Inter-item sim (diff items, same digit1):  mean={inter_item_arr.mean():.4f}")
        print(f"    Gap: {intra_item_arr.mean() - inter_item_arr.mean():.4f}")
        print(f"\n  Interpretation:")
        print(f"    If gap > 0: h2 CAN distinguish items even within the same digit1 group")
        print(f"    If gap ~ 0: h2 区分度主要来自 digit1 本身，digit1 确定后 h2 就分不清了")


if __name__ == '__main__':
    main()
