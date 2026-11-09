"""
Supplement to verify_local_centering.py:
- h1 global discrimination (no grouping needed, h1 predicts digit1 from all 256)
- h4 within-(d1,d2,d3) group discrimination (h4 predicts conflict digit)

Both with No centering / Global centering / Local centering.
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
    """Same as verify_local_centering.py"""
    valid = [(idx, t) for idx, t in items_with_data if t.shape[0] >= 3]
    if len(valid) < 3:
        return None
    valid = valid[:max_items]

    intra_sims = []
    item_reps = []

    for idx, tensor in valid:
        vecs = tensor[:max_contexts, layer_idx, :] - center_vec
        vecs_n = F.normalize(vecs, dim=1)
        n = vecs.shape[0]
        if n >= 2:
            sim = torch.mm(vecs_n, vecs_n.t())
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            intra_sims.extend(sim[mask].tolist())
        item_reps.append(vecs_n)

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


def print_results(title, results_dict):
    print(f"\n  {title}\n")
    print(f"  {'Method':<20} {'Intra':>8} {'Inter':>8} {'Gap':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")
    for name, results in results_dict:
        if results:
            avg_intra = np.mean([r[0] for r in results])
            avg_inter = np.mean([r[1] for r in results])
            avg_gap = np.mean([r[2] for r in results])
            print(f"  {name:<20} {avg_intra:>8.4f} {avg_inter:>8.4f} {avg_gap:>8.4f}")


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
    digit123_groups = defaultdict(list)

    for idx_str, info in mapping.items():
        idx = int(idx_str)
        sem_id = info['semantic_id']
        digit1_groups[sem_id[0]].append(idx)
        digit123_groups[(sem_id[0], sem_id[1], sem_id[2])].append(idx)

    zero_vec = torch.zeros(128)

    # ============================================================
    # PART 1: h1 global discrimination
    # h1 predicts digit1 — no natural grouping, compare across ALL items
    # "Local centering" for h1 = global centering (since there's no parent group)
    # But we can also do per-digit1 local centering to see h1's ability
    # to distinguish items WITHIN the same digit1 group
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 1: h1 — global discrimination (all items)")
    print("=" * 70)

    # Compute global h1 mean
    all_h1 = []
    for idx, tensor in hs_dict.items():
        all_h1.append(tensor[0, 0, :])
    global_h1_mean = torch.stack(all_h1).mean(dim=0)

    # Sample items globally for global discrimination test
    random.seed(42)
    all_items_with_data = [(idx, hs_dict[idx]) for idx in hs_dict.keys()
                           if hs_dict[idx].shape[0] >= 3]
    sampled_global = random.sample(all_items_with_data, min(15, len(all_items_with_data)))

    results_h1_global = []
    for name, center in [("No centering", zero_vec),
                          ("Global centering", global_h1_mean)]:
        r = compute_gap(sampled_global, center, layer_idx=0)
        if r:
            results_h1_global.append((name, [r]))

    print_results("h1 global (across all items):", results_h1_global)

    # Also: h1 within-digit1 groups (local centering)
    print("\n" + "=" * 70)
    print("PART 1b: h1 — within-digit1 group discrimination")
    print("=" * 70)

    large_d1_groups = {}
    for d1, items in digit1_groups.items():
        items_with_data = [(idx, hs_dict[idx]) for idx in items
                           if idx in hs_dict and hs_dict[idx].shape[0] >= 3]
        if len(items_with_data) >= 10:
            large_d1_groups[d1] = items_with_data

    print(f"  digit1 groups with >= 10 qualified items: {len(large_d1_groups)}", flush=True)

    sampled_d1_keys = random.sample(list(large_d1_groups.keys()),
                                     min(20, len(large_d1_groups)))

    results_no = []
    results_gl = []
    results_lo = []

    for gi, d1 in enumerate(sampled_d1_keys):
        items_with_data = large_d1_groups[d1]
        if gi % 5 == 0:
            print(f"  Processing {gi+1}/{len(sampled_d1_keys)}...", flush=True)

        # Local mean for h1 within this digit1 group
        local_h1_vecs = [hs_dict[idx][:, 0, :].mean(dim=0) for idx, _ in items_with_data]
        local_h1_mean = torch.stack(local_h1_vecs).mean(dim=0)

        r = compute_gap(items_with_data, zero_vec, layer_idx=0)
        if r:
            results_no.append(r)
        r = compute_gap(items_with_data, global_h1_mean, layer_idx=0)
        if r:
            results_gl.append(r)
        r = compute_gap(items_with_data, local_h1_mean, layer_idx=0)
        if r:
            results_lo.append(r)

    print_results("h1 within-digit1 group (20 groups avg):", [
        ("No centering", results_no),
        ("Global centering", results_gl),
        ("Local centering", results_lo),
    ])

    # ============================================================
    # PART 2: h4 within-(d1,d2,d3) group discrimination
    # h4 predicts conflict digit — only matters when multiple items
    # share the same (d1,d2,d3) prefix
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 2: h4 — within-(d1,d2,d3) group discrimination")
    print("=" * 70)

    # Compute global h4 mean
    all_h4 = []
    for idx, tensor in hs_dict.items():
        all_h4.append(tensor[0, 3, :])
    global_h4_mean = torch.stack(all_h4).mean(dim=0)

    # Select (d1,d2,d3) groups with >= 3 items (conflict groups)
    large_d123_groups = {}
    for prefix, items in digit123_groups.items():
        items_with_data = [(idx, hs_dict[idx]) for idx in items
                           if idx in hs_dict and hs_dict[idx].shape[0] >= 3]
        if len(items_with_data) >= 3:
            large_d123_groups[prefix] = items_with_data

    print(f"  (d1,d2,d3) groups with >= 3 qualified items: {len(large_d123_groups)}", flush=True)

    if len(large_d123_groups) < 5:
        print("  Too few groups for h4 analysis, trying >= 2 items...")
        for prefix, items in digit123_groups.items():
            items_with_data = [(idx, hs_dict[idx]) for idx in items
                               if idx in hs_dict and hs_dict[idx].shape[0] >= 2]
            if len(items_with_data) >= 3:
                large_d123_groups[prefix] = items_with_data
        print(f"  (d1,d2,d3) groups with >= 3 items (relaxed): {len(large_d123_groups)}")

    if len(large_d123_groups) >= 5:
        sampled_d123_keys = random.sample(list(large_d123_groups.keys()),
                                           min(20, len(large_d123_groups)))

        results_no_h4 = []
        results_gl_h4 = []
        results_lo_h4 = []

        for gi, prefix in enumerate(sampled_d123_keys):
            items_with_data = large_d123_groups[prefix]
            if gi % 5 == 0:
                print(f"  Processing {gi+1}/{len(sampled_d123_keys)}...", flush=True)

            # Local mean for h4 within this (d1,d2,d3) group
            local_h4_vecs = [hs_dict[idx][:, 3, :].mean(dim=0) for idx, _ in items_with_data]
            local_h4_mean = torch.stack(local_h4_vecs).mean(dim=0)

            # Relax requirements for h4 since groups are small
            r = compute_gap(items_with_data, zero_vec, layer_idx=3, max_items=10, max_contexts=10)
            if r:
                results_no_h4.append(r)
            r = compute_gap(items_with_data, global_h4_mean, layer_idx=3, max_items=10, max_contexts=10)
            if r:
                results_gl_h4.append(r)
            r = compute_gap(items_with_data, local_h4_mean, layer_idx=3, max_items=10, max_contexts=10)
            if r:
                results_lo_h4.append(r)

        print_results("h4 within-(d1,d2,d3) group:", [
            ("No centering", results_no_h4),
            ("Global centering", results_gl_h4),
            ("Local centering", results_lo_h4),
        ])
    else:
        print("  Not enough (d1,d2,d3) conflict groups for meaningful analysis")

    # ============================================================
    # Also do h4 within-digit1 groups for completeness
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 2b: h4 — within-digit1 group discrimination")
    print("=" * 70)

    results_no_h4d1 = []
    results_gl_h4d1 = []
    results_lo_h4d1 = []

    for gi, d1 in enumerate(sampled_d1_keys):
        items_with_data = large_d1_groups[d1]
        if gi % 5 == 0:
            print(f"  Processing {gi+1}/{len(sampled_d1_keys)}...", flush=True)

        local_h4_vecs = [hs_dict[idx][:, 3, :].mean(dim=0) for idx, _ in items_with_data]
        local_h4_mean = torch.stack(local_h4_vecs).mean(dim=0)

        r = compute_gap(items_with_data, zero_vec, layer_idx=3)
        if r:
            results_no_h4d1.append(r)
        r = compute_gap(items_with_data, global_h4_mean, layer_idx=3)
        if r:
            results_gl_h4d1.append(r)
        r = compute_gap(items_with_data, local_h4_mean, layer_idx=3)
        if r:
            results_lo_h4d1.append(r)

    print_results("h4 within-digit1 group (20 groups avg):", [
        ("No centering", results_no_h4d1),
        ("Global centering", results_gl_h4d1),
        ("Local centering", results_lo_h4d1),
    ])


if __name__ == '__main__':
    main()
