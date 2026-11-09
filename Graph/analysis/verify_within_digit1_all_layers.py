"""
Unified experiment: ALL layers (h1, h2, h3, h4) within-digit1 group discrimination.

For Broad-Beam Residual Ranking, inference only knows digit1.
So V_item = C_layer - μ_d1 for all layers, where μ_d1 is the per-digit1 group mean.

This gives us the answer to: which layer's residual (after removing digit1 group mean)
best distinguishes individual items within the same digit1 pool of ~96 items?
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


def main():
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')

    print("Loading data...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu')
    print(f"  Loaded {len(hs_dict)} items", flush=True)
    with open(mapping_path) as f:
        mapping = json.load(f)

    # Group items by digit1
    digit1_groups = defaultdict(list)
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        sem_id = info['semantic_id']
        digit1_groups[sem_id[0]].append(idx)

    # Select digit1 groups with >= 10 qualified items
    large_d1_groups = {}
    for d1, items in digit1_groups.items():
        items_with_data = [(idx, hs_dict[idx]) for idx in items
                           if idx in hs_dict and hs_dict[idx].shape[0] >= 3]
        if len(items_with_data) >= 10:
            large_d1_groups[d1] = items_with_data

    print(f"  digit1 groups with >= 10 qualified items: {len(large_d1_groups)}", flush=True)

    random.seed(42)
    sampled_d1_keys = random.sample(list(large_d1_groups.keys()),
                                     min(20, len(large_d1_groups)))

    zero_vec = torch.zeros(128)

    # Compute global means for each layer
    global_means = []
    for layer in range(4):
        vecs = [hs_dict[idx][0, layer, :] for idx in hs_dict.keys()]
        global_means.append(torch.stack(vecs).mean(dim=0))

    layer_names = ['h1', 'h2', 'h3', 'h4']

    # For each layer, compute within-digit1 gap with 3 centering methods
    print("\n" + "=" * 70)
    print("All layers: within-digit1 group discrimination")
    print("V_item = h_layer - μ_d1  (per-digit1 group mean)")
    print("=" * 70)

    for layer in range(4):
        print(f"\n  --- {layer_names[layer]} within-digit1 ---", flush=True)

        results_no = []
        results_gl = []
        results_lo = []

        for gi, d1 in enumerate(sampled_d1_keys):
            items_with_data = large_d1_groups[d1]

            # Local mean: per-digit1 group mean for this layer
            local_vecs = [hs_dict[idx][:, layer, :].mean(dim=0) for idx, _ in items_with_data]
            local_mean = torch.stack(local_vecs).mean(dim=0)

            r = compute_gap(items_with_data, zero_vec, layer_idx=layer)
            if r:
                results_no.append(r)
            r = compute_gap(items_with_data, global_means[layer], layer_idx=layer)
            if r:
                results_gl.append(r)
            r = compute_gap(items_with_data, local_mean, layer_idx=layer)
            if r:
                results_lo.append(r)

        print(f"\n  {'Method':<20} {'Intra':>8} {'Inter':>8} {'Gap':>8}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")
        for name, results in [("No centering", results_no),
                               ("Global centering", results_gl),
                               ("Local centering", results_lo)]:
            if results:
                avg_intra = np.mean([r[0] for r in results])
                avg_inter = np.mean([r[1] for r in results])
                avg_gap = np.mean([r[2] for r in results])
                print(f"  {name:<20} {avg_intra:>8.4f} {avg_inter:>8.4f} {avg_gap:>8.4f}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY: Local centering gap (within-digit1, μ_d1 subtracted)")
    print("=" * 70)
    print(f"\n  This answers: if we only know digit1 and subtract its group mean,")
    print(f"  which layer best distinguishes the ~96 items in that group?\n")

    # Re-run just local centering to collect for summary
    # (already computed above, just reprint)


if __name__ == '__main__':
    main()
