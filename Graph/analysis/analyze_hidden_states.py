"""
Analyze hidden state similarity within and across items.

Hypothesis: hidden states predicting the same item should be similar,
while hidden states for different items should be dissimilar.

For 10 randomly selected items (with sufficient contexts):
  - Intra-item similarity: cosine similarity between all pairs of contexts for the same item
  - Inter-item similarity: cosine similarity between contexts of different items

Reports per-layer (h1, h2, h3, h4) statistics.
"""

import os
import sys
import random
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def load_data(hs_path, mapping_path):
    import json
    print("Loading hidden states...")
    hs = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        mapping = json.load(f)
    return hs, mapping


def cosine_sim_matrix(vecs):
    """Compute pairwise cosine similarity for a set of vectors. vecs: [N, D]"""
    vecs_norm = F.normalize(vecs, dim=1)
    return torch.mm(vecs_norm, vecs_norm.t())


def analyze():
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')

    hs_dict, mapping = load_data(hs_path, mapping_path)

    # Filter items with at least 10 contexts for meaningful intra-item analysis
    candidates = [(idx, tensor) for idx, tensor in hs_dict.items() if tensor.shape[0] >= 10]
    print(f"Items with >= 10 contexts: {len(candidates)}")
    print(f"Total items: {len(hs_dict)}")

    # Randomly select 10 items
    random.seed(42)
    selected = random.sample(candidates, min(10, len(candidates)))
    selected_indices = [idx for idx, _ in selected]

    print(f"\nSelected 10 items for analysis:")
    for idx, tensor in selected:
        info = mapping.get(str(idx), {})
        print(f"  Item {idx}: original_id={info.get('original_id', '?')}, "
              f"n_contexts={tensor.shape[0]}, shape={tuple(tensor.shape)}")

    layer_names = ['h1 (digit1)', 'h2 (digit2)', 'h3 (digit3)', 'h4 (digit4)']

    # ============================================================
    # 1. Intra-item similarity (same item, different contexts)
    # ============================================================
    print("\n" + "=" * 70)
    print("INTRA-ITEM SIMILARITY (same item, different user contexts)")
    print("=" * 70)

    intra_sims_per_layer = {l: [] for l in range(4)}

    for idx, tensor in selected:
        # tensor: [n_contexts, 4, 128]
        info = mapping.get(str(idx), {})
        n = tensor.shape[0]
        print(f"\n  Item {idx} ({info.get('original_id', '?')}), {n} contexts:")

        for layer in range(4):
            vecs = tensor[:, layer, :]  # [n_contexts, 128]
            sim_mat = cosine_sim_matrix(vecs)  # [n, n]
            # Extract upper triangle (exclude diagonal)
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            pairwise_sims = sim_mat[mask]
            mean_sim = pairwise_sims.mean().item()
            std_sim = pairwise_sims.std().item()
            min_sim = pairwise_sims.min().item()
            max_sim = pairwise_sims.max().item()
            intra_sims_per_layer[layer].extend(pairwise_sims.tolist())
            print(f"    {layer_names[layer]}: mean={mean_sim:.4f}, std={std_sim:.4f}, "
                  f"min={min_sim:.4f}, max={max_sim:.4f}")

    print("\n  --- INTRA-ITEM SUMMARY (across all 10 items) ---")
    for layer in range(4):
        sims = intra_sims_per_layer[layer]
        arr = np.array(sims)
        print(f"    {layer_names[layer]}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
              f"median={np.median(arr):.4f}, min={arr.min():.4f}, max={arr.max():.4f}")

    # ============================================================
    # 2. Inter-item similarity (different items)
    # ============================================================
    print("\n" + "=" * 70)
    print("INTER-ITEM SIMILARITY (different items)")
    print("=" * 70)

    # For each layer, collect one representative vector per item (mean of all contexts)
    # Then compute pairwise similarity across items
    inter_sims_per_layer = {}
    for layer in range(4):
        # Use mean hidden state as representative for each item
        reps = []
        for idx, tensor in selected:
            mean_vec = tensor[:, layer, :].mean(dim=0)  # [128]
            reps.append(mean_vec)
        reps = torch.stack(reps)  # [10, 128]
        sim_mat = cosine_sim_matrix(reps)  # [10, 10]
        n = len(selected)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        pairwise_sims = sim_mat[mask]
        inter_sims_per_layer[layer] = pairwise_sims

        arr = pairwise_sims.numpy()
        print(f"  {layer_names[layer]}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")

    # ============================================================
    # 3. Also compute inter-item using random individual contexts (not just means)
    # ============================================================
    print("\n" + "=" * 70)
    print("INTER-ITEM SIMILARITY (random individual contexts, not means)")
    print("=" * 70)

    for layer in range(4):
        all_cross_sims = []
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                _, tensor_i = selected[i]
                _, tensor_j = selected[j]
                # Sample up to 20 random contexts from each
                n_sample = min(20, tensor_i.shape[0], tensor_j.shape[0])
                vecs_i = tensor_i[torch.randperm(tensor_i.shape[0])[:n_sample], layer, :]
                vecs_j = tensor_j[torch.randperm(tensor_j.shape[0])[:n_sample], layer, :]
                # Cross similarity: each vec in i vs each vec in j
                vecs_i_norm = F.normalize(vecs_i, dim=1)
                vecs_j_norm = F.normalize(vecs_j, dim=1)
                cross_sim = torch.mm(vecs_i_norm, vecs_j_norm.t())
                all_cross_sims.extend(cross_sim.flatten().tolist())

        arr = np.array(all_cross_sims)
        print(f"  {layer_names[layer]}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")

    # ============================================================
    # 4. Summary comparison
    # ============================================================
    print("\n" + "=" * 70)
    print("COMPARISON: Intra-item vs Inter-item (mean cosine similarity)")
    print("=" * 70)
    print(f"  {'Layer':<15} {'Intra (same item)':<22} {'Inter (diff items)':<22} {'Gap':<10}")
    print(f"  {'-'*15} {'-'*22} {'-'*22} {'-'*10}")
    for layer in range(4):
        intra_mean = np.mean(intra_sims_per_layer[layer])
        inter_mean = inter_sims_per_layer[layer].numpy().mean()
        gap = intra_mean - inter_mean
        print(f"  {layer_names[layer]:<15} {intra_mean:<22.4f} {inter_mean:<22.4f} {gap:<10.4f}")


if __name__ == '__main__':
    analyze()
