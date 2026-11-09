"""
Deeper analysis based on discussion:

1. h1 digit1 recall@K (beam search style): top-50 predictions contain ground truth digit1?
   This is equivalent to real inference step 1, since h1 has NO teacher forcing influence.

2. h4 conflict digit distribution: most items decode to conflict_digit=1?

3. Centered hidden states: where is the "center"?
   - Is it stable across different user histories?
   - Can we compute it from a held-out set and use it for the test set?
   - How does centering affect intra-item vs inter-item similarity gap?
"""

import os
import sys
import json
import random
import torch
import torch.nn.functional as F
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def main():
    # Load hidden states and mapping
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', 'downloaded_models', 'semantic_ids',
        'AmazonReviews2023-Musical_Instruments_sentence-t5-base_256,256,256,256.sem_ids'
    )

    print("Loading data...")
    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        mapping = json.load(f)
    with open(os.path.abspath(sem_ids_path)) as f:
        raw_sem_ids = json.load(f)

    # ============================================================
    # PART 1: h1 digit1 Recall@K (simulating beam search step 1)
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 1: h1 Recall@K for digit1 (beam search step 1 simulation)")
    print("=" * 70)

    # Load model for lm_head
    from genrec.pipeline import Pipeline
    checkpoint_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..',
        'downloaded_models', 'TIGER-AmazonReviews2023-category_Musical_Instruments.pth'
    ))
    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=checkpoint_path,
        config_dict={'category': 'Musical_Instruments', 'custom_sem_ids_path': os.path.abspath(sem_ids_path)},
    )
    model = pipeline.model
    model.eval()
    device = pipeline.config['device']
    model.to(device)
    lm_head = model.t5.lm_head

    # For ALL items with hidden states, check recall@K for digit1
    beam_sizes = [10, 50, 100, 256]
    recall_counts = {k: 0 for k in beam_sizes}
    total_samples = 0
    total_items = 0

    for item_idx_str, info in mapping.items():
        item_idx = int(item_idx_str)
        if item_idx not in hs_dict:
            continue
        tensor = hs_dict[item_idx]
        correct_digit1 = info['semantic_id'][0]
        n_contexts = tensor.shape[0]

        h1_vecs = tensor[:, 0, :].to(device)  # [n_contexts, 128]
        with torch.no_grad():
            logits = lm_head(h1_vecs)  # [n_contexts, vocab_size]

        for k in beam_sizes:
            topk_preds = logits.topk(k, dim=-1).indices  # [n_contexts, k]
            hits = (topk_preds == correct_digit1).any(dim=-1)  # [n_contexts]
            recall_counts[k] += hits.sum().item()

        total_samples += n_contexts
        total_items += 1

    print(f"\n  Total items: {total_items}, Total samples: {total_samples}")
    for k in beam_sizes:
        recall = recall_counts[k] / total_samples
        print(f"  Recall@{k:<3d} for digit1: {recall:.4f} ({recall_counts[k]}/{total_samples})")

    # Also check: for each sample, what rank is the correct digit1?
    print("\n  Rank distribution of correct digit1 (sampled 5000 samples):")
    all_ranks = []
    sample_count = 0
    for item_idx_str, info in mapping.items():
        item_idx = int(item_idx_str)
        if item_idx not in hs_dict:
            continue
        tensor = hs_dict[item_idx]
        correct_digit1 = info['semantic_id'][0]
        h1_vecs = tensor[:, 0, :].to(device)
        with torch.no_grad():
            logits = lm_head(h1_vecs)
            sorted_indices = logits.argsort(dim=-1, descending=True)
            for i in range(h1_vecs.shape[0]):
                rank = (sorted_indices[i] == correct_digit1).nonzero(as_tuple=True)[0].item() + 1
                all_ranks.append(rank)
                sample_count += 1
                if sample_count >= 5000:
                    break
        if sample_count >= 5000:
            break

    ranks = np.array(all_ranks)
    print(f"    Mean rank: {ranks.mean():.1f}")
    print(f"    Median rank: {np.median(ranks):.1f}")
    print(f"    Top-1 hit: {(ranks == 1).mean():.4f}")
    print(f"    Top-10 hit: {(ranks <= 10).mean():.4f}")
    print(f"    Top-50 hit: {(ranks <= 50).mean():.4f}")

    # ============================================================
    # PART 2: h4 conflict digit distribution
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 2: Conflict digit (4th digit) distribution")
    print("=" * 70)

    # From raw semantic IDs, count conflict digit values
    conflict_counter = Counter()
    for item_str, sem_id in raw_sem_ids.items():
        conflict_digit = sem_id[3]  # 4th digit (1-based conflict resolution)
        conflict_counter[conflict_digit] += 1

    total_items_sem = len(raw_sem_ids)
    print(f"\n  Total items: {total_items_sem}")
    for digit_val, count in conflict_counter.most_common(10):
        print(f"    conflict_digit={digit_val}: {count} items ({100*count/total_items_sem:.1f}%)")

    # Verify: items with same first 3 digits but different conflict digit
    from collections import defaultdict
    prefix_groups = defaultdict(list)
    for item_str, sem_id in raw_sem_ids.items():
        prefix = tuple(sem_id[:3])
        prefix_groups[prefix].append((item_str, sem_id[3]))

    multi_groups = {k: v for k, v in prefix_groups.items() if len(v) > 1}
    print(f"\n  Unique 3-digit prefixes: {len(prefix_groups)}")
    print(f"  Prefixes with >1 item (conflicts): {len(multi_groups)}")
    conflict_sizes = [len(v) for v in multi_groups.values()]
    if conflict_sizes:
        print(f"  Conflict group sizes: max={max(conflict_sizes)}, avg={np.mean(conflict_sizes):.1f}")

    # ============================================================
    # PART 3: Centered hidden states analysis
    # ============================================================
    print("\n" + "=" * 70)
    print("PART 3: Centered hidden states - stability and effectiveness")
    print("=" * 70)

    # Collect ALL h vectors for each layer
    for layer in range(4):
        layer_name = f"h{layer+1}"

        # Split items into two halves to check mean stability
        all_item_indices = sorted(hs_dict.keys())
        random.seed(42)
        random.shuffle(all_item_indices)
        half = len(all_item_indices) // 2
        set_a = all_item_indices[:half]
        set_b = all_item_indices[half:]

        # Collect vectors from each half (one random context per item)
        vecs_a, vecs_b = [], []
        for idx in set_a:
            t = hs_dict[idx]
            vecs_a.append(t[random.randint(0, t.shape[0]-1), layer, :])
        for idx in set_b:
            t = hs_dict[idx]
            vecs_b.append(t[random.randint(0, t.shape[0]-1), layer, :])

        vecs_a = torch.stack(vecs_a)  # [~12k, 128]
        vecs_b = torch.stack(vecs_b)

        mean_a = vecs_a.mean(dim=0)
        mean_b = vecs_b.mean(dim=0)
        mean_all = torch.cat([vecs_a, vecs_b]).mean(dim=0)

        # How similar are the two half-means?
        cos_ab = F.cosine_similarity(mean_a.unsqueeze(0), mean_b.unsqueeze(0)).item()

        # L2 distance between means relative to mean norm
        l2_diff = (mean_a - mean_b).norm().item()
        mean_norm = mean_all.norm().item()

        print(f"\n  {layer_name}:")
        print(f"    Mean stability: cos(mean_A, mean_B) = {cos_ab:.6f}")
        print(f"    L2(mean_A - mean_B) = {l2_diff:.4f}, mean_norm = {mean_norm:.4f}, "
              f"relative_diff = {l2_diff/mean_norm:.4f}")

        # Centered intra vs inter similarity (sample 10 items with >= 10 contexts)
        candidates = [(idx, hs_dict[idx]) for idx in all_item_indices if hs_dict[idx].shape[0] >= 10]
        random.seed(42)
        sampled = random.sample(candidates, min(10, len(candidates)))

        # Intra-item centered similarity
        intra_sims = []
        for idx, tensor in sampled:
            vecs = tensor[:, layer, :] - mean_all  # center
            vecs_norm = F.normalize(vecs, dim=1)
            sim_mat = torch.mm(vecs_norm, vecs_norm.t())
            n = vecs.shape[0]
            mask_tri = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            intra_sims.extend(sim_mat[mask_tri].tolist())

        # Inter-item centered similarity
        inter_sims = []
        for i in range(len(sampled)):
            for j in range(i+1, len(sampled)):
                _, ti = sampled[i]
                _, tj = sampled[j]
                vi = ti[:min(20, ti.shape[0]), layer, :] - mean_all
                vj = tj[:min(20, tj.shape[0]), layer, :] - mean_all
                vi_n = F.normalize(vi, dim=1)
                vj_n = F.normalize(vj, dim=1)
                cross = torch.mm(vi_n, vj_n.t())
                inter_sims.extend(cross.flatten().tolist())

        intra_arr = np.array(intra_sims)
        inter_arr = np.array(inter_sims)
        gap = intra_arr.mean() - inter_arr.mean()
        print(f"    Centered intra-item sim: mean={intra_arr.mean():.4f}")
        print(f"    Centered inter-item sim: mean={inter_arr.mean():.4f}")
        print(f"    Gap (intra - inter): {gap:.4f}")


if __name__ == '__main__':
    main()
