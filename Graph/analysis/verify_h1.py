"""
Verify h1 hidden states by:
1. Checking if h1 through lm_head produces correct digit1 predictions
2. Comparing logits distributions across different items
3. Decomposing h1 similarity: is the high cosine sim due to a large shared component (bias/norm)?
"""

import os
import sys
import json
import random
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def main():
    # Load model
    sem_ids_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..',
        'downloaded_models', 'semantic_ids',
        'AmazonReviews2023-Musical_Instruments_sentence-t5-base_256,256,256,256.sem_ids'
    ))
    checkpoint_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..',
        'downloaded_models', 'TIGER-AmazonReviews2023-category_Musical_Instruments.pth'
    ))

    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=checkpoint_path,
        config_dict={'category': 'Musical_Instruments', 'custom_sem_ids_path': sem_ids_path},
    )

    model = pipeline.model
    model.eval()
    device = pipeline.config['device']
    model.to(device)

    # Get lm_head weight
    lm_head = model.t5.lm_head  # Linear(128, vocab_size)
    print(f"lm_head: {lm_head}")

    # Load hidden states
    hs_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), 'hidden_states', 'item_mapping.json')
    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        mapping = json.load(f)

    # Select 10 items with >= 10 contexts
    random.seed(42)
    candidates = [(idx, t) for idx, t in hs_dict.items() if t.shape[0] >= 10]
    selected = random.sample(candidates, 10)

    # ============================================================
    # 1. Check: does h1 through lm_head predict the correct digit1?
    # ============================================================
    print("\n" + "=" * 70)
    print("TEST 1: Does h1 through lm_head predict correct digit1?")
    print("=" * 70)

    for idx, tensor in selected:
        info = mapping[str(idx)]
        correct_digit1 = info['semantic_id'][0]  # token ID for digit1
        h1_vecs = tensor[:, 0, :].to(device)  # [n_contexts, 128]

        with torch.no_grad():
            logits = lm_head(h1_vecs)  # [n_contexts, vocab_size]
            preds = logits.argmax(dim=-1)  # [n_contexts]

        correct_count = (preds == correct_digit1).sum().item()
        total = preds.shape[0]

        # Also show the top-3 predicted tokens and their probs
        probs = F.softmax(logits, dim=-1)
        mean_probs = probs.mean(dim=0)  # average across contexts
        top3_probs, top3_ids = mean_probs.topk(3)

        print(f"\n  Item {idx} ({info['original_id']}), correct digit1 token={correct_digit1}:")
        print(f"    Accuracy: {correct_count}/{total} ({100*correct_count/total:.1f}%)")
        print(f"    Top-3 avg predictions: {list(zip(top3_ids.tolist(), [f'{p:.4f}' for p in top3_probs.tolist()]))}")

    # ============================================================
    # 2. Compare logits distributions across different items
    # ============================================================
    print("\n" + "=" * 70)
    print("TEST 2: How similar are digit1 logits distributions across items?")
    print("=" * 70)

    # Get mean h1 for each selected item, compute logits, then compare distributions
    mean_h1s = []
    mean_logits = []
    for idx, tensor in selected:
        h1_mean = tensor[:, 0, :].mean(dim=0).to(device)  # [128]
        mean_h1s.append(h1_mean)
        with torch.no_grad():
            logit = lm_head(h1_mean.unsqueeze(0))  # [1, vocab_size]
            mean_logits.append(logit.squeeze(0))

    logits_stack = torch.stack(mean_logits)  # [10, vocab_size]
    probs_stack = F.softmax(logits_stack, dim=-1)

    # Cosine similarity of logits
    logits_norm = F.normalize(logits_stack, dim=-1)
    logits_sim = torch.mm(logits_norm, logits_norm.t())
    n = len(selected)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    logits_sims = logits_sim[mask].cpu().numpy()
    print(f"\n  Cosine sim of LOGITS vectors across items:")
    print(f"    mean={logits_sims.mean():.4f}, std={logits_sims.std():.4f}, "
          f"min={logits_sims.min():.4f}, max={logits_sims.max():.4f}")

    # KL divergence between probability distributions
    kl_divs = []
    for i in range(n):
        for j in range(i + 1, n):
            kl = F.kl_div(probs_stack[i].log(), probs_stack[j], reduction='sum').item()
            kl_divs.append(kl)
    kl_arr = np.array(kl_divs)
    print(f"\n  KL divergence of prob distributions across items:")
    print(f"    mean={kl_arr.mean():.4f}, std={kl_arr.std():.4f}, "
          f"min={kl_arr.min():.4f}, max={kl_arr.max():.4f}")

    # ============================================================
    # 3. Analyze h1 vector structure: is there a dominant shared component?
    # ============================================================
    print("\n" + "=" * 70)
    print("TEST 3: h1 vector structure analysis")
    print("=" * 70)

    # Collect ALL h1 vectors (sample 1000 from different items)
    all_h1 = []
    all_item_ids = list(hs_dict.keys())
    random.shuffle(all_item_ids)
    for item_idx in all_item_ids[:500]:
        tensor = hs_dict[item_idx]
        # Take first context of each item
        all_h1.append(tensor[0, 0, :])
    all_h1 = torch.stack(all_h1)  # [500, 128]

    global_mean = all_h1.mean(dim=0)  # [128]
    centered = all_h1 - global_mean

    # Cosine sim before and after centering
    raw_norm = F.normalize(all_h1, dim=1)
    raw_sim = torch.mm(raw_norm, raw_norm.t())
    raw_upper = raw_sim[torch.triu(torch.ones(500, 500, dtype=torch.bool), diagonal=1)]

    centered_norm = F.normalize(centered, dim=1)
    centered_sim = torch.mm(centered_norm, centered_norm.t())
    centered_upper = centered_sim[torch.triu(torch.ones(500, 500, dtype=torch.bool), diagonal=1)]

    print(f"\n  Global mean norm: {global_mean.norm().item():.4f}")
    print(f"  Per-vector norm (avg): {all_h1.norm(dim=1).mean().item():.4f}")
    print(f"  Ratio (mean_norm / vec_norm): {global_mean.norm().item() / all_h1.norm(dim=1).mean().item():.4f}")

    print(f"\n  Cosine sim BEFORE centering (raw h1):")
    print(f"    mean={raw_upper.mean().item():.4f}, std={raw_upper.std().item():.4f}")

    print(f"\n  Cosine sim AFTER centering (h1 - global_mean):")
    print(f"    mean={centered_upper.mean().item():.4f}, std={centered_upper.std().item():.4f}")

    # Also do this for h2, h3 for comparison
    for layer, name in [(1, 'h2'), (2, 'h3'), (3, 'h4')]:
        vecs = []
        for item_idx in all_item_ids[:500]:
            tensor = hs_dict[item_idx]
            vecs.append(tensor[0, layer, :])
        vecs = torch.stack(vecs)
        g_mean = vecs.mean(dim=0)
        centered_v = vecs - g_mean

        raw_n = F.normalize(vecs, dim=1)
        raw_s = torch.mm(raw_n, raw_n.t())
        raw_u = raw_s[torch.triu(torch.ones(500, 500, dtype=torch.bool), diagonal=1)]

        cen_n = F.normalize(centered_v, dim=1)
        cen_s = torch.mm(cen_n, cen_n.t())
        cen_u = cen_s[torch.triu(torch.ones(500, 500, dtype=torch.bool), diagonal=1)]

        print(f"\n  {name}: mean_norm={g_mean.norm().item():.4f}, "
              f"vec_norm={vecs.norm(dim=1).mean().item():.4f}, "
              f"ratio={g_mean.norm().item() / vecs.norm(dim=1).mean().item():.4f}")
        print(f"    Raw cosine sim: mean={raw_u.mean().item():.4f}")
        print(f"    Centered cosine sim: mean={cen_u.mean().item():.4f}")


if __name__ == '__main__':
    main()
