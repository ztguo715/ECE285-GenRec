"""
Lightweight evaluation script for ConditionalProjector.
Loads pre-extracted hidden states instead of re-running T5 forward.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from projector.train_conditional_projector import ConditionalProjector


def load_coarse_recall_data():
    """Load pre-computed coarse recall results (digit1 predictions)."""
    recall_path = os.path.join(os.path.dirname(__file__), '..', 'recall', 'coarse_recall_val.pt')
    if not os.path.exists(recall_path):
        raise FileNotFoundError(
            f"Coarse recall data not found at {recall_path}.\n"
            f"Please run: python Graph/recall/coarse_recall.py first"
        )
    
    data = torch.load(recall_path, map_location='cpu', weights_only=False)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='TIGER checkpoint (for T5 embeddings)')
    parser.add_argument('--projector_path', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    # Load coarse recall data
    print("Loading coarse recall data...", flush=True)
    recall_data = load_coarse_recall_data()
    h1_all = recall_data['h1_all']  # [N, 128]
    top_k_digit1 = recall_data['top_k_digit1'][:, :args.top_k]  # [N, K]
    top_k_log_probs = recall_data['top_k_log_probs'][:, :args.top_k]  # [N, K]
    gt_item_idx = recall_data['gt_item_idx']  # [N]
    gt_digit1 = recall_data['gt_digit1']  # [N]
    
    N = h1_all.shape[0]
    if args.test:
        N = min(N, 1000)
        h1_all = h1_all[:N]
        top_k_digit1 = top_k_digit1[:N]
        top_k_log_probs = top_k_log_probs[:N]
        gt_item_idx = gt_item_idx[:N]
        gt_digit1 = gt_digit1[:N]
    
    print(f"  {N} samples", flush=True)
    
    # Load projector
    print("Loading ConditionalProjector...", flush=True)
    ckpt_full = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    embedding_weight = ckpt_full['t5.shared.weight']
    del ckpt_full
    
    proj_ckpt = torch.load(args.projector_path, map_location='cpu', weights_only=False)
    proj_args = proj_ckpt.get('args', {})
    
    projector = ConditionalProjector(
        embedding_weight=embedding_weight,
        h1_dim=128, embed_dim=128,
        hidden_dim=proj_args.get('hidden_dim', 512),
        output_dim=128, dropout=0.0
    ).to(device)
    projector.load_state_dict(proj_ckpt['model_state_dict'])
    projector.eval()
    
    print(f"  Epoch {proj_ckpt.get('epoch', '?')}, "
          f"val_cos_sim={proj_ckpt.get('val_cos_sim', '?'):.4f}", flush=True)
    
    # Load flat index
    flat_index_path = os.path.join(os.path.dirname(args.projector_path), 'flat_index.pt')
    print(f"Loading flat index...", flush=True)
    index_data = torch.load(flat_index_path, map_location='cpu', weights_only=False)
    item_v = index_data['item_v']  # {item_idx: [128]}
    item_digit1_map = index_data['item_digit1']  # {item_idx: d1}
    
    # Build digit1 → items mapping
    digit1_to_items = defaultdict(list)
    digit1_to_vecs_list = defaultdict(list)
    for idx, d1 in item_digit1_map.items():
        digit1_to_items[d1].append(idx)
        digit1_to_vecs_list[d1].append(item_v[idx])
    
    digit1_to_vecs = {}
    for d1, vecs in digit1_to_vecs_list.items():
        digit1_to_vecs[d1] = torch.stack(vecs)
    
    total_items = sum(len(items) for items in digit1_to_items.values())
    print(f"  {len(digit1_to_items)} groups, {total_items} items", flush=True)
    
    # Evaluate
    print(f"\nEvaluating {N} samples, alpha={args.alpha}, top_k={args.top_k}...", flush=True)
    
    test_ns = [1, 5, 10, 20, 50]
    recall_at_ns = defaultdict(int)
    digit1_hits = 0
    valid_samples = 0
    
    batch_size = 256
    with torch.no_grad():
        for start_idx in tqdm(range(0, N, batch_size), desc="Evaluating"):
            end_idx = min(start_idx + batch_size, N)
            batch_h1 = h1_all[start_idx:end_idx].to(device)
            batch_d1 = top_k_digit1[start_idx:end_idx]
            batch_lp = top_k_log_probs[start_idx:end_idx]
            batch_gt_item = gt_item_idx[start_idx:end_idx]
            batch_gt_d1 = gt_digit1[start_idx:end_idx]
            
            B = batch_h1.shape[0]
            
            for b in range(B):
                gt_item = batch_gt_item[b].item()
                if gt_item < 0:  # invalid sample
                    continue
                
                # Digit1 recall
                d1_hit = (batch_d1[b] == batch_gt_d1[b]).any().item()
                digit1_hits += d1_hit
                
                # Hybrid scoring
                all_scores = []
                for k in range(args.top_k):
                    d1 = batch_d1[b, k].item()
                    lp = batch_lp[b, k].item()
                    
                    if d1 not in digit1_to_items:
                        continue
                    
                    items = digit1_to_items[d1]
                    v_mat = digit1_to_vecs[d1].to(device)
                    v_mat_n = F.normalize(v_mat, dim=1)
                    
                    # ConditionalProjector: different h3_pred for each d1
                    d1_tensor = torch.tensor([d1], device=device)
                    h3_pred = projector(batch_h1[b:b+1], d1_tensor)
                    h3_pred_n = F.normalize(h3_pred, dim=1)
                    
                    cos_sims = torch.mm(h3_pred_n, v_mat_n.t()).squeeze(0)
                    
                    for i, item_idx in enumerate(items):
                        score = args.alpha * lp + (1 - args.alpha) * cos_sims[i].item()
                        all_scores.append((item_idx, score))
                
                all_scores.sort(key=lambda x: x[1], reverse=True)
                
                for n in test_ns:
                    top_items = [s[0] for s in all_scores[:n]]
                    if gt_item in top_items:
                        recall_at_ns[n] += 1
                
                valid_samples += 1
    
    print(f"\nResults ({valid_samples} valid samples):")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/valid_samples:.4f}")
    print(f"\n  End-to-end Recall:")
    print(f"  {'N':>6} {'Recall@N':>10} {'Hits':>8}")
    print(f"  {'-'*6} {'-'*10} {'-'*8}")
    for n in test_ns:
        recall = recall_at_ns[n] / valid_samples
        print(f"  {n:>6} {recall:>10.4f} {recall_at_ns[n]:>8}")


if __name__ == '__main__':
    main()
