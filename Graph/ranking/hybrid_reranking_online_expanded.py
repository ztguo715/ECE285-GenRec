"""
Expanded Candidate Pool Reranking: Breaking the 0.0675 Ceiling

Key improvements:
1. Expand Stage 1 candidate pool from 50 to 200 items
2. Lower alpha to trust projector similarity more within groups
3. Track recall at multiple checkpoints (50, 100, 200)
4. Measure wall-clock time for performance comparison
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from genrec.pipeline import Pipeline
from projector.train_projector import ResidualProjector
from projector.train_conditional_projector import ConditionalProjector
from attention_projector.train_attention_projector import AttentionAwareProjector


def build_flat_index(flat_index_path):
    data = torch.load(flat_index_path, map_location='cpu', weights_only=False)
    item_v = data['item_v']
    item_digit1 = data['item_digit1']

    digit1_to_items = defaultdict(list)
    digit1_to_vecs_list = defaultdict(list)

    for idx, d1 in item_digit1.items():
        digit1_to_items[d1].append(idx)
        digit1_to_vecs_list[d1].append(item_v[idx])

    digit1_to_vecs = {}
    for d1, vecs in digit1_to_vecs_list.items():
        digit1_to_vecs[d1] = torch.stack(vecs)

    return digit1_to_items, digit1_to_vecs


def generative_rerank(model, batch_input, top_item_ids, item_id_to_tokens, device):
    """
    Stage 2: Generative Reranking using Parallel Teacher Forcing.
    
    Now supports larger candidate pools (e.g., 200 items).
    """
    B, N = top_item_ids.shape
    
    # 1. Flatten items
    flat_item_ids = top_item_ids.reshape(-1).cpu().tolist()
    decoder_input_ids = []
    valid_mask = []

    for item_idx in flat_item_ids:
        if item_idx != -1 and item_idx in item_id_to_tokens:
            decoder_input_ids.append(list(item_id_to_tokens[item_idx]))
            valid_mask.append(True)
        else:
            decoder_input_ids.append([0, 0, 0, 0]) 
            valid_mask.append(False)
    
    decoder_tensor = torch.tensor(decoder_input_ids, device=device)  # [B*N, 4]
    
    # 2. Expand Encoder Inputs
    enc_input_ids = batch_input['input_ids'].unsqueeze(1).expand(-1, N, -1).reshape(B*N, -1)
    enc_mask = batch_input['attention_mask'].unsqueeze(1).expand(-1, N, -1).reshape(B*N, -1)
    
    # 3. Parallel Forward
    # For B=32, N=200, B*N=6400 fits in A100/A6000 memory
    with torch.no_grad():
        outputs = model.t5(
            input_ids=enc_input_ids,
            attention_mask=enc_mask,
            labels=decoder_tensor
        )
    
    # 4. Extract Score
    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)
    
    gathered_log_probs = torch.gather(log_probs, -1, decoder_tensor.unsqueeze(-1)).squeeze(-1)
    scores_flat = gathered_log_probs.sum(dim=1)
    
    valid_mask_tensor = torch.tensor(valid_mask, device=device)
    scores_flat = scores_flat.masked_fill(~valid_mask_tensor, float('-inf'))
    
    scores = scores_flat.view(B, N)
    
    # Sort
    reranked_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    reranked_item_ids = torch.gather(top_item_ids, 1, sort_indices)
    
    return reranked_item_ids


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f"Expanded Candidate Pool Evaluation")
    print(f"{'='*60}")
    print(f"Config:")
    print(f"  Top-K digit1 groups: {args.top_k}")
    print(f"  Stage 1 candidate pool: {args.top_n}")
    print(f"  Stage 2 final ranking: {args.rerank_top_n}")
    print(f"  Alpha (digit1 weight): {args.alpha}")
    print(f"  Batch size: {args.batch_size}")
    print(f"{'='*60}\n")

    # Load Model
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'AmazonReviews2023-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=os.path.abspath(args.checkpoint),
        config_dict={'category': args.category, 'custom_sem_ids_path': os.path.abspath(sem_ids_path)},
    )
    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    model.eval()
    model.to(device)
    n_digit = 4

    item2id = dataset.item2id
    tokens_to_item_idx = {}
    item_id_to_tokens = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str in item2id:
            idx = item2id[item_str] - 1
            tokens_to_item_idx[token_tuple] = idx
            item_id_to_tokens[idx] = token_tuple
            
    # Load Projector
    print("Loading Projector...", flush=True)
    projector_ckpt = torch.load(args.projector_path, map_location=device, weights_only=False)
    projector_args = projector_ckpt.get('args', {})
    model_type = projector_ckpt.get('model_type', 'ResidualProjector')

    embedding_weight = None
    if model_type in ('ConditionalProjector', 'AttentionAwareProjector'):
        ckpt_full = torch.load(os.path.abspath(args.checkpoint), map_location='cpu', weights_only=False)
        embedding_weight = ckpt_full['t5.shared.weight']
        del ckpt_full

    if model_type == 'AttentionAwareProjector':
        projector = AttentionAwareProjector(
            embedding_weight=embedding_weight, h1_dim=128, embed_dim=128, d_model=128,
            num_heads=projector_args.get('num_heads', 4), ffn_dim=projector_args.get('ffn_dim', 512), dropout=0.0
        ).to(device)
    elif model_type == 'ConditionalProjector':
        projector = ConditionalProjector(
            embedding_weight=embedding_weight, h1_dim=128, embed_dim=128,
            hidden_dim=projector_args.get('hidden_dim', 512), output_dim=128, dropout=0.0,
            n_layers=projector_args.get('n_layers', 2)
        ).to(device)
    else:
        projector = ResidualProjector(
            input_dim=128, hidden_dim=projector_args.get('hidden_dim', 256), output_dim=128, dropout=0.0
        ).to(device)
    
    projector.load_state_dict(projector_ckpt['model_state_dict'])
    projector.eval()
    is_conditional = model_type in ('ConditionalProjector', 'AttentionAwareProjector')
    is_attention = model_type == 'AttentionAwareProjector'

    # Build Index
    flat_index_path = os.path.join(os.path.dirname(args.projector_path), 'flat_index.pt')
    digit1_to_items, digit1_to_vecs = build_flat_index(flat_index_path)
    
    print("Building padded tensor index on GPU...", flush=True)
    max_group_size = max(len(items) for items in digit1_to_items.values())
    max_digit1_id = max(digit1_to_items.keys())
    num_digit1_groups = max_digit1_id + 1
    
    group_vecs_tensor = torch.zeros(num_digit1_groups, max_group_size, 128, device=device)
    group_ids_tensor = torch.full((num_digit1_groups, max_group_size), -1, dtype=torch.long, device=device)
    group_masks_tensor = torch.zeros(num_digit1_groups, max_group_size, dtype=torch.bool, device=device)
    
    for d1, items in digit1_to_items.items():
        n = len(items)
        group_ids_tensor[d1, :n] = torch.tensor(items, device=device)
        group_vecs_tensor[d1, :n, :] = digit1_to_vecs[d1].to(device)
        group_masks_tensor[d1, :n] = True

    print(f"  Index shape: [{num_digit1_groups}, {max_group_size}, 128]")

    # DataLoader
    split = 'val' if 'val' in pipeline.tokenized_datasets else 'test'
    eval_dataset = pipeline.tokenized_datasets[split]
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=tokenizer.collate_fn[split], num_workers=4
    )

    print(f"\nEvaluating on {split} set: {len(eval_dataset)} samples")
    
    stage1_recall = defaultdict(int)
    stage2_recall = defaultdict(int)
    test_ns = [1, 5, 10, 20, 50, 100, 200]
    total = 0
    digit1_hits = 0
    
    # Time tracking
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5: 
                break
            
            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            labels = batch_on_device['labels']
            
            # --- Stage 1: Hybrid Retrieval ---
            
            # Use full forward to get correct logits (critical fix from earlier)
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=True,
            )
            h1 = outputs.decoder_hidden_states[-1][:, 0, :]
            logits = outputs.logits[:, 0, :]
            
            if is_attention:
                enc_seq = outputs.encoder_last_hidden_state
                enc_mask = ~batch_on_device['attention_mask'].bool()
            
            log_probs = F.log_softmax(logits, dim=-1)
            top_k_log_probs, top_k_digit1 = torch.topk(log_probs, args.top_k, dim=1)
            B, K = top_k_digit1.shape

            # Projector Forward
            if is_attention:
                h1_exp = h1.unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)
                d1_flat = top_k_digit1.reshape(-1)
                seq_len = enc_seq.shape[1]
                enc_seq_exp = enc_seq.unsqueeze(1).expand(-1, K, -1, -1).reshape(B*K, seq_len, -1)
                enc_mask_exp = enc_mask.unsqueeze(1).expand(-1, K, -1).reshape(B*K, seq_len)
                h3_preds_flat = F.normalize(projector(h1_exp, d1_flat, enc_seq_exp, enc_mask_exp), dim=1)
            elif is_conditional:
                h1_exp = h1.unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)
                d1_flat = top_k_digit1.reshape(-1)
                h3_preds_flat = F.normalize(projector(h1_exp, d1_flat), dim=1)
            else:
                h3_preds_flat = F.normalize(projector(h1), dim=1).unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)
            
            # Compute similarity scores
            d1_flat = top_k_digit1.reshape(-1).clamp(0, num_digit1_groups - 1)
            target_vecs = F.normalize(group_vecs_tensor[d1_flat], dim=2)
            sim_scores = torch.bmm(h3_preds_flat.unsqueeze(1), target_vecs.transpose(1, 2)).squeeze(1)
            
            target_mask = group_masks_tensor[d1_flat]
            
            # Hybrid scoring: use low alpha to trust projector more within groups
            # Alpha mainly serves to break ties and slightly boost popular groups
            final_scores = args.alpha * top_k_log_probs.reshape(-1, 1) + (1 - args.alpha) * sim_scores
            final_scores = final_scores.masked_fill(~target_mask, float('-inf'))
            
            final_scores_user = final_scores.view(B, -1)
            target_ids_user = group_ids_tensor[d1_flat].view(B, -1)
            
            # Select Top-N candidates for Stage 2 (EXPANDED from 50 to 100/200)
            top_hybrid_scores, top_indices = torch.topk(final_scores_user, args.top_n, dim=1)
            top_item_ids = torch.gather(target_ids_user, 1, top_indices)
            
            # --- Stage 2: Generative Reranking ---
            if not args.no_rerank:
                reranked_item_ids = generative_rerank(
                    model, batch_on_device, top_item_ids, item_id_to_tokens, device
                )
            
            # --- Recall Check ---
            gt_tokens_cpu = [tuple(labels[b, :n_digit].tolist()) for b in range(B)]
            gt_indices_cpu = [tokens_to_item_idx.get(t) for t in gt_tokens_cpu]
            
            stage1_cpu = top_item_ids.cpu()
            stage2_cpu = reranked_item_ids.cpu() if not args.no_rerank else None
            
            gt_digit1_cpu = labels[:, 0].cpu()
            
            for b in range(B):
                gt_idx = gt_indices_cpu[b]
                if gt_idx is None: 
                    continue
                
                # Check digit1 prediction
                if (top_k_digit1[b].cpu() == gt_digit1_cpu[b]).any():
                    digit1_hits += 1
                
                # Check Stage 1 recall at various checkpoints
                for n in test_ns:
                    if n <= args.top_n:
                        if gt_idx in stage1_cpu[b, :n]:
                            stage1_recall[n] += 1
                
                # Check Stage 2 final ranking quality
                if not args.no_rerank:
                    for n in test_ns:
                        if n <= args.rerank_top_n:
                            if gt_idx in stage2_cpu[b, :n]:
                                stage2_recall[n] += 1
                
                total += 1
    
    end_time = time.time()
    elapsed = end_time - start_time

    # Report Results
    print(f"\n{'='*60}")
    print(f"Results ({total} samples):")
    print(f"{'='*60}")
    print(f"  Wall-clock time: {elapsed:.1f} seconds ({total/elapsed:.2f} samples/sec)")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/total:.4f} ({digit1_hits}/{total})")
    
    print(f"\n  Stage 1 (Hybrid Candidate Generation, α={args.alpha}):")
    for n in [10, 20, 50, 100, 200]:
        if n <= args.top_n:
            print(f"    Recall@{n}: {stage1_recall[n]/total:.4f} ({stage1_recall[n]}/{total})")
            
    if not args.no_rerank:
        print(f"\n  Stage 2 (Generative Reranking):")
        for n in [1, 5, 10]:
            if n <= args.rerank_top_n:
                print(f"    Recall@{n}: {stage2_recall[n]/total:.4f} ({stage2_recall[n]}/{total})")
    
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Expanded Candidate Pool Reranking')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--projector_path', type=str, required=True)
    parser.add_argument('--scores_path', type=str, default=None, help='(Ignored, kept for compatibility)')
    parser.add_argument('--alpha', type=float, default=0.1, help='Low alpha to trust projector more within groups')
    parser.add_argument('--batch_size', type=int, default=32, help='Lower batch size for large top_n')
    parser.add_argument('--top_k', type=int, default=50, help='Top-K digit1 groups to consider')
    
    # CRITICAL: EXPANDED DEFAULTS
    parser.add_argument('--top_n', type=int, default=100, help='Candidate pool size for Stage 2 (default: 100)')
    parser.add_argument('--rerank_top_n', type=int, default=10, help='Final top-N after reranking')
    
    parser.add_argument('--no_rerank', action='store_true', help='Disable Stage 2 reranking')
    parser.add_argument('--test', action='store_true', help='Quick test mode (5 batches)')
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
