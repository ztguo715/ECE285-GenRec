import argparse
import json
import os
import sys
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
    """Build flat index from saved file."""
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

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load TIGER model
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

    # Build Mappings
    item2id = dataset.item2id
    tokens_to_item_idx = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str in item2id:
            tokens_to_item_idx[token_tuple] = item2id[item_str] - 1
    
    # [优化 1]：预加载 Tiger Scores 为 GPU Tensor (Lookup Table)
    tiger_score_table = None
    if not args.no_rerank:
        print(f"\nPre-loading TIGER scores to GPU Tensor...", flush=True)
        item_scores = torch.load(args.scores_path, map_location='cpu', weights_only=False)
        
        # 找出最大的 Item ID 以确定 Tensor 大小
        max_item_id = max(item_scores.keys())
        # 创建一个全是 -inf 的 Tensor，覆盖所有可能的 Item ID
        # +1000 buffer 以防万一
        tiger_score_table = torch.full((max_item_id + 1000,), float('-inf'), device=device)
        
        # 填充有效分数
        indices = torch.tensor(list(item_scores.keys()), dtype=torch.long)
        values = torch.tensor(list(item_scores.values()), dtype=torch.float)
        tiger_score_table[indices.to(device)] = values.to(device)
        
        print(f"  Score table built on GPU: {tiger_score_table.shape}")
        print(f"  Valid scores: {len(item_scores)}, Max item ID: {max_item_id}")

    # Load Projector
    print("Loading Projector...", flush=True)
    projector_ckpt = torch.load(args.projector_path, map_location=device, weights_only=False)
    projector_args = projector_ckpt.get('args', {})
    model_type = projector_ckpt.get('model_type', 'ResidualProjector')

    # Load embedding weights if needed
    embedding_weight = None
    if model_type in ('ConditionalProjector', 'AttentionAwareProjector'):
        ckpt_full = torch.load(os.path.abspath(args.checkpoint), map_location='cpu', weights_only=False)
        embedding_weight = ckpt_full['t5.shared.weight']
        del ckpt_full

    # Init Projector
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

    # Load and build flat index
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
    print(f"Reranking: {'ENABLED (Vectorized GPU Lookup)' if not args.no_rerank else 'DISABLED'}")
    if not args.no_rerank:
        print(f"  Stage 1: Hybrid Scoring → Top-{args.top_n}")
        print(f"  Stage 2: TIGER Reranking → Top-{args.rerank_top_n}")
    
    # Separate recall tracking for Stage 1 and Stage 2
    stage1_recall = defaultdict(int)  # Before reranking
    stage2_recall = defaultdict(int)  # After reranking
    test_ns = [1, 5, 10, 20, 50]
    total = 0
    digit1_hits = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5: break
            
            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            labels = batch_on_device['labels']
            
            # --- Stage 1: Hybrid Retrieval (Vectorized) ---
            
            # Forward pass: use full forward to get correct logits for digit1 prediction
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=True,
            )
            h1 = outputs.decoder_hidden_states[-1][:, 0, :]
            logits = outputs.logits[:, 0, :]
            
            # For attention projector, also need encoder sequence
            if is_attention:
                # Extract encoder output from full forward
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
            
            # Dot Product
            d1_flat = top_k_digit1.reshape(-1).clamp(0, num_digit1_groups - 1)
            target_vecs = F.normalize(group_vecs_tensor[d1_flat], dim=2)
            sim_scores = torch.bmm(h3_preds_flat.unsqueeze(1), target_vecs.transpose(1, 2)).squeeze(1)
            
            # Hybrid Score
            target_mask = group_masks_tensor[d1_flat]
            final_scores = args.alpha * top_k_log_probs.reshape(-1, 1) + (1 - args.alpha) * sim_scores
            final_scores = final_scores.masked_fill(~target_mask, float('-inf'))
            
            # Top-N Selection (Stage 1 Output)
            final_scores_user = final_scores.view(B, -1)
            target_ids_user = group_ids_tensor[d1_flat].view(B, -1)
            top_hybrid_scores, top_indices = torch.topk(final_scores_user, args.top_n, dim=1)
            top_item_ids = torch.gather(target_ids_user, 1, top_indices)
            
            # --- Stage 2: Offline Logits Reranking (Vectorized!) ---
            if not args.no_rerank:
                # 1. 查表 (Lookup) - O(1) on GPU
                # top_item_ids 里面可能有 -1 (Padding), 需要处理一下防止越界
                valid_mask = top_item_ids != -1
                safe_indices = top_item_ids.clone()
                safe_indices[~valid_mask] = 0  # 临时指向0号item，反正后面会mask掉
                
                # 直接从 GPU Tensor 查分
                # tiger_scores: [B, top_n]
                tiger_scores = tiger_score_table[safe_indices]
                
                # 把之前无效的(-1)位置的分数设为 -inf
                tiger_scores[~valid_mask] = float('-inf')
                
                # 2. 排序 (Sort) - O(N log N) on GPU
                # 按照 TIGER Score 降序排列
                reranked_scores, sort_indices = torch.sort(tiger_scores, dim=1, descending=True)
                
                # 3. 重排 ID
                # reranked_item_ids: [B, top_n]
                reranked_item_ids = torch.gather(top_item_ids, 1, sort_indices)

            # --- Recall Check (CPU) ---
            # Stage 1: use top_item_ids (before reranking)
            # Stage 2: use reranked_item_ids (after reranking)
            stage1_ids_cpu = top_item_ids.cpu()
            if not args.no_rerank:
                stage2_ids_cpu = reranked_item_ids.cpu()
            
            gt_digit1_cpu = labels[:, 0].cpu()
            
            for b in range(B):
                gt_tokens = tuple(labels[b, :n_digit].tolist())
                gt_item_idx = tokens_to_item_idx.get(gt_tokens)
                if gt_item_idx is None: 
                    continue

                # Check Digit1
                if (top_k_digit1[b].cpu() == gt_digit1_cpu[b]).any():
                    digit1_hits += 1
                
                # Stage 1: Check recall in hybrid scored top_n (before reranking)
                for n in test_ns:
                    if n <= args.top_n:
                        if gt_item_idx in stage1_ids_cpu[b, :n]:
                            stage1_recall[n] += 1
                
                # Stage 2: Check recall in reranked top_rerank_top_n (after TIGER reranking)
                if not args.no_rerank:
                    for n in test_ns:
                        if n <= args.rerank_top_n:
                            if gt_item_idx in stage2_ids_cpu[b, :n]:
                                stage2_recall[n] += 1
                
                total += 1

    # Print Results
    print(f"\n{'='*60}")
    print(f"Results ({total} samples):")
    print(f"{'='*60}")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/total:.4f} ({digit1_hits}/{total})")
    
    if not args.no_rerank:
        print(f"\n  Stage 1 (Hybrid α={args.alpha}):")
        for n in [10, 20, 50]:
            if n <= args.top_n:
                print(f"    Recall@{n}: {stage1_recall[n]/total:.4f} ({stage1_recall[n]}/{total})")
        
        print(f"\n  Stage 2 (TIGER Reranking):")
        for n in [1, 5, 10]:
            if n <= args.rerank_top_n:
                print(f"    Recall@{n}: {stage2_recall[n]/total:.4f} ({stage2_recall[n]}/{total})")
    else:
        print(f"\n  Hybrid Recall (α={args.alpha}):")
        for n in test_ns:
            if n <= args.top_n:
                print(f"    Recall@{n}: {stage1_recall[n]/total:.4f} ({stage1_recall[n]}/{total})")
    print(f"{'='*60}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to TIGER checkpoint')
    parser.add_argument('--category', type=str, default='Musical_Instruments', help='Dataset category')
    parser.add_argument('--projector_path', type=str, required=True, help='Path to projector checkpoint')
    parser.add_argument('--scores_path', type=str, default='Graph/logits/item_scores.pt', 
                        help='Path to precomputed TIGER scores')
    parser.add_argument('--alpha', type=float, default=0.3, help='Hybrid score weight (T5 logprob)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for evaluation')
    parser.add_argument('--top_k', type=int, default=50, help='Top-K digit1 candidates')
    parser.add_argument('--top_n', type=int, default=50, help='Top-N items after Stage 1')
    parser.add_argument('--rerank_top_n', type=int, default=10, help='Top-N items after Stage 2 reranking')
    parser.add_argument('--no_rerank', action='store_true', help='Disable Stage 2 reranking')
    parser.add_argument('--test', action='store_true', help='Quick test mode (5 batches)')
    args = parser.parse_args()
    evaluate(args)

if __name__ == '__main__':
    main()
