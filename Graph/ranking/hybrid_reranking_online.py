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


def generative_rerank(model, batch_input, top_item_ids, item_id_to_tokens, device):
    """
    Stage 2: Generative Reranking using Parallel Teacher Forcing.
    
    Args:
        model: TIGER (T5) model
        batch_input: Dict containing 'input_ids', 'attention_mask' (User Context) [B, Seq_Len]
        top_item_ids: Tensor [B, Top_N] containing candidate item IDs from Stage 1
        item_id_to_tokens: Dict mapping item_idx -> token_tuple
        
    Returns:
        reranked_item_ids: Tensor [B, Top_N] sorted by generative score
    """
    B, N = top_item_ids.shape
    
    # 1. Prepare Decoder Inputs (Candidates)
    # We need to flatten the batch to process all candidates in parallel
    # Shape: [B * N, Token_Seq_Len]
    
    flat_item_ids = top_item_ids.reshape(-1).cpu().tolist()
    decoder_input_ids = []
    valid_mask = [] # Mark valid items (not padding -1)

    for item_idx in flat_item_ids:
        if item_idx != -1 and item_idx in item_id_to_tokens:
            decoder_input_ids.append(list(item_id_to_tokens[item_idx]))
            valid_mask.append(True)
        else:
            # Dummy tokens for padding (will be masked out later)
            decoder_input_ids.append([0, 0, 0, 0]) 
            valid_mask.append(False)
    
    # [B*N, 4]
    decoder_tensor = torch.tensor(decoder_input_ids, device=device)
    
    # 2. Expand Encoder Inputs to match candidates
    # User Context: [B, Seq] -> [B, 1, Seq] -> [B, N, Seq] -> [B*N, Seq]
    enc_input_ids = batch_input['input_ids'].unsqueeze(1).expand(-1, N, -1).reshape(B*N, -1)
    enc_mask = batch_input['attention_mask'].unsqueeze(1).expand(-1, N, -1).reshape(B*N, -1)
    
    # 3. Parallel Forward (Teacher Forcing)
    # This is much faster than generation because we know the target tokens
    with torch.no_grad():
        outputs = model.t5(
            input_ids=enc_input_ids,
            attention_mask=enc_mask,
            labels=decoder_tensor
        )
    
    # 4. Extract Log Likelihood
    # T5 outputs.logits: [B*N, 4, Vocab]
    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)
    
    # Gather log prob for the ground truth tokens at each position
    # decoder_tensor: [B*N, 4] -> unsqueeze(-1) -> [B*N, 4, 1]
    gathered_log_probs = torch.gather(log_probs, -1, decoder_tensor.unsqueeze(-1)).squeeze(-1) # [B*N, 4]
    
    # Sum log probs over the 4 tokens to get sequence score
    # scores_flat: [B*N]
    scores_flat = gathered_log_probs.sum(dim=1)
    
    # Mask out invalid candidates (padding)
    valid_mask_tensor = torch.tensor(valid_mask, device=device)
    scores_flat = scores_flat.masked_fill(~valid_mask_tensor, float('-inf'))
    
    # 5. Reshape and Sort
    scores = scores_flat.view(B, N) # [B, N]
    
    # Sort descending
    reranked_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    
    # Reorder item IDs
    reranked_item_ids = torch.gather(top_item_ids, 1, sort_indices)
    
    return reranked_item_ids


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
    item_id_to_tokens = {} # Needed for Generative Reranking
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
    print(f"Reranking: {'GENERATIVE (Context-Aware)' if not args.no_rerank else 'DISABLED'}")
    if not args.no_rerank:
        print(f"  Stage 1: Hybrid Scoring → Top-{args.top_n}")
        print(f"  Stage 2: Generative Scoring → Top-{args.rerank_top_n}")
    
    stage1_recall = defaultdict(int)
    stage2_recall = defaultdict(int)
    test_ns = [1, 5, 10, 20, 50]
    total = 0
    digit1_hits = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5: break
            
            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            labels = batch_on_device['labels']
            
            # --- Stage 1: Hybrid Retrieval (Vectorized) ---
            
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
            
            # --- Stage 2: Generative Reranking (New!) ---
            if not args.no_rerank:
                # 调用 T5 进行 Context-Aware Rerank
                reranked_item_ids = generative_rerank(
                    model, 
                    batch_on_device, 
                    top_item_ids, 
                    item_id_to_tokens, 
                    device
                )
            
            # --- Recall Check ---
            stage1_ids_cpu = top_item_ids.cpu()
            if not args.no_rerank:
                stage2_ids_cpu = reranked_item_ids.cpu()
            
            gt_digit1_cpu = labels[:, 0].cpu()
            
            for b in range(B):
                gt_tokens = tuple(labels[b, :n_digit].tolist())
                gt_item_idx = tokens_to_item_idx.get(gt_tokens)
                if gt_item_idx is None: 
                    continue

                if (top_k_digit1[b].cpu() == gt_digit1_cpu[b]).any():
                    digit1_hits += 1
                
                # Check Stage 1
                for n in test_ns:
                    if n <= args.top_n:
                        if gt_item_idx in stage1_ids_cpu[b, :n]:
                            stage1_recall[n] += 1
                
                # Check Stage 2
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
        
        print(f"\n  Stage 2 (Generative Reranking):")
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
    parser.add_argument('--scores_path', type=str, default=None, help='(Ignored for online mode, kept for compatibility)')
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