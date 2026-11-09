"""
Step 5: Online Teacher-Forcing Reranking (方案B)

This script implements two-stage ranking:
  1. Hybrid scoring (projector + T5 logprobs) retrieves Top-50 candidates  
  2. TIGER teacher-forcing reranks Top-50 → Top-10 using full sequence likelihood

Strategy:
  - For each of Top-50 candidates, compute TIGER's teacher-forcing score:
      Score = Σ log P(d_i | d_1...d_{i-1}, user_context)
  - This uses the ACTUAL user's encoder output (not averaged training contexts)
  - Expected improvement: R@50=0.0641 ≈ TIGER R@10, reranking should recover performance

Usage:
  # With online teacher-forcing reranking (方案B)
  python Graph/ranking/hybrid_reranking.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --category Musical_Instruments \
    --projector_path Graph/projector/conditional_projector_cosine_h512_l2_best.pth \
    --alpha 0.3 \
    --top_k 50 \
    --rerank_top_n 10

  # Without reranking (baseline hybrid scoring)
  python Graph/ranking/hybrid_reranking.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --category Musical_Instruments \
    --projector_path Graph/projector/conditional_projector_cosine_h512_l2_best.pth \
    --alpha 0.3 \
    --no_rerank
"""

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


def teacher_forcing_rerank(top_candidates, encoder_outputs, model, tokenizer, 
                           item_idx_to_semantic_ids, device, top_n=10):
    """
    Rerank top candidates using TIGER's teacher-forcing likelihood.
    
    Args:
        top_candidates: List of (item_idx, hybrid_score) tuples for one sample
        encoder_outputs: Tensor [1, seq_len, hidden_dim] - user's encoder output
        model: TIGER T5 model
        tokenizer: TIGER tokenizer  
        item_idx_to_semantic_ids: Dict {item_idx: [d1, d2, d3, d4]}
        device: torch device
        top_n: Number of items to return after reranking
        
    Returns:
        List of (item_idx, rerank_score) tuples, sorted by rerank_score descending
    """
    if len(top_candidates) == 0:
        return []
    
    rerank_scores = []
    n_digit = tokenizer.n_digit
    
    with torch.no_grad():
        for item_idx, _ in top_candidates:
            # Get item's semantic IDs
            if item_idx not in item_idx_to_semantic_ids:
                # If item not found, use very low score
                rerank_scores.append((item_idx, float('-inf')))
                continue
                
            semantic_ids = item_idx_to_semantic_ids[item_idx]  # [d1, d2, d3, d4]
            
            # Construct decoder input for teacher forcing
            # Format: [decoder_start_token_id] + [d1, d2, d3, d4]
            decoder_input_ids = [model.t5.config.decoder_start_token_id] + semantic_ids
            decoder_input_ids = torch.tensor([decoder_input_ids], device=device)  # [1, 5]
            
            # Forward pass with user's encoder output
            outputs = model.t5(
                encoder_outputs=(encoder_outputs,),  # Tuple format required by T5
                decoder_input_ids=decoder_input_ids,
                output_hidden_states=False,
            )
            
            # Extract logits for positions 0-3 (predicting d1, d2, d3, d4)
            logits = outputs.logits[0, :n_digit, :]  # [4, vocab_size]
            log_probs = F.log_softmax(logits, dim=-1)  # [4, vocab_size]
            
            # Compute log probability for the ground truth sequence
            # log P(d1, d2, d3, d4 | user) = Σ log P(d_i | d_1...d_{i-1}, user)
            token_log_probs = []
            for i, digit_id in enumerate(semantic_ids):
                token_log_probs.append(log_probs[i, digit_id].item())
            
            # Sum of log probabilities (joint likelihood)
            score = sum(token_log_probs)
            rerank_scores.append((item_idx, score))
    
    # Sort by rerank score descending
    rerank_scores.sort(key=lambda x: x[1], reverse=True)
    return rerank_scores[:top_n]


def teacher_forcing_rerank_batch(top_candidates_batch, encoder_outputs_batch, 
                                  model, tokenizer, item_idx_to_semantic_ids, 
                                  device, top_n=10):
    """
    Fully batched teacher-forcing reranking for maximum efficiency.
    
    Strategy: Instead of processing 50 items per user sequentially, we batch ALL
    candidates across ALL users in the batch, run ONE forward pass, then scatter results.
    
    Args:
        top_candidates_batch: List of B lists, each containing (item_idx, score) tuples
        encoder_outputs_batch: Tensor [B, seq_len, hidden_dim]
        model: TIGER T5 model
        tokenizer: TIGER tokenizer
        item_idx_to_semantic_ids: Dict {item_idx: [d1, d2, d3, d4]}
        device: torch device
        top_n: Number of items to return per sample
        
    Returns:
        List of B lists, each containing top-N (item_idx, rerank_score) tuples
    """
    B = len(top_candidates_batch)
    n_digit = tokenizer.n_digit
    
    # Flatten all candidates: [(user_idx, item_idx, hybrid_score), ...]
    flat_candidates = []
    user_candidate_counts = []
    for b, candidates in enumerate(top_candidates_batch):
        user_candidate_counts.append(len(candidates))
        for item_idx, score in candidates:
            if item_idx in item_idx_to_semantic_ids:
                flat_candidates.append((b, item_idx, score))
    
    if len(flat_candidates) == 0:
        return [[] for _ in range(B)]
    
    # Build batched inputs
    batch_encoder_outputs = []
    batch_decoder_input_ids = []
    batch_metadata = []  # (user_idx, item_idx)
    
    for user_idx, item_idx, _ in flat_candidates:
        semantic_ids = item_idx_to_semantic_ids[item_idx]
        decoder_input = [model.t5.config.decoder_start_token_id] + semantic_ids
        
        batch_encoder_outputs.append(encoder_outputs_batch[user_idx])  # [seq_len, hidden_dim]
        batch_decoder_input_ids.append(decoder_input)  # [5]
        batch_metadata.append((user_idx, item_idx))
    
    # Stack tensors
    batched_encoder = torch.stack(batch_encoder_outputs).to(device)  # [N, seq_len, hidden_dim]
    batched_decoder = torch.tensor(batch_decoder_input_ids, device=device)  # [N, 5]
    
    # Single forward pass for ALL candidates
    with torch.no_grad():
        outputs = model.t5(
            encoder_outputs=(batched_encoder,),
            decoder_input_ids=batched_decoder,
            output_hidden_states=False,
        )
        
        # Extract logits: [N, 5, vocab_size] -> [N, 4, vocab_size]
        logits = outputs.logits[:, :n_digit, :]  # [N, 4, vocab_size]
        log_probs = F.log_softmax(logits, dim=-1)  # [N, 4, vocab_size]
        
        # Compute scores for each candidate
        scores = []
        for i, (user_idx, item_idx) in enumerate(batch_metadata):
            semantic_ids = item_idx_to_semantic_ids[item_idx]
            token_log_probs = [log_probs[i, j, semantic_ids[j]].item() for j in range(n_digit)]
            score = sum(token_log_probs)
            scores.append(score)
    
    # Scatter results back to per-user lists
    results = [[] for _ in range(B)]
    for (user_idx, item_idx, _), score in zip(flat_candidates, scores):
        results[user_idx].append((item_idx, score))
    
    # Sort each user's candidates and take top-N
    for b in range(B):
        results[b].sort(key=lambda x: x[1], reverse=True)
        results[b] = results[b][:top_n]
    
    return results


def build_flat_index(flat_index_path):
    """
    Load the flat index: for each digit1 group, get all item V_item vectors.

    Returns:
        digit1_to_items: {d1: list of item_idx}
        digit1_to_vecs: {d1: tensor [n_items_in_group, 128]}
        all_item_indices: sorted list of all item indices
    """
    data = torch.load(flat_index_path, map_location='cpu', weights_only=False)
    item_v = data['item_v']           # {item_idx: tensor [128]}
    item_digit1 = data['item_digit1']  # {item_idx: d1}

    digit1_to_items = defaultdict(list)
    digit1_to_vecs_list = defaultdict(list)

    for idx, d1 in item_digit1.items():
        digit1_to_items[d1].append(idx)
        digit1_to_vecs_list[d1].append(item_v[idx])

    digit1_to_vecs = {}
    for d1, vecs in digit1_to_vecs_list.items():
        digit1_to_vecs[d1] = torch.stack(vecs)  # [n_items, 128]

    return digit1_to_items, digit1_to_vecs


def hybrid_rank(h1, top_k_digit1, top_k_log_probs, projector, digit1_to_items,
                digit1_to_vecs, alpha, top_n, device):
    """
    For a single sample, compute hybrid scores and return top-N items.

    Args:
        h1: [128] - user's h1 hidden state
        top_k_digit1: [K] - top-K digit1 IDs
        top_k_log_probs: [K] - log-probs for top-K digit1s
        projector: ResidualProjector model
        digit1_to_items: {d1: list of item_idx}
        digit1_to_vecs: {d1: tensor [n_items, 128]}
        alpha: float - weight for T5 log-prob
        top_n: int - number of items to return
        device: torch device

    Returns:
        top_items: list of (item_idx, score) tuples, sorted by score descending
    """
    # Project h1 → h3' (predicted h3 residual)
    with torch.no_grad():
        h3_pred = projector(h1.unsqueeze(0).to(device))  # [1, 128]
        h3_pred_n = F.normalize(h3_pred, dim=1)  # [1, 128]

    all_scores = []

    for k_idx in range(top_k_digit1.shape[0]):
        d1 = top_k_digit1[k_idx].item()
        log_prob = top_k_log_probs[k_idx].item()

        if d1 not in digit1_to_items:
            continue

        items = digit1_to_items[d1]
        v_mat = digit1_to_vecs[d1].to(device)  # [n_items, 128]
        v_mat_n = F.normalize(v_mat, dim=1)  # [n_items, 128]

        # Cosine similarity: [n_items]
        cos_sims = torch.mm(h3_pred_n, v_mat_n.t()).squeeze(0)  # [n_items]

        for i, item_idx in enumerate(items):
            score = alpha * log_prob + (1 - alpha) * cos_sims[i].item()
            all_scores.append((item_idx, score))

    # Sort by score descending
    all_scores.sort(key=lambda x: x[1], reverse=True)
    return all_scores[:top_n]


def hybrid_rank_batch(h1_batch, top_k_digit1_batch, top_k_log_probs_batch,
                      projector, digit1_to_items, digit1_to_vecs,
                      alpha, top_n, device):
    """
    Batched hybrid ranking for efficiency.

    Args:
        h1_batch: [B, 128]
        top_k_digit1_batch: [B, K]
        top_k_log_probs_batch: [B, K]

    Returns:
        list of B lists, each containing top-N (item_idx, score) tuples
    """
    B = h1_batch.shape[0]

    with torch.no_grad():
        h3_pred_batch = projector(h1_batch.to(device))  # [B, 128]
        h3_pred_n = F.normalize(h3_pred_batch, dim=1)   # [B, 128]

    results = []
    for b in range(B):
        all_scores = []
        for k_idx in range(top_k_digit1_batch.shape[1]):
            d1 = top_k_digit1_batch[b, k_idx].item()
            log_prob = top_k_log_probs_batch[b, k_idx].item()

            if d1 not in digit1_to_items:
                continue

            items = digit1_to_items[d1]
            v_mat = digit1_to_vecs[d1].to(device)  # [n_items, 128]
            v_mat_n = F.normalize(v_mat, dim=1)

            cos_sims = torch.mm(h3_pred_n[b:b+1], v_mat_n.t()).squeeze(0)

            for i, item_idx in enumerate(items):
                score = alpha * log_prob + (1 - alpha) * cos_sims[i].item()
                all_scores.append((item_idx, score))

        all_scores.sort(key=lambda x: x[1], reverse=True)
        results.append(all_scores[:top_n])

    return results


def evaluate(args):
    """End-to-end evaluation: T5 digit1 recall → Projector → Hybrid Ranking → Recall@N."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load TIGER model
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'AmazonReviews2023-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    sem_ids_path = os.path.abspath(sem_ids_path)

    print("Loading TIGER model...", flush=True)
    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=os.path.abspath(args.checkpoint),
        config_dict={
            'category': args.category,
            'custom_sem_ids_path': sem_ids_path,
        },
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    model.eval()
    model.to(device)

    # Build token_tuple → item_idx mapping
    item2id = dataset.item2id
    tokens_to_item_idx = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        tokens_to_item_idx[token_tuple] = item2id[item_str] - 1
    
    # Build item_idx → semantic_ids mapping for teacher-forcing reranking
    item_idx_to_semantic_ids = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        item_idx = item2id[item_str] - 1
        # token_tuple is (d1, d2, d3, d4) - already the semantic IDs!
        item_idx_to_semantic_ids[item_idx] = list(token_tuple)
    
    print(f"  Built mapping for {len(item_idx_to_semantic_ids)} items")

    # Load Projector
    print("Loading Projector...", flush=True)
    projector_ckpt = torch.load(args.projector_path, map_location=device, weights_only=False)
    projector_args = projector_ckpt.get('args', {})
    model_type = projector_ckpt.get('model_type', 'ResidualProjector')

    if model_type == 'ConditionalProjector':
        # Need T5 embedding weights
        ckpt_full = torch.load(os.path.abspath(args.checkpoint), map_location='cpu', weights_only=False)
        embedding_weight = ckpt_full['t5.shared.weight']
        del ckpt_full
        projector = ConditionalProjector(
            embedding_weight=embedding_weight,
            h1_dim=128, embed_dim=128,
            hidden_dim=projector_args.get('hidden_dim', 512),
            output_dim=128, dropout=0.0,
            n_layers=projector_args.get('n_layers', 2),
        ).to(device)
    else:
        projector = ResidualProjector(
            input_dim=128,
            hidden_dim=projector_args.get('hidden_dim', 256),
            output_dim=128, dropout=0.0,
        ).to(device)

    projector.load_state_dict(projector_ckpt['model_state_dict'])
    projector.eval()
    is_conditional = model_type == 'ConditionalProjector'
    print(f"  Type: {model_type}")
    print(f"  Loaded from epoch {projector_ckpt.get('epoch', '?')}, "
          f"val_cos_sim={projector_ckpt.get('val_cos_sim', '?'):.4f}")

    # Load flat index
    flat_index_path = os.path.join(os.path.dirname(args.projector_path), 'flat_index.pt')
    print(f"Loading flat index from {flat_index_path}...", flush=True)
    digit1_to_items, digit1_to_vecs = build_flat_index(flat_index_path)
    total_indexed = sum(len(items) for items in digit1_to_items.values())
    print(f"  {len(digit1_to_items)} groups, {total_indexed} items indexed")
    
    # [EXTREME OPTIMIZATION] Convert to Padded Tensors for fully vectorized computation
    print("Building padded tensor index on GPU...", flush=True)
    max_group_size = max(len(items) for items in digit1_to_items.values())
    # Get actual max digit1 ID from the data (should be 0-256 for 256 codebook)
    max_digit1_id = max(digit1_to_items.keys())
    num_digit1_groups = max_digit1_id + 1  # +1 for 0-indexing
    print(f"  Max items per group: {max_group_size}")
    print(f"  Digit1 ID range: 0-{max_digit1_id} ({num_digit1_groups} groups)")
    
    # Pre-allocate padded tensors for full vocab
    # Shape: [257, max_size items, 128 dim] - includes all possible digit1 IDs
    group_vecs_tensor = torch.zeros(num_digit1_groups, max_group_size, 128, device=device)
    # Shape: [257, max_size items] - item IDs, -1 for padding
    group_ids_tensor = torch.full((num_digit1_groups, max_group_size), -1, dtype=torch.long, device=device)
    # Shape: [257, max_size items] - validity mask (False means empty group)
    group_masks_tensor = torch.zeros(num_digit1_groups, max_group_size, dtype=torch.bool, device=device)
    
    for d1, items in digit1_to_items.items():
        n = len(items)
        group_ids_tensor[d1, :n] = torch.tensor(items, device=device)
        group_vecs_tensor[d1, :n, :] = digit1_to_vecs[d1].to(device)
        group_masks_tensor[d1, :n] = True
    
    print(f"  Padded index built on GPU: [{num_digit1_groups}, {max_group_size}, 128]")

    # Evaluation DataLoader
    split = 'val' if 'val' in pipeline.tokenized_datasets else 'test'
    eval_dataset = pipeline.tokenized_datasets[split]
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn[split],
    )

    print(f"\nEvaluating on {split} set: {len(eval_dataset)} samples")
    print(f"Alpha: {args.alpha}, Top-K digit1: {args.top_k}, Top-N final: {args.top_n}")
    if not args.no_rerank:
        print(f"Reranking enabled: Top-{args.top_k} → Top-{args.rerank_top_n} via teacher-forcing")
    else:
        print(f"Reranking disabled: using hybrid scores only")

    n_digit = tokenizer.n_digit
    recall_at_ns = defaultdict(int)
    test_ns = [1, 5, 10, 20, 50]
    total = 0

    # Also track digit1 recall for comparison
    digit1_hits = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Step 1: T5 forward pass → h1 + digit1 logits
            outputs = model.t5(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                labels=batch_on_device['labels'],
                output_hidden_states=True,
            )

            h1 = outputs.decoder_hidden_states[-1][:, 0, :]  # [B, 128]
            logits = outputs.logits[:, 0, :]  # [B, vocab_size]
            log_probs = F.log_softmax(logits, dim=-1)
            top_k_log_probs, top_k_digit1 = torch.topk(log_probs, args.top_k, dim=1)

            # Ground truth: map labels to item_idx
            labels = batch_on_device['labels'].cpu()
            gt_digit1 = labels[:, 0]

            B = h1.shape[0]
            K = args.top_k

            # Step 2: Vectorized Projector forward
            if is_conditional:
                # Expand h1: [B, 128] -> [B, K, 128] -> [B*K, 128]
                h1_expanded = h1.unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)
                # Flatten digit1 candidates: [B, K] -> [B*K]
                d1_flat = top_k_digit1.reshape(-1)
                # Batched MLP forward: [B*K, 128]
                h3_preds_flat = projector(h1_expanded, d1_flat)
                h3_preds_flat = F.normalize(h3_preds_flat, dim=1)
            else:
                # ResidualProjector: [B, 128]
                h3_pred_all = projector(h1)
                h3_pred_all = F.normalize(h3_pred_all, dim=1)
                # Expand to [B*K, 128] for uniform processing
                h3_preds_flat = h3_pred_all.unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)

            # Step 3: Fully Vectorized Scoring (NO Python loops!)
            # Fetch group data for all B*K queries at once
            d1_flat = top_k_digit1.reshape(-1)  # [B*K]
            
            # Clamp indices to valid range [0, num_digit1_groups-1]
            # This handles cases where T5 predicts digit1 values not in training set
            d1_flat = torch.clamp(d1_flat, 0, num_digit1_groups - 1)
            
            # target_vecs: [B*K, max_group_size, 128]
            target_vecs = group_vecs_tensor[d1_flat]
            target_vecs = F.normalize(target_vecs, dim=2)
            
            # target_ids: [B*K, max_group_size]
            target_ids = group_ids_tensor[d1_flat]
            
            # target_mask: [B*K, max_group_size]
            target_mask = group_masks_tensor[d1_flat]
            
            # Batch dot product: Query [B*K, 1, 128] @ Key [B*K, 128, max_group_size]
            # Result: [B*K, max_group_size]
            sim_scores = torch.bmm(
                h3_preds_flat.unsqueeze(1),
                target_vecs.transpose(1, 2)
            ).squeeze(1)
            
            # Fuse with T5 log probs: [B*K, 1] broadcast to [B*K, max_group_size]
            log_probs_flat = top_k_log_probs.reshape(-1, 1)
            final_scores = args.alpha * log_probs_flat + (1 - args.alpha) * sim_scores
            
            # Mask invalid padding positions
            final_scores = final_scores.masked_fill(~target_mask, float('-inf'))
            
            # Reshape to [B, K * max_group_size] - pool all candidates per user
            final_scores_user = final_scores.view(B, -1)
            target_ids_user = target_ids.view(B, -1)
            
            # Step 4: GPU TopK (replaces Python sort!)
            # Select top-N items directly on GPU
            top_scores, top_indices = torch.topk(final_scores_user, args.top_n, dim=1)
            top_item_ids = torch.gather(target_ids_user, 1, top_indices)  # [B, top_n]
            
            # Step 5: Teacher-Forcing Reranking (if enabled)
            if not args.no_rerank:
                # Get encoder outputs for the current batch
                # We need to re-run encoder to get the outputs (hidden states)
                encoder_outputs = model.t5.encoder(
                    input_ids=batch_on_device['input_ids'],
                    attention_mask=batch_on_device['attention_mask'],
                    return_dict=True,
                ).last_hidden_state  # [B, seq_len, 128]
                
                # Prepare top candidates for each sample in batch
                top_candidates_batch = []
                for b in range(B):
                    candidates = [
                        (top_item_ids[b, i].item(), top_scores[b, i].item()) 
                        for i in range(args.top_n)
                        if top_item_ids[b, i].item() != -1  # Filter out padding
                    ]
                    top_candidates_batch.append(candidates)
                
                # Rerank using teacher-forcing
                reranked_batch = teacher_forcing_rerank_batch(
                    top_candidates_batch,
                    encoder_outputs,
                    model, tokenizer,
                    item_idx_to_semantic_ids,
                    device,
                    top_n=args.rerank_top_n
                )
                
                # Update top_item_ids with reranked results
                for b in range(B):
                    for i, (item_idx, _) in enumerate(reranked_batch[b]):
                        if i < args.top_n:  # Keep top_n size consistent
                            top_item_ids[b, i] = item_idx
                    # Pad remaining positions if reranked list is shorter
                    for i in range(len(reranked_batch[b]), args.top_n):
                        top_item_ids[b, i] = -1
            
            # Step 6: Compute Recall (minimal CPU work)
            top_item_ids_cpu = top_item_ids.cpu()
            gt_digit1_cpu = labels[:, 0].cpu()
            
            for b in range(B):
                gt_tokens = tuple(labels[b, :n_digit].tolist())
                gt_item_idx = tokens_to_item_idx.get(gt_tokens)
                if gt_item_idx is None:
                    continue

                # Check digit1 recall
                d1_hit = (top_k_digit1[b].cpu() == gt_digit1_cpu[b]).any().item()
                digit1_hits += d1_hit

                # Check end-to-end recall at different N values
                # top_item_ids_cpu[b] is already sorted by score (or reranked)
                # Use args.rerank_top_n if reranking enabled, otherwise use test_ns
                eval_ns = [args.rerank_top_n] if not args.no_rerank else test_ns
                for n in eval_ns:
                    if n > args.top_n:
                        continue  # Skip if n exceeds available candidates
                    if gt_item_idx in top_item_ids_cpu[b, :n]:
                        recall_at_ns[n] += 1

                total += 1

    print(f"\nResults ({total} samples evaluated):")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/total:.4f}")
    
    if not args.no_rerank:
        # Reranking mode: only show the reranked Top-N result
        print(f"\n  Reranked Results (Teacher-Forcing):")
        n = args.rerank_top_n
        recall = recall_at_ns.get(n, 0) / total
        print(f"  Recall@{n}: {recall:.4f} ({recall_at_ns.get(n, 0)} hits)")
    else:
        # Baseline mode: show multiple N values
        print(f"\n  End-to-end Recall (Hybrid Scoring Only):")
        print(f"  {'N':>6} {'Recall@N':>10} {'Hits':>8}")
        print(f"  {'-'*6} {'-'*10} {'-'*8}")
        for n in test_ns:
            recall = recall_at_ns.get(n, 0) / total
            print(f"  {n:>6} {recall:>10.4f} {recall_at_ns.get(n, 0):>8}")

    # Compare with TIGER baseline
    print(f"\n  For reference: TIGER beam search Recall@10 ≈ 0.06")
    if not args.no_rerank:
        print(f"  Our reranked Recall@{args.rerank_top_n}: {recall_at_ns.get(args.rerank_top_n, 0)/total:.4f}")
    else:
        print(f"  Our hybrid Recall@10: {recall_at_ns.get(10, 0)/total:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Hybrid Ranking with Teacher-Forcing Reranking')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--projector_path', type=str, required=True,
                        help='Path to trained projector checkpoint')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-K digit1 groups for coarse recall (stage 1)')
    parser.add_argument('--top_n', type=int, default=50,
                        help='Top-N items from hybrid scoring (stage 1)')
    parser.add_argument('--rerank_top_n', type=int, default=10,
                        help='Top-N items after teacher-forcing reranking (stage 2)')
    parser.add_argument('--alpha', type=float, default=0.3,
                        help='Weight for T5 log-prob in hybrid score (stage 1)')
    parser.add_argument('--no_rerank', action='store_true',
                        help='Disable teacher-forcing reranking (baseline hybrid only)')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    evaluate(args)


if __name__ == '__main__':
    main()
