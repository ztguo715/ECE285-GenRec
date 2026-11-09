"""
Online Fast Reranking with Encoder Caching.

Key optimization: Encoder is computed ONCE per user, then cached encoder_hidden_states
are passed to the Decoder for all N candidate items. This avoids re-encoding the same
user history N times (200x speedup on Encoder compute).

Pipeline:
  1. Encoder forward (ONCE) → encoder_hidden_states [B, Seq, 128]
  2. Decoder step 1 (using cached encoder) → h1, digit1 logits
  3. Projector + Hybrid scoring → Top-N candidate items (Stage 1)
  4. Expand cached encoder_hidden_states to [B*N, Seq, 128]
  5. Decoder forward with encoder_outputs=(expanded,) → log P(item|user) (Stage 2)
  6. Rerank by generative score → Final Top-10

Speed: Should be comparable to or faster than TIGER beam search (~688s for 57K samples).

Usage:
  CUDA_VISIBLE_DEVICES=3 python Graph/ranking/hybrid_reranking_online_fast.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --projector_path Graph/attention_projector/attention_projector_h8_f1024_best.pth \
    --alpha 0.1 --top_n 200 --batch_size 32
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn as nn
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


def quantize_model_int8(model):
    """Replace nn.Linear layers with bitsandbytes Linear8bitLt for INT8 inference."""
    import bitsandbytes as bnb

    replaced = 0
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                has_bias = child.bias is not None
                new_layer = bnb.nn.Linear8bitLt(
                    child.in_features, child.out_features,
                    bias=has_bias, has_fp16_weights=False,
                )
                new_layer.weight = bnb.nn.Int8Params(
                    child.weight.data, requires_grad=False, has_fp16_weights=False,
                )
                if has_bias:
                    new_layer.bias = nn.Parameter(child.bias.data)
                setattr(module, child_name, new_layer)
                replaced += 1
    print(f"  INT8 quantized {replaced} Linear layers")
    return model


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


def generative_rerank_cached(model, encoder_hidden_states, encoder_attention_mask,
                              top_item_ids, item_id_to_tokens, device,
                              stage1_scores=None, beta=0.0):
    """
    Stage 2: Generative reranking using CACHED encoder hidden states.

    Instead of re-running the full T5 (encoder + decoder) for each candidate,
    we pass the pre-computed encoder_hidden_states directly to the decoder.
    This eliminates 99.5% of redundant Encoder computation.

    Score Fusion: When beta > 0 and stage1_scores is provided, the final ranking
    uses a weighted combination of normalized generative scores and normalized
    projector similarity scores (from Stage 1):
        Final = Norm(Generative) + beta * Norm(Projector)

    Args:
        model: TIGER T5 model
        encoder_hidden_states: [B, Seq_Len, 128] - pre-computed, ONE per user
        encoder_attention_mask: [B, Seq_Len] - original attention mask
        top_item_ids: [B, N] - candidate item indices from Stage 1
        item_id_to_tokens: {item_idx: (d1, d2, d3, d4)} mapping
        device: torch device
        stage1_scores: [B, N] - hybrid scores from Stage 1 (for fusion)
        beta: float - fusion weight for Stage 1 scores (0 = pure generative)

    Returns:
        reranked_item_ids: [B, N] - items sorted by final score descending
    """
    B, N = top_item_ids.shape

    # 1. Build decoder inputs (candidate token sequences)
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

    # 2. Expand cached encoder outputs (memory copy, NOT re-computation!)
    enc_hidden_expanded = encoder_hidden_states.unsqueeze(1).expand(
        -1, N, -1, -1
    ).reshape(B * N, encoder_hidden_states.size(1), -1)

    enc_mask_expanded = encoder_attention_mask.unsqueeze(1).expand(
        -1, N, -1
    ).reshape(B * N, -1)

    # 3. Decoder-only forward (skips Encoder entirely!)
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            outputs = model.t5(
                encoder_outputs=(enc_hidden_expanded,),
                attention_mask=enc_mask_expanded,
                labels=decoder_tensor,
            )

    # 4. Compute generative score = sum of log P(token_i | tokens_<i, user)
    logits = outputs.logits  # [B*N, 4, vocab_size]
    log_probs = F.log_softmax(logits, dim=-1)

    gathered_log_probs = torch.gather(
        log_probs, -1, decoder_tensor.unsqueeze(-1)
    ).squeeze(-1)  # [B*N, 4]

    scores_flat = gathered_log_probs.sum(dim=1)  # [B*N]

    # Mask invalid items
    valid_mask_tensor = torch.tensor(valid_mask, device=device)
    scores_flat = scores_flat.masked_fill(~valid_mask_tensor, float('-inf'))

    gen_scores = scores_flat.view(B, N)  # [B, N]

    # 5. Score Fusion (if beta > 0 and stage1_scores provided)
    if beta > 0 and stage1_scores is not None:
        # Min-Max Normalization per user (ignore -inf)
        valid = gen_scores > float('-inf')

        # Normalize generative scores
        g_min = gen_scores.masked_fill(~valid, float('inf')).min(dim=1, keepdim=True)[0]
        g_max = gen_scores.masked_fill(~valid, float('-inf')).max(dim=1, keepdim=True)[0]
        norm_gen = (gen_scores - g_min) / (g_max - g_min + 1e-6)
        norm_gen = norm_gen.masked_fill(~valid, float('-inf'))

        # Normalize projector scores
        p_valid = stage1_scores > float('-inf')
        p_min = stage1_scores.masked_fill(~p_valid, float('inf')).min(dim=1, keepdim=True)[0]
        p_max = stage1_scores.masked_fill(~p_valid, float('-inf')).max(dim=1, keepdim=True)[0]
        norm_proj = (stage1_scores - p_min) / (p_max - p_min + 1e-6)
        norm_proj = norm_proj.masked_fill(~p_valid, 0.0)

        final_scores = norm_gen + beta * norm_proj
        final_scores = final_scores.masked_fill(~valid, float('-inf'))
    else:
        final_scores = gen_scores

    # 6. Sort by final score
    _, sort_indices = torch.sort(final_scores, dim=1, descending=True)
    reranked_item_ids = torch.gather(top_item_ids, 1, sort_indices)

    return reranked_item_ids


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"Online Fast Reranking (Encoder Caching)")
    print(f"{'='*60}")
    print(f"  Stage 1: Projector Hybrid → Top-{args.top_n}")
    print(f"  Stage 2: Generative Rerank (Cached Encoder) → Top-{args.rerank_top_n}")
    print(f"  Alpha: {args.alpha}, Beta: {args.beta}, Top-K digit1: {args.top_k}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  INT8 quantization: {args.quantize_int8}")
    print(f"{'='*60}\n")

    # Load Model
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'AmazonReviews2023-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    pipeline = Pipeline(
        model_name='TIGER', dataset_name='AmazonReviews2023',
        checkpoint_path=os.path.abspath(args.checkpoint),
        config_dict={'category': args.category, 'custom_sem_ids_path': os.path.abspath(sem_ids_path)},
    )
    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    model.eval()
    model.to(device)

    if args.quantize_int8:
        print("Applying INT8 quantization...")
        model = quantize_model_int8(model)

    n_digit = 4

    # Build item mappings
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
            num_heads=projector_args.get('num_heads', 4),
            ffn_dim=projector_args.get('ffn_dim', 512), dropout=0.0,
        ).to(device)
    elif model_type == 'ConditionalProjector':
        projector = ConditionalProjector(
            embedding_weight=embedding_weight, h1_dim=128, embed_dim=128,
            hidden_dim=projector_args.get('hidden_dim', 512), output_dim=128,
            dropout=0.0, n_layers=projector_args.get('n_layers', 2),
        ).to(device)
    else:
        projector = ResidualProjector(
            input_dim=128, hidden_dim=projector_args.get('hidden_dim', 256),
            output_dim=128, dropout=0.0,
        ).to(device)

    projector.load_state_dict(projector_ckpt['model_state_dict'])
    projector.eval()
    is_conditional = model_type in ('ConditionalProjector', 'AttentionAwareProjector')
    is_attention = model_type == 'AttentionAwareProjector'
    print(f"  Type: {model_type}")
    print(f"  Epoch {projector_ckpt.get('epoch', '?')}, cos_sim={projector_ckpt.get('val_cos_sim', '?'):.4f}")

    # Build flat index
    flat_index_path = os.path.join(os.path.dirname(args.projector_path), 'flat_index.pt')
    digit1_to_items, digit1_to_vecs = build_flat_index(flat_index_path)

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

    # DataLoader
    if args.split:
        split = args.split
    else:
        split = 'val' if 'val' in pipeline.tokenized_datasets else 'test'
    eval_dataset = pipeline.tokenized_datasets[split]
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=tokenizer.collate_fn[split], num_workers=4,
    )

    print(f"\nEvaluating on {split} set: {len(eval_dataset)} samples")

    stage1_recall = defaultdict(int)
    stage2_recall = defaultdict(int)
    test_ns_stage1 = [10, 50, 100, 200, 300]
    test_ns_stage2 = [1, 5, 10]
    total = 0
    digit1_hits = 0

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            labels = batch_on_device['labels']

            # ============================================================
            # Step 1: Encode ONCE (cached for all subsequent operations)
            # ============================================================
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                encoder_outputs = model.t5.encoder(
                    input_ids=batch_on_device['input_ids'],
                    attention_mask=batch_on_device['attention_mask'],
                    return_dict=True,
                )
            enc_hidden = encoder_outputs.last_hidden_state  # [B, Seq, 128]
            enc_attn_mask = batch_on_device['attention_mask']  # [B, Seq]

            # ============================================================
            # Step 2: Full T5 forward with CACHED encoder (h1 + digit1 logits)
            # ============================================================
            # CRITICAL: Cannot use model.t5.decoder() separately — even with correct
            # decoder_start_token_id, the decoder-only call initializes past_key_values
            # as None and produces wrong logits (e.g. EOS-range tokens like [770,771,...]).
            # Instead, use model.t5() with encoder_outputs= to skip re-encoding while
            # letting T5 handle _shift_right(labels) and decoder initialization correctly.
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs_s1 = model.t5(
                    encoder_outputs=(enc_hidden,),
                    attention_mask=enc_attn_mask,
                    labels=labels,
                    output_hidden_states=True,
                )
            h1 = outputs_s1.decoder_hidden_states[-1][:, 0, :].float()  # [B, 128]
            logits = outputs_s1.logits[:, 0, :].float()  # [B, vocab]

            log_probs = F.log_softmax(logits, dim=-1)
            top_k_log_probs, top_k_digit1 = torch.topk(log_probs, args.top_k, dim=1)
            B, K = top_k_digit1.shape

            # ============================================================
            # Step 3: Projector → h3 predictions (Stage 1)
            # ============================================================
            if is_attention:
                h1_exp = h1.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
                d1_flat = top_k_digit1.reshape(-1)
                seq_len = enc_hidden.shape[1]
                enc_seq_exp = enc_hidden.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, seq_len, -1)
                enc_mask_pad = (~enc_attn_mask.bool())  # True = padding
                enc_mask_exp = enc_mask_pad.unsqueeze(1).expand(-1, K, -1).reshape(B * K, seq_len)
                h3_preds_flat = F.normalize(
                    projector(h1_exp, d1_flat, enc_seq_exp, enc_mask_exp), dim=1
                )
            elif is_conditional:
                h1_exp = h1.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
                d1_flat = top_k_digit1.reshape(-1)
                h3_preds_flat = F.normalize(projector(h1_exp, d1_flat), dim=1)
            else:
                h3_preds_flat = F.normalize(projector(h1), dim=1)
                h3_preds_flat = h3_preds_flat.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)

            # ============================================================
            # Step 4: Hybrid scoring → Top-N candidates (Stage 1)
            # ============================================================
            d1_clamped = top_k_digit1.reshape(-1).clamp(0, num_digit1_groups - 1)
            target_vecs = F.normalize(group_vecs_tensor[d1_clamped], dim=2)
            sim_scores = torch.bmm(
                h3_preds_flat.unsqueeze(1), target_vecs.transpose(1, 2)
            ).squeeze(1)

            target_mask = group_masks_tensor[d1_clamped]
            final_scores = args.alpha * top_k_log_probs.reshape(-1, 1) + (1 - args.alpha) * sim_scores
            final_scores = final_scores.masked_fill(~target_mask, float('-inf'))

            final_scores_user = final_scores.view(B, -1)
            target_ids_user = group_ids_tensor[d1_clamped].view(B, -1)

            top_hybrid_scores, top_indices = torch.topk(final_scores_user, args.top_n, dim=1)
            top_item_ids = torch.gather(target_ids_user, 1, top_indices)  # [B, N]

            # ============================================================
            # Step 5: Generative Reranking with CACHED Encoder (Stage 2)
            #         + Score Fusion (beta > 0: blend generative + projector)
            # ============================================================
            reranked_item_ids = generative_rerank_cached(
                model, enc_hidden, enc_attn_mask,
                top_item_ids, item_id_to_tokens, device,
                stage1_scores=top_hybrid_scores, beta=args.beta,
            )

            # ============================================================
            # Step 6: Recall computation
            # ============================================================
            stage1_cpu = top_item_ids.cpu()
            stage2_cpu = reranked_item_ids.cpu()
            gt_digit1_cpu = labels[:, 0].cpu()

            for b in range(B):
                gt_tokens = tuple(labels[b, :n_digit].tolist())
                gt_item_idx = tokens_to_item_idx.get(gt_tokens)
                if gt_item_idx is None:
                    continue

                if (top_k_digit1[b].cpu() == gt_digit1_cpu[b]).any():
                    digit1_hits += 1

                for n in test_ns_stage1:
                    if n <= args.top_n and gt_item_idx in stage1_cpu[b, :n]:
                        stage1_recall[n] += 1

                for n in test_ns_stage2:
                    if n <= args.rerank_top_n and gt_item_idx in stage2_cpu[b, :n]:
                        stage2_recall[n] += 1

                total += 1

    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"Results ({total} samples)")
    print(f"{'='*60}")
    print(f"  Wall-clock time: {elapsed:.1f}s ({total/elapsed:.1f} samples/s)")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/total:.4f}")
    print(f"\n  Stage 1 (Projector Hybrid, α={args.alpha}):")
    for n in test_ns_stage1:
        if n <= args.top_n:
            print(f"    Recall@{n}: {stage1_recall[n]/total:.4f} ({stage1_recall[n]}/{total})")

    fusion_str = f", Score Fusion β={args.beta}" if args.beta > 0 else ""
    print(f"\n  Stage 2 (Generative Rerank, Cached Encoder{fusion_str}):")
    for n in test_ns_stage2:
        if n <= args.rerank_top_n:
            print(f"    Recall@{n}: {stage2_recall[n]/total:.4f} ({stage2_recall[n]}/{total})")

    print(f"\n  Reference: TIGER beam search Recall@10 ≈ 0.0675 (688s)")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Online Fast Reranking with Encoder Caching')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--projector_path', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--beta', type=float, default=0.0,
                        help='Score fusion weight for Stage 1 projector scores in Stage 2 (0=pure generative)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--top_k', type=int, default=40)
    parser.add_argument('--top_n', type=int, default=300)
    parser.add_argument('--rerank_top_n', type=int, default=10)
    parser.add_argument('--split', type=str, default=None, choices=['val', 'test'],
                        help='Dataset split to evaluate on (default: auto-detect)')
    parser.add_argument('--quantize_int8', action='store_true',
                        help='Apply INT8 quantization via bitsandbytes')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
