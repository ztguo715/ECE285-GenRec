"""
Scoped Whitened h1 Retrieval + Generative Reranking (Best of Both Worlds).

Pipeline:
  1. Encoder forward (ONCE) → encoder_hidden_states [B, Seq, 128]
  2. Decoder step 1 (using cached encoder) → h1 + digit1 logits
  3. Top-K digit1 from logits → scope down to ~K*96 candidate items
  4. Hybrid scoring: alpha * log_P(digit1) + (1-alpha) * whitened_cosine → Top-N (Stage 1)
  5. Generative Reranking with cached encoder → Final Top-10 (Stage 2)

Key insight: digit1 filtering removes noise candidates that fool the reranker,
while whitened h1 provides better ranking within the scoped set than Projector.

Usage:
  CUDA_VISIBLE_DEVICES=3 python Graph/ranking/hybrid_reranking_whitening_online_fast.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --top_k 40 --alpha 0.3 --top_n 300 --batch_size 32
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def compute_whitening_transform(vecs):
    """
    Compute ZCA Whitening Transform Matrix (W) and Mean (mu).
    vecs: [N, Dim] on device
    Returns: mu [Dim], W [Dim, Dim]
    """
    mu = vecs.mean(dim=0)
    centered = vecs - mu
    cov_matrix = torch.mm(centered.t(), centered) / (vecs.shape[0] - 1)
    U, S, V = torch.svd(cov_matrix)
    S = torch.clamp(S, min=1e-6)
    W = torch.mm(U, torch.diag(1.0 / torch.sqrt(S)))
    return mu, W


def generative_rerank_cached(model, encoder_hidden_states, encoder_attention_mask,
                              top_item_ids, item_id_to_tokens, device,
                              stage1_scores=None, beta=0.0):
    """
    Stage 2: Generative reranking using CACHED encoder hidden states.
    """
    B, N = top_item_ids.shape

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

    enc_hidden_expanded = encoder_hidden_states.unsqueeze(1).expand(
        -1, N, -1, -1
    ).reshape(B * N, encoder_hidden_states.size(1), -1)

    enc_mask_expanded = encoder_attention_mask.unsqueeze(1).expand(
        -1, N, -1
    ).reshape(B * N, -1)

    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            outputs = model.t5(
                encoder_outputs=(enc_hidden_expanded,),
                attention_mask=enc_mask_expanded,
                labels=decoder_tensor,
            )

    logits = outputs.logits  # [B*N, 4, vocab_size]
    log_probs = F.log_softmax(logits, dim=-1)

    gathered_log_probs = torch.gather(
        log_probs, -1, decoder_tensor.unsqueeze(-1)
    ).squeeze(-1)  # [B*N, 4]

    scores_flat = gathered_log_probs.sum(dim=1)  # [B*N]

    valid_mask_tensor = torch.tensor(valid_mask, device=device)
    scores_flat = scores_flat.masked_fill(~valid_mask_tensor, float('-inf'))

    gen_scores = scores_flat.view(B, N)  # [B, N]

    if beta > 0 and stage1_scores is not None:
        valid = gen_scores > float('-inf')

        g_min = gen_scores.masked_fill(~valid, float('inf')).min(dim=1, keepdim=True)[0]
        g_max = gen_scores.masked_fill(~valid, float('-inf')).max(dim=1, keepdim=True)[0]
        norm_gen = (gen_scores - g_min) / (g_max - g_min + 1e-6)
        norm_gen = norm_gen.masked_fill(~valid, float('-inf'))

        p_valid = stage1_scores > float('-inf')
        p_min = stage1_scores.masked_fill(~p_valid, float('inf')).min(dim=1, keepdim=True)[0]
        p_max = stage1_scores.masked_fill(~p_valid, float('-inf')).max(dim=1, keepdim=True)[0]
        norm_proj = (stage1_scores - p_min) / (p_max - p_min + 1e-6)
        norm_proj = norm_proj.masked_fill(~p_valid, 0.0)

        final_scores = norm_gen + beta * norm_proj
        final_scores = final_scores.masked_fill(~valid, float('-inf'))
    else:
        final_scores = gen_scores

    _, sort_indices = torch.sort(final_scores, dim=1, descending=True)
    reranked_item_ids = torch.gather(top_item_ids, 1, sort_indices)

    return reranked_item_ids


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"Scoped Whitened h1 Retrieval + Generative Reranking")
    print(f"{'='*60}")
    print(f"  Step 1: T5 digit1 Top-{args.top_k} coarse guidance")
    print(f"  Step 2: Whitened h1 scoped retrieval → Top-{args.top_n}")
    print(f"    Alpha: {args.alpha} (digit1 prob vs whitening sim)")
    print(f"  Step 3: Generative Rerank (Cached Encoder) → Top-{args.rerank_top_n}")
    print(f"  Beta (score fusion): {args.beta}")
    print(f"  Batch size: {args.batch_size}")
    print(f"{'='*60}\n")

    # ============================================================
    # Load Model
    # ============================================================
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

    # ============================================================
    # Build Whitened h1 Item Index + digit1 grouping
    # ============================================================
    print("Building whitened h1 item index with digit1 grouping...", flush=True)
    hs_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'item_mapping.json')

    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        item_mapping = json.load(f)

    # Collect all training h1 vectors for whitening transform
    all_h1_train = []
    for tensor in hs_dict.values():
        all_h1_train.append(tensor[:, 0, :])
    all_h1_train = torch.cat(all_h1_train, dim=0).to(device)
    print(f"  Training h1 vectors: {all_h1_train.shape}")

    mu_h1, W_h1 = compute_whitening_transform(all_h1_train)
    del all_h1_train
    print(f"  Whitening transform computed (mu norm={mu_h1.norm().item():.2f})")

    # Build per-digit1 group index
    # digit1_groups[d1] = {"item_ids": [item_idx, ...], "vecs": tensor [N_group, 128]}
    hs_idx_to_item_idx = {}
    hs_idx_to_digit1 = {}
    for idx_str, info in item_mapping.items():
        orig_id = info['original_id']
        if orig_id in item2id:
            hs_idx_to_item_idx[int(idx_str)] = item2id[orig_id] - 1
            hs_idx_to_digit1[int(idx_str)] = info['semantic_id'][0]

    digit1_items = defaultdict(list)    # d1 → list of item_idx
    digit1_vecs = defaultdict(list)     # d1 → list of whitened vec

    for hs_idx, tensor in hs_dict.items():
        if hs_idx not in hs_idx_to_item_idx:
            continue
        item_idx = hs_idx_to_item_idx[hs_idx]
        d1 = hs_idx_to_digit1[hs_idx]

        h1_raw = tensor[:, 0, :].to(device)
        h1_white = torch.mm(h1_raw - mu_h1, W_h1)
        item_rep = F.normalize(h1_white.mean(dim=0), dim=0)

        digit1_items[d1].append(item_idx)
        digit1_vecs[d1].append(item_rep)

    del hs_dict

    # Pack into padded tensors for fast batched lookup
    max_digit1_id = max(digit1_items.keys())
    num_digit1_groups = max_digit1_id + 1
    max_group_size = max(len(v) for v in digit1_items.values())

    group_vecs_tensor = torch.zeros(num_digit1_groups, max_group_size, 128, device=device)
    group_ids_tensor = torch.full((num_digit1_groups, max_group_size), -1, dtype=torch.long, device=device)
    group_masks_tensor = torch.zeros(num_digit1_groups, max_group_size, dtype=torch.bool, device=device)

    for d1 in digit1_items:
        n = len(digit1_items[d1])
        group_ids_tensor[d1, :n] = torch.tensor(digit1_items[d1], device=device)
        group_vecs_tensor[d1, :n, :] = torch.stack(digit1_vecs[d1])
        group_masks_tensor[d1, :n] = True

    total_items = sum(len(v) for v in digit1_items.values())
    print(f"  Item index built: {total_items} items in {len(digit1_items)} digit1 groups")
    print(f"  Max group size: {max_group_size}, avg: {total_items/len(digit1_items):.1f}")

    # ============================================================
    # DataLoader
    # ============================================================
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

    digit1_hits = 0
    stage1_recall = defaultdict(int)
    stage2_recall = defaultdict(int)
    test_ns_stage1 = [10, 50, 100, 200, 300]
    test_ns_stage2 = [1, 5, 10]
    total = 0

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            if args.test and batch_idx >= 5:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            labels = batch_on_device['labels']

            # ============================================================
            # Step 1: Encode ONCE + Decoder step 1 → h1 + digit1 logits
            # ============================================================
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                encoder_outputs = model.t5.encoder(
                    input_ids=batch_on_device['input_ids'],
                    attention_mask=batch_on_device['attention_mask'],
                    return_dict=True,
                )
            enc_hidden = encoder_outputs.last_hidden_state  # [B, Seq, 128]
            enc_attn_mask = batch_on_device['attention_mask']  # [B, Seq]

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs_s1 = model.t5(
                    encoder_outputs=(enc_hidden,),
                    attention_mask=enc_attn_mask,
                    labels=labels,
                    output_hidden_states=True,
                )
            h1 = outputs_s1.decoder_hidden_states[-1][:, 0, :].float()  # [B, 128]
            logits = outputs_s1.logits[:, 0, :].float()  # [B, vocab]
            B = h1.shape[0]

            # ============================================================
            # Step 2: Coarse guidance — Top-K digit1
            # ============================================================
            log_probs = F.log_softmax(logits, dim=-1)
            top_k_log_probs, top_k_digit1 = torch.topk(log_probs, args.top_k, dim=1)  # [B, K]
            K = args.top_k

            # ============================================================
            # Step 3: Scoped whitened h1 retrieval within digit1 groups
            #         with T5 digit1 probability weighting
            # ============================================================
            h1_white = torch.mm(h1 - mu_h1, W_h1)  # [B, 128]
            query = F.normalize(h1_white, dim=1)     # [B, 128]

            # Gather candidate vecs/ids from selected digit1 groups
            d1_flat = top_k_digit1.reshape(-1).clamp(0, num_digit1_groups - 1)  # [B*K]
            scoped_vecs = group_vecs_tensor[d1_flat]    # [B*K, max_group_size, 128]
            scoped_ids = group_ids_tensor[d1_flat]      # [B*K, max_group_size]
            scoped_mask = group_masks_tensor[d1_flat]    # [B*K, max_group_size]

            # Compute cosine similarity: query [B,128] → expand to [B*K, 128]
            query_exp = query.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)  # [B*K, 128]
            sim_scores = torch.bmm(
                query_exp.unsqueeze(1), scoped_vecs.transpose(1, 2)
            ).squeeze(1)  # [B*K, max_group_size]

            # Hybrid scoring: alpha * T5_log_prob(digit1) + (1-alpha) * whitening_sim
            # This ensures low-probability digit1 groups don't dominate via lucky cosine hits
            d1_log_probs_exp = top_k_log_probs.reshape(-1, 1).expand_as(sim_scores)  # [B*K, max_group_size]
            hybrid_scores = args.alpha * d1_log_probs_exp + (1 - args.alpha) * sim_scores

            # Mask invalid positions
            hybrid_scores = hybrid_scores.masked_fill(~scoped_mask, float('-inf'))

            # Flatten across all K groups per user → [B, K * max_group_size]
            hybrid_scores_user = hybrid_scores.view(B, -1)
            ids_user = scoped_ids.view(B, -1)

            # Top-N candidates
            top_n = min(args.top_n, hybrid_scores_user.shape[1])
            top_hybrid_scores, top_indices = torch.topk(hybrid_scores_user, top_n, dim=1)
            top_item_ids = torch.gather(ids_user, 1, top_indices)  # [B, top_n]

            # ============================================================
            # Step 4: Generative Reranking with CACHED Encoder (Stage 2)
            # ============================================================
            reranked_item_ids = generative_rerank_cached(
                model, enc_hidden, enc_attn_mask,
                top_item_ids, item_id_to_tokens, device,
                stage1_scores=top_hybrid_scores, beta=args.beta,
            )

            # ============================================================
            # Step 5: Recall computation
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
                    if n <= top_n and gt_item_idx in stage1_cpu[b, :n].tolist():
                        stage1_recall[n] += 1

                for n in test_ns_stage2:
                    if n <= args.rerank_top_n and gt_item_idx in stage2_cpu[b, :n].tolist():
                        stage2_recall[n] += 1

                total += 1

    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"Results ({total} samples)")
    print(f"{'='*60}")
    print(f"  Wall-clock time: {elapsed:.1f}s ({total/elapsed:.1f} samples/s)")
    print(f"  Digit1 Recall@{args.top_k}: {digit1_hits/total:.4f}")

    print(f"\n  Stage 1 (Scoped whitened h1, digit1 Top-{args.top_k}, α={args.alpha}):")
    for n in test_ns_stage1:
        if n <= args.top_n:
            print(f"    Recall@{n}: {stage1_recall[n]/total:.4f} ({stage1_recall[n]}/{total})")

    fusion_str = f", Score Fusion β={args.beta}" if args.beta > 0 else ""
    print(f"\n  Stage 2 (Generative Rerank, Cached Encoder{fusion_str}):")
    for n in test_ns_stage2:
        if n <= args.rerank_top_n:
            print(f"    Recall@{n}: {stage2_recall[n]/total:.4f} ({stage2_recall[n]}/{total})")

    print(f"\n  Reference: TIGER beam search Recall@10 ≈ 0.0606")
    print(f"  Reference: Projector Stage 1 R@300 = 0.1795, Stage 2 R@10 = 0.0600")
    print(f"  Reference: Full-library whitened h1 R@300 = 0.1845, Stage 2 R@10 = 0.0511")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Scoped Whitened h1 Retrieval + Generative Reranking')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--top_k', type=int, default=40,
                        help='Number of digit1 groups for coarse guidance')
    parser.add_argument('--alpha', type=float, default=0.3,
                        help='Stage 1 hybrid weight: alpha * log_P(digit1) + (1-alpha) * whitening_sim')
    parser.add_argument('--beta', type=float, default=0.0,
                        help='Score fusion weight for whitening sim in Stage 2 (0=pure generative)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--top_n', type=int, default=300)
    parser.add_argument('--rerank_top_n', type=int, default=10)
    parser.add_argument('--split', type=str, default=None, choices=['val', 'test'])
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
