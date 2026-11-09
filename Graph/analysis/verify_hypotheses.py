"""
Three hypotheses to verify:

1. Does longer input sequence produce more discriminative h1?
   - Group training samples by input seq length, compare centered h1 gap

2. When input seq is the same, how much does ID1 affect h2?
   - Find users with multiple ground truth items (different targets, same history prefix)
   - Or: manually construct batches with same input_ids but different decoder digit1
   - Compare h2 vectors when only digit1 changes vs when user context changes

3. Implication: skip h1 KNN, let TIGER decode digit1 normally (beam search step 1),
   then for each of the top-b digit1 candidates, compute h2 and do KNN from h2 onward.
"""

import os
import sys
import json
import random
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def load_model():
    sem_ids_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', 'downloaded_models', 'semantic_ids',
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
    return pipeline


def part1_seq_length_effect(pipeline):
    """
    Group training samples by input seq length.
    For short (<=3 items) vs long (>=10 items) sequences,
    compare centered h1 intra/inter-item similarity.
    """
    print("\n" + "=" * 70)
    print("PART 1: Does longer input seq produce more discriminative h1?")
    print("=" * 70)

    model = pipeline.model
    model.eval()
    device = pipeline.config['device']
    model.to(device)
    tokenizer = pipeline.tokenizer
    n_digit = tokenizer.n_digit

    train_dataset = pipeline.tokenized_datasets['train']
    train_dataloader = DataLoader(
        train_dataset, batch_size=256, shuffle=False,
        collate_fn=tokenizer.collate_fn['train'],
    )

    # Build reverse mapping
    tokens_to_item_idx = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str in pipeline.raw_dataset.item2id:
            idx = pipeline.raw_dataset.item2id[item_str] - 1
            tokens_to_item_idx[token_tuple] = idx

    # Collect h1 grouped by seq length
    # seq length = number of non-padding, non-eos, non-user tokens in input_ids
    # Actually: attention_mask sum - 2 (user token + eos) gives number of item tokens,
    # then / n_digit gives number of items
    short_h1 = defaultdict(list)  # item_idx -> list of h1 vectors (short seq)
    long_h1 = defaultdict(list)   # item_idx -> list of h1 vectors (long seq)

    with torch.no_grad():
        for batch_idx, batch in enumerate(train_dataloader):
            if batch_idx >= 200:  # enough samples
                break

            batch_dev = {k: v.to(device) for k, v in batch.items()}
            outputs = model.t5(
                input_ids=batch_dev['input_ids'],
                attention_mask=batch_dev['attention_mask'],
                labels=batch_dev['labels'],
                output_hidden_states=True,
            )

            last_hs = outputs.decoder_hidden_states[-1][:, 0, :].cpu()  # h1: [B, 128]
            labels = batch_dev['labels'].cpu()
            attn_mask = batch['attention_mask']

            for i in range(last_hs.shape[0]):
                # Compute seq length (number of items in history)
                n_tokens = attn_mask[i].sum().item() - 2  # subtract user token + eos
                n_items = n_tokens // n_digit

                label_tokens = tuple(labels[i, :n_digit].tolist())
                item_idx = tokens_to_item_idx.get(label_tokens)
                if item_idx is None:
                    continue

                if n_items <= 3:
                    short_h1[item_idx].append(last_hs[i])
                elif n_items >= 10:
                    long_h1[item_idx].append(last_hs[i])

    print(f"  Short seq (<=3 items): {sum(len(v) for v in short_h1.values())} samples, "
          f"{len(short_h1)} items")
    print(f"  Long seq (>=10 items): {sum(len(v) for v in long_h1.values())} samples, "
          f"{len(long_h1)} items")

    # Compute centered similarity for each group
    for group_name, group_data in [("SHORT (<=3 items)", short_h1), ("LONG (>=10 items)", long_h1)]:
        # Compute global mean for this group
        all_vecs = []
        for vecs in group_data.values():
            all_vecs.extend(vecs)
        if len(all_vecs) < 10:
            print(f"\n  {group_name}: too few samples, skipping")
            continue
        all_vecs_t = torch.stack(all_vecs)
        global_mean = all_vecs_t.mean(dim=0)

        # Items with >= 5 contexts in this group
        multi_items = {k: v for k, v in group_data.items() if len(v) >= 5}
        if len(multi_items) < 5:
            print(f"\n  {group_name}: only {len(multi_items)} items with >=5 contexts, "
                  f"need at least 5, skipping")
            continue

        sampled_items = list(multi_items.items())[:10]

        # Intra-item centered similarity
        intra_sims = []
        for idx, vecs in sampled_items:
            t = torch.stack(vecs) - global_mean
            t_norm = F.normalize(t, dim=1)
            sim = torch.mm(t_norm, t_norm.t())
            n = t.shape[0]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            intra_sims.extend(sim[mask].tolist())

        # Inter-item centered similarity
        inter_sims = []
        for i in range(len(sampled_items)):
            for j in range(i+1, len(sampled_items)):
                vi = torch.stack(sampled_items[i][1])[:20] - global_mean
                vj = torch.stack(sampled_items[j][1])[:20] - global_mean
                vi_n = F.normalize(vi, dim=1)
                vj_n = F.normalize(vj, dim=1)
                cross = torch.mm(vi_n, vj_n.t())
                inter_sims.extend(cross.flatten().tolist())

        intra_arr = np.array(intra_sims)
        inter_arr = np.array(inter_sims)
        print(f"\n  {group_name}:")
        print(f"    Centered h1 intra-item sim: mean={intra_arr.mean():.4f}")
        print(f"    Centered h1 inter-item sim: mean={inter_arr.mean():.4f}")
        print(f"    Gap: {intra_arr.mean() - inter_arr.mean():.4f}")


def part2_id1_effect_on_h2(pipeline):
    """
    For the same encoder input (same user history), manually feed different digit1
    to the decoder, and see how h2 changes.

    Compare:
    A) h2 variation when ONLY digit1 changes (same user context)
    B) h2 variation when ONLY user context changes (same digit1)
    """
    print("\n" + "=" * 70)
    print("PART 2: How much does digit1 affect h2? (same user context)")
    print("=" * 70)

    model = pipeline.model
    model.eval()
    device = pipeline.config['device']
    tokenizer = pipeline.tokenizer

    train_dataset = pipeline.tokenized_datasets['train']
    train_dataloader = DataLoader(
        train_dataset, batch_size=1, shuffle=False,
        collate_fn=tokenizer.collate_fn['train'],
    )

    # Get a few sample inputs (different users)
    sample_inputs = []
    for batch_idx, batch in enumerate(train_dataloader):
        if batch_idx >= 20:
            break
        # Only keep users with reasonable seq length
        n_tokens = batch['attention_mask'][0].sum().item() - 2
        n_items = n_tokens // tokenizer.n_digit
        if n_items >= 5:
            sample_inputs.append(batch)
            if len(sample_inputs) >= 5:
                break

    if len(sample_inputs) < 2:
        print("  Not enough samples with long sequences, skipping")
        return

    # Pick a range of digit1 values to test
    # Use the 10 most common digit1 values
    test_digit1_values = list(range(1, 51, 5))  # 10 different digit1 tokens
    print(f"  Testing {len(test_digit1_values)} different digit1 values")
    print(f"  Using {len(sample_inputs)} different user contexts")

    # Experiment A: Fix user context, vary digit1
    # For each user, run decoder with different digit1 values, collect h2
    print(f"\n  --- Experiment A: SAME user context, DIFFERENT digit1 ---")
    per_user_h2s = []  # list of [n_digit1_values, 128] tensors

    for user_idx, batch in enumerate(sample_inputs):
        batch_dev = {k: v.to(device) for k, v in batch.items()}

        # Get encoder outputs once
        with torch.no_grad():
            encoder_outputs = model.t5.get_encoder()(
                input_ids=batch_dev['input_ids'],
                attention_mask=batch_dev['attention_mask'],
                return_dict=True,
            )

        h2_for_this_user = []
        for d1 in test_digit1_values:
            # decoder_input_ids = [decoder_start_token=0, digit1]
            decoder_input_ids = torch.tensor([[0, d1]], device=device)
            with torch.no_grad():
                outputs = model.t5(
                    encoder_outputs=encoder_outputs,
                    attention_mask=batch_dev['attention_mask'],
                    decoder_input_ids=decoder_input_ids,
                    output_hidden_states=True,
                )
            # h2 = last decoder layer, position 1 (after seeing [0, digit1])
            h2 = outputs.decoder_hidden_states[-1][:, -1, :].squeeze(0).cpu()  # [128]
            h2_for_this_user.append(h2)

        h2_stack = torch.stack(h2_for_this_user)  # [n_digit1, 128]
        per_user_h2s.append(h2_stack)

        # Pairwise cosine sim of h2 when changing digit1 (same user)
        h2_norm = F.normalize(h2_stack, dim=1)
        sim = torch.mm(h2_norm, h2_norm.t())
        n = h2_stack.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        sims = sim[mask]
        print(f"    User {user_idx}: h2 cosine sim (varying digit1) "
              f"mean={sims.mean():.4f}, min={sims.min():.4f}, max={sims.max():.4f}")

    # Experiment B: Fix digit1, vary user context
    print(f"\n  --- Experiment B: DIFFERENT user context, SAME digit1 ---")
    for d1_idx, d1 in enumerate(test_digit1_values[:3]):  # test 3 digit1 values
        h2_across_users = []
        for user_idx, batch in enumerate(sample_inputs):
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                encoder_outputs = model.t5.get_encoder()(
                    input_ids=batch_dev['input_ids'],
                    attention_mask=batch_dev['attention_mask'],
                    return_dict=True,
                )
                decoder_input_ids = torch.tensor([[0, d1]], device=device)
                outputs = model.t5(
                    encoder_outputs=encoder_outputs,
                    attention_mask=batch_dev['attention_mask'],
                    decoder_input_ids=decoder_input_ids,
                    output_hidden_states=True,
                )
            h2 = outputs.decoder_hidden_states[-1][:, -1, :].squeeze(0).cpu()
            h2_across_users.append(h2)

        h2_stack = torch.stack(h2_across_users)
        h2_norm = F.normalize(h2_stack, dim=1)
        sim = torch.mm(h2_norm, h2_norm.t())
        n = h2_stack.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        sims = sim[mask]
        print(f"    digit1={d1}: h2 cosine sim (varying user) "
              f"mean={sims.mean():.4f}, min={sims.min():.4f}, max={sims.max():.4f}")

    # Summary comparison
    print(f"\n  --- Summary ---")
    # Average h2 similarity when digit1 varies (same user) vs user varies (same digit1)
    vary_d1_sims = []
    for h2_stack in per_user_h2s:
        h2_norm = F.normalize(h2_stack, dim=1)
        sim = torch.mm(h2_norm, h2_norm.t())
        n = h2_stack.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        vary_d1_sims.extend(sim[mask].tolist())
    print(f"    Avg h2 sim when digit1 VARIES (same user): {np.mean(vary_d1_sims):.4f}")
    print(f"    → digit1 对 h2 的影响: 相似度越低 = digit1 影响越大")
    print(f"    → 如果这个值远低于 intra-item h2 sim (0.87), "
          f"说明 digit1 是 h2 区分度的主要来源")


def main():
    print("Initializing model...")
    pipeline = load_model()

    part1_seq_length_effect(pipeline)
    part2_id1_effect_on_h2(pipeline)

    print("\n" + "=" * 70)
    print("PART 3: Implication for inference strategy")
    print("=" * 70)
    print("""
  If PART 2 confirms that digit1 dominates h2 discriminability:

  Proposed strategy: "Decode-1 + Lookup-rest"
    Step 1: Run FULL autoregressive beam search for digit1 only
            - Input user context → Encoder
            - Decoder generates top-b digit1 candidates (b = beam_size = 50)
            - This is just 1 decoder forward pass, very fast

    Step 2: For each of the b digit1 candidates, compute h2
            - decoder_input_ids = [0, digit1_candidate]
            - 1 more decoder forward pass (batched for all b candidates)
            - Get b h2 vectors, each 128-dim

    Step 3: KNN search with each h2 in pre-built HNSW index
            - Each h2 retrieves top-k nearest neighbors
            - Total candidates: b * k

    Step 4: Follow graph edges from h2 nodes to h3 → h4 → item
            - No more GPU computation needed
            - Just graph traversal

  Compared to original proposal (start KNN from h1):
    - 1 extra decoder pass (for digit1), but only 1 step
    - Much better recall because h2 has centered gap 0.87 vs h1's 0.33
    - Still eliminates steps 2-4 of autoregressive decoding
""")


if __name__ == '__main__':
    main()
