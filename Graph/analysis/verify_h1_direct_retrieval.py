"""
Direct h1 Retrieval Experiment (TEST SET - Optimized)
验证：能否直接用 h1 (第一层 hidden state) 检索最终 Item？

对比：TIGER Beam Search Recall@10 ≈ 0.06
"""
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from genrec.pipeline import Pipeline

def main():
    print("=" * 80)
    print("Direct h1 Retrieval Experiment (TEST SET - Batched)")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Item Index
    # -------------------------------------------------
    print("\n[Step 1] Loading Item Index...")
    hs_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'item_mapping.json')
    
    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        item_mapping = json.load(f)

    # Build mapping: original_id -> item_idx (int)
    id_to_idx = {}
    for idx_str, info in item_mapping.items():
        id_to_idx[info['original_id']] = int(idx_str)

    # Compute Global Mean & Build Index Matrix
    print("  Computing centers and building matrix...")
    all_h1 = []
    item_indices = []
    item_vecs = []
    
    # Collect all h1 to compute global mean
    for tensor in hs_dict.values():
        all_h1.append(tensor[:, 0, :])
    all_h1_cat = torch.cat(all_h1, dim=0)
    global_mean = all_h1_cat.mean(dim=0).to(device)
    
    # Build per-item vector (Mean of centered h1)
    for idx_str, tensor in tqdm(hs_dict.items(), desc="Indexing"):
        tensor = tensor.to(device)
        # Center -> Mean -> Normalize
        centered = tensor[:, 0, :] - global_mean
        item_rep = centered.mean(dim=0)
        item_rep = F.normalize(item_rep, dim=0)
        
        item_indices.append(int(idx_str))
        item_vecs.append(item_rep)
        
    item_matrix = torch.stack(item_vecs) # [N_items, 128]
    # Mapping from item_idx (int) to matrix row index
    item_idx_to_row = {idx: i for i, idx in enumerate(item_indices)}
    
    print(f"  Index built: {item_matrix.shape}")

    # 2. Load Model & Data
    # -------------------------------------------------
    print("\n[Step 2] Loading TIGER Model...")
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        'AmazonReviews2023-Musical_Instruments_sentence-t5-base_256,256,256,256.sem_ids'
    )
    checkpoint_path = 'downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth'
    
    pipeline = Pipeline(
        model_name='TIGER', 
        dataset_name='AmazonReviews2023',
        checkpoint_path=os.path.abspath(checkpoint_path),
        config_dict={'category': 'Musical_Instruments', 'custom_sem_ids_path': os.path.abspath(sem_ids_path)},
    )
    model = pipeline.model
    model.eval()
    model.to(device)
    
    # Use Test Set
    test_dataset = pipeline.tokenized_datasets['test']
    test_loader = DataLoader(
        test_dataset, 
        batch_size=128, # Batched inference!
        shuffle=False,
        collate_fn=pipeline.tokenizer.collate_fn['test'],
        num_workers=4
    )
    print(f"  Test samples: {len(test_dataset)}")

    # 3. Evaluate
    # -------------------------------------------------
    print("\n[Step 3] Evaluating...")
    
    ks = [1, 5, 10, 20, 50, 100]
    hits = {k: 0 for k in ks}
    total = 0
    skipped = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'] # GT item tokens
            
            # Identify GT item indices
            gt_row_indices = []
            valid_mask = [] # To filter out items not in index
            
            # Map labels back to item IDs
            # This part is a bit tricky because we need original_ids
            # We will use the 'labels' to find the item in tokenizer map? No, slow.
            # Faster: The dataset object usually has the raw item ID or we can reverse lookup
            
            # HACK: For speed, let's assume we can get item_idx from labels via pipeline
            # The 'labels' are token IDs. We need to match them to our item_index.
            # Let's iterate batch on CPU to find GT indices
            batch_gt_ids = []
            
            # Reconstruct tokens to item_idx
            # Since we don't have direct access here, we might need a reverse map
            # Let's build a quick token_tuple -> item_idx map
            if not hasattr(main, 'token_map'):
                main.token_map = {}
                for item_str, tokens in pipeline.tokenizer.item2tokens.items():
                    if item_str in id_to_idx:
                        main.token_map[tokens] = id_to_idx[item_str]
            
            labels_cpu = labels.cpu().tolist()
            for i in range(len(labels_cpu)):
                tokens = tuple(labels_cpu[i][:4]) # First 4 tokens
                if tokens in main.token_map:
                    idx = main.token_map[tokens]
                    if idx in item_idx_to_row:
                        gt_row_indices.append(item_idx_to_row[idx])
                        valid_mask.append(True)
                    else:
                        gt_row_indices.append(-1)
                        valid_mask.append(False)
                else:
                    gt_row_indices.append(-1)
                    valid_mask.append(False)
            
            # If no valid items in batch, skip computation
            if not any(valid_mask):
                skipped += len(valid_mask)
                continue

            # Model Forward
            # 1. Encoder
            encoder_outputs = model.t5.encoder(input_ids=input_ids, attention_mask=attention_mask)
            
            # 2. Decoder Step 1 (h1)
            # Create decoder_input_ids [B, 1] with zeros
            decoder_input_ids = torch.zeros((input_ids.shape[0], 1), dtype=torch.long, device=device)
            
            decoder_outputs = model.t5.decoder(
                input_ids=decoder_input_ids,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask
            )
            
            h1_batch = decoder_outputs.last_hidden_state[:, 0, :] # [B, 128]
            
            # Center & Normalize
            query_batch = h1_batch - global_mean
            query_batch = F.normalize(query_batch, dim=1)
            
            # Retrieval (Matrix Multiply)
            # [B, 128] @ [N, 128].T -> [B, N]
            scores = torch.mm(query_batch, item_matrix.t())
            
            # Calculate Rank
            # For each valid sample in batch
            for i, is_valid in enumerate(valid_mask):
                if not is_valid:
                    skipped += 1
                    continue
                
                gt_row = gt_row_indices[i]
                sample_scores = scores[i]
                
                # Get rank of GT
                # Count how many items have score > gt_score
                gt_score = sample_scores[gt_row]
                rank = (sample_scores > gt_score).sum().item() + 1
                
                for k in ks:
                    if rank <= k:
                        hits[k] += 1
                total += 1

    # 4. Report
    # -------------------------------------------------
    print(f"\n\n" + "=" * 80)
    print("RESULTS: Direct h1 Retrieval (TEST SET)")
    print("=" * 80)
    print(f"Total samples: {total}")
    print(f"Skipped: {skipped}")
    
    for k in ks:
        print(f"Recall@{k:<3}: {hits[k]/total:.4f}")
        
    print("\nBaseline: TIGER Recall@10 ≈ 0.0606")

if __name__ == '__main__':
    main()
