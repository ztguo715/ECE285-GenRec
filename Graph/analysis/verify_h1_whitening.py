"""
Enhanced h1 Retrieval Baseline (Whitening)
改进 1: 白化 (Whitening / ZCA)

原理：
- Centering 只解决了"原点偏移"问题
- Whitening 解决"形状扁平"问题（各向异性）
- 通过 SVD 分解协方差矩阵，将椭球体变为正球体
"""
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# Add parent directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from genrec.pipeline import Pipeline

def compute_whitening_transform(vecs):
    """
    Compute Whitening Transform Matrix (W) and Mean (mu)
    vecs: [N, Dim]
    Returns: mu, W
    """
    # 1. Compute Mean
    mu = vecs.mean(dim=0)
    cov = vecs - mu
    
    # 2. Compute Covariance Matrix: (X-u)^T (X-u) / N
    cov_matrix = torch.mm(cov.t(), cov) / (vecs.shape[0] - 1)
    
    # 3. SVD Decomposition: Sigma = U * S * U^T
    # We want W = U * S^(-1/2)
    U, S, V = torch.svd(cov_matrix)
    
    # Numerical stability check
    S = torch.clamp(S, min=1e-6)
    W = torch.mm(U, torch.diag(1.0 / torch.sqrt(S)))
    
    return mu, W

def apply_whitening(vecs, mu, W):
    """
    Apply whitening: y = (x - mu) * W
    """
    return torch.mm(vecs - mu, W)

def main():
    print("=" * 80)
    print("Enhanced h1 Retrieval Baseline (Whitening)")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Data (Hidden States)
    # -------------------------------------------------
    print("\n[Step 1] Loading hidden states...")
    hs_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'item_mapping.json')
    hs_dict = torch.load(hs_path, map_location='cpu')
    with open(mapping_path) as f:
        item_mapping = json.load(f)

    id_to_idx = {info['original_id']: int(idx) for idx, info in item_mapping.items()}
    print(f"  Loaded {len(hs_dict)} items")

    # 2. Train Whitening Matrix (Using ALL Training Data)
    # -------------------------------------------------
    print("\n[Step 2] Computing Whitening Transform from Training Data...")
    all_h1 = []
    for tensor in hs_dict.values():
        all_h1.append(tensor[:, 0, :]) # h1 only
    
    # Use GPU for SVD if possible
    train_vecs = torch.cat(all_h1, dim=0).to(device)
    print(f"  Training vectors: {train_vecs.shape}")
    
    # Compute mu and W
    mu, W = compute_whitening_transform(train_vecs)
    
    print(f"  Mean shape: {mu.shape}")
    print(f"  Transform shape: {W.shape}")
    print(f"  Mean norm: {mu.norm().item():.2f}")
    
    # 3. Build Index (Whitened Item Representations)
    # -------------------------------------------------
    print("\n[Step 3] Building Whitened Index...")
    item_indices = []
    item_vecs = []
    
    for idx_str, tensor in tqdm(hs_dict.items(), desc="Indexing"):
        tensor = tensor.to(device)
        h1_raw = tensor[:, 0, :]
        
        # Apply Whitening: (h - mu) * W
        h1_white = apply_whitening(h1_raw, mu, W)
        
        # Mean Pooling -> Normalize
        item_rep = h1_white.mean(dim=0)
        item_rep = F.normalize(item_rep, dim=0)
        
        item_indices.append(int(idx_str))
        item_vecs.append(item_rep)
        
    item_matrix = torch.stack(item_vecs)
    item_idx_to_row = {idx: i for i, idx in enumerate(item_indices)}
    
    print(f"  Index built: {item_matrix.shape}")

    # 4. Evaluation Loop
    # -------------------------------------------------
    print("\n[Step 4] Loading Model for Test Set Inference...")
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
    
    test_loader = DataLoader(
        pipeline.tokenized_datasets['test'], 
        batch_size=128, shuffle=False,
        collate_fn=pipeline.tokenizer.collate_fn['test'], num_workers=4
    )
    print(f"  Test samples: {len(pipeline.tokenized_datasets['test'])}")

    ks = [1, 5, 10, 20, 50, 100]
    hits = {k: 0 for k in ks}
    total = 0
    skipped = 0
    
    # Pre-build token map for speed
    token_map = {}
    for item_str, tokens in pipeline.tokenizer.item2tokens.items():
        if item_str in id_to_idx:
            token_map[tokens] = id_to_idx[item_str]

    print("\n[Step 5] Evaluating...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            # Identify GT
            gt_rows = []
            valid_mask = []
            labels_cpu = labels.cpu().tolist()
            for i in range(len(labels_cpu)):
                tokens = tuple(labels_cpu[i][:4])
                if tokens in token_map and token_map[tokens] in item_idx_to_row:
                    gt_rows.append(item_idx_to_row[token_map[tokens]])
                    valid_mask.append(True)
                else:
                    gt_rows.append(-1)
                    valid_mask.append(False)
            
            if not any(valid_mask):
                skipped += len(valid_mask)
                continue

            # Forward
            enc_out = model.t5.encoder(input_ids=input_ids, attention_mask=attention_mask)
            dec_in = torch.zeros((input_ids.shape[0], 1), dtype=torch.long, device=device)
            dec_out = model.t5.decoder(
                input_ids=dec_in, 
                encoder_hidden_states=enc_out.last_hidden_state,
                encoder_attention_mask=attention_mask
            )
            h1_query = dec_out.last_hidden_state[:, 0, :]
            
            # Apply Whitening to Query
            h1_query_white = apply_whitening(h1_query, mu, W)
            h1_query_white = F.normalize(h1_query_white, dim=1)
            
            # Retrieval
            scores = torch.mm(h1_query_white, item_matrix.t())
            
            # Calc Recall
            for i, valid in enumerate(valid_mask):
                if not valid:
                    skipped += 1
                    continue
                gt_row = gt_rows[i]
                rank = (scores[i] > scores[i, gt_row]).sum().item() + 1
                for k in ks:
                    if rank <= k: hits[k] += 1
                total += 1

    # 5. Report
    # -------------------------------------------------
    print(f"\n\n" + "=" * 80)
    print("RESULTS: Whitened h1 Direct Retrieval")
    print("=" * 80)
    print(f"Total samples: {total}")
    print(f"Skipped: {skipped}\n")
    
    for k in ks:
        print(f"Recall@{k:<3}: {hits[k]/total:.4f}")
    
    print("\n" + "=" * 80)
    print("Comparison")
    print("=" * 80)
    print("Baseline (Centered h1):  R@10 = 0.0149")
    print("TIGER Beam Search:       R@10 = 0.0606")
    print(f"Whitened h1:             R@10 = {hits[10]/total:.4f}")
    
    improvement = (hits[10]/total) / 0.0149
    print(f"\nImprovement over Centered: {improvement:.2f}x")

if __name__ == '__main__':
    main()
