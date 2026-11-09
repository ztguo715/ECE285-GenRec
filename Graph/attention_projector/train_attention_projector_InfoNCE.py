"""
Train Attention-Aware Projector with Global InfoNCE Loss.

Key Change:
  Instead of regression (MSE/Cosine), we use Contrastive Learning.
  We maintain a fixed "Item Bank" of all 24k items' V_item vectors.
  The model must classify the correct item ID out of 24k candidates.

  Loss = CrossEntropy( Normalize(Pred) @ Normalize(ItemBank).T / Temp )

Usage:
  python Graph/attention_projector/train_attention_projector.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth \
    --temperature 0.1 --batch_size 256
"""

import argparse
import json
import os
import sys
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


# ============================================================
# Model
# ============================================================

class AttentionAwareProjector(nn.Module):
    """
    Cross-Attention Projector: attends to full encoder sequence.
    """

    def __init__(self, embedding_weight, h1_dim=128, embed_dim=128,
                 d_model=128, num_heads=4, ffn_dim=512, dropout=0.1):
        super().__init__()
        # Frozen T5 embedding
        self.embedding = nn.Embedding.from_pretrained(embedding_weight, freeze=True)

        # Project query: concat(h1, d1_emb) → d_model
        self.query_proj = nn.Linear(h1_dim + embed_dim, d_model)

        # Cross-Attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            batch_first=True, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h1, digit1_ids, encoder_seq, encoder_mask=None):
        """
        Args:
            h1: [B, 128]
            digit1_ids: [B]
            encoder_seq: [B, max_seq_len, 128]
            encoder_mask: [B, max_seq_len] bool, True = PADDING
        Returns:
            [B, 128] (Un-normalized predicted V_item)
        """
        with torch.no_grad():
            d1_emb = self.embedding(digit1_ids)  # [B, 128]

        # Query: [B, 1, d_model]
        query = self.query_proj(torch.cat([h1, d1_emb], dim=1)).unsqueeze(1)

        # Cross-Attention: Q attends to encoder sequence
        attn_out, _ = self.cross_attn(
            query, encoder_seq, encoder_seq,
            key_padding_mask=encoder_mask
        )

        # Residual + Norm
        x = self.norm1(query + attn_out)  # [B, 1, d_model]

        # FFN + Residual + Norm
        x = x.squeeze(1)  # [B, d_model]
        x = self.norm2(x + self.ffn(x))

        return x


# ============================================================
# Dataset
# ============================================================

class AttentionDataset(Dataset):
    """Each sample: (h1, encoder_seq, v_item, digit1_id, item_dense_id)"""

    def __init__(self, h1_list, enc_seq_list, v_item_list, digit1_list, dense_id_list):
        self.h1_list = h1_list
        self.enc_seq_list = enc_seq_list
        self.v_item_list = v_item_list
        self.digit1_list = digit1_list
        self.dense_id_list = dense_id_list  # Target Class Index (0 ~ N_items-1)

    def __len__(self):
        return len(self.h1_list)

    def __getitem__(self, idx):
        return (self.h1_list[idx], self.enc_seq_list[idx],
                self.v_item_list[idx], self.digit1_list[idx],
                self.dense_id_list[idx])


def collate_fn(batch):
    """Custom collate: pad encoder sequences."""
    h1s, enc_seqs, v_items, d1s, dense_ids = zip(*batch)

    h1 = torch.stack(h1s)  # [B, 128]
    v_item = torch.stack(v_items)  # [B, 128]
    d1 = torch.tensor(d1s, dtype=torch.long)  # [B]
    dense_ids = torch.tensor(dense_ids, dtype=torch.long) # [B]

    # Pad encoder sequences
    padded_enc = pad_sequence(enc_seqs, batch_first=True)  # [B, max_seq_len, 128]

    # Create padding mask
    seq_lens = torch.tensor([s.shape[0] for s in enc_seqs])
    max_len = padded_enc.shape[1]
    enc_mask = torch.arange(max_len).unsqueeze(0) >= seq_lens.unsqueeze(1)  # [B, max_len]

    return h1, padded_enc, enc_mask, v_item, d1, dense_ids


# ============================================================
# Loss (InfoNCE)
# ============================================================

def info_nce_loss(pred, target_ids, item_bank, temperature=0.1):
    """
    Global Contrastive Loss.
    
    Args:
        pred: [B, 128] - Predicted vectors from projector
        target_ids: [B] - Ground truth item indices (0 ~ N_items-1)
        item_bank: [N_items, 128] - Fixed bank of all item representations
        temperature: float - Softmax temperature
    
    Returns:
        CrossEntropyLoss
    """
    # 1. Normalize predictions and bank (Cosine Similarity)
    pred_norm = F.normalize(pred, dim=1)        # [B, 128]
    bank_norm = F.normalize(item_bank, dim=1)   # [N_items, 128]
    
    # 2. Compute full logits: [B, N_items]
    # Matrix multiplication is very fast on GPU even for 24k items
    logits = torch.matmul(pred_norm, bank_norm.T) 
    
    # 3. Apply temperature
    logits = logits / temperature
    
    # 4. Standard Classification Loss
    # The model must classify the user context into the correct item ID
    return F.cross_entropy(logits, target_ids)


# ============================================================
# Data Preparation
# ============================================================

def prepare_data(hs_path, enc_seq_path, mapping_path):
    print("Loading hidden_states.pt...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu', weights_only=False)
    
    print("Loading encoder_sequences.pt...", flush=True)
    enc_seq_dict = torch.load(enc_seq_path, map_location='cpu', weights_only=False)

    with open(mapping_path) as f:
        mapping = json.load(f)

    # 1. Compute V_item targets
    item_c3_mean = {}
    item_digit1 = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx not in hs_dict:
            continue
        item_c3_mean[idx] = hs_dict[idx][:, 2, :].mean(dim=0)  # [128]
        item_digit1[idx] = info['semantic_id'][0]

    d1_groups = defaultdict(list)
    for idx, d1 in item_digit1.items():
        d1_groups[d1].append(item_c3_mean[idx])

    digit1_means = {}
    for d1, vecs in d1_groups.items():
        digit1_means[d1] = torch.stack(vecs).mean(dim=0)

    # V_item = C3_mean - μ_d1
    item_v = {}
    for idx in item_c3_mean:
        item_v[idx] = item_c3_mean[idx] - digit1_means[item_digit1[idx]]

    # 2. Build Dense Item Bank & Mapping
    # We need a continuous index 0..N-1 for CrossEntropy
    print("Building Global Item Bank...", flush=True)
    sorted_item_idxs = sorted(list(item_v.keys()))
    raw2dense = {raw_id: i for i, raw_id in enumerate(sorted_item_idxs)}
    
    # item_bank tensor: [N_items, 128]
    # This will be loaded to GPU once
    item_bank_list = [item_v[raw_id] for raw_id in sorted_item_idxs]
    item_bank = torch.stack(item_bank_list)
    print(f"  Item Bank Shape: {item_bank.shape}", flush=True)

    # 3. Expand to per-sample
    print("Expanding to per-sample...", flush=True)
    h1_list, enc_seq_list, v_item_list, d1_list, dense_id_list = [], [], [], [], []
    skipped = 0

    for idx in hs_dict:
        if idx not in item_v or idx not in enc_seq_dict:
            skipped += 1
            continue
        
        dense_id = raw2dense[idx] # Target class for this item
        target_v = item_v[idx]
        target_d1 = item_digit1[idx]

        n_hs = hs_dict[idx].shape[0]
        n_enc = len(enc_seq_dict[idx])
        n_ctx = min(n_hs, n_enc)

        for ctx_i in range(n_ctx):
            h1_list.append(hs_dict[idx][ctx_i, 0, :])
            enc_seq_list.append(enc_seq_dict[idx][ctx_i])
            v_item_list.append(target_v) # Kept for cos_sim monitoring
            d1_list.append(target_d1)
            dense_id_list.append(dense_id)

    print(f"  {len(h1_list)} samples ({skipped} items skipped)", flush=True)
    return h1_list, enc_seq_list, v_item_list, d1_list, dense_id_list, item_bank, raw2dense, item_v, digit1_means


# ============================================================
# Training
# ============================================================

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    base = os.path.join(os.path.dirname(__file__), '..')
    hs_path = os.path.join(base, 'hidden_states', 'hidden_states.pt')
    enc_seq_path = os.path.join(base, 'hidden_states', 'encoder_sequences.pt')
    mapping_path = os.path.join(base, 'hidden_states', 'item_mapping.json')
    output_dir = os.path.dirname(__file__)

    # Load T5 embedding
    checkpoint_path = os.path.abspath(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    embedding_weight = ckpt['t5.shared.weight']
    del ckpt

    # Prepare data
    h1_l, enc_l, v_l, d1_l, id_l, item_bank, raw2dense, item_v_dict, d1_means = \
        prepare_data(hs_path, enc_seq_path, mapping_path)
    
    # Move Item Bank to Device (Fixed Prototypes)
    item_bank = item_bank.to(device)
    print("Item bank loaded to GPU.", flush=True)

    # Split
    N = len(h1_l)
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = AttentionDataset(
        [h1_l[i] for i in train_idx], [enc_l[i] for i in train_idx],
        [v_l[i] for i in train_idx], [d1_l[i] for i in train_idx],
        [id_l[i] for i in train_idx]
    )
    val_ds = AttentionDataset(
        [h1_l[i] for i in val_idx], [enc_l[i] for i in val_idx],
        [v_l[i] for i in val_idx], [d1_l[i] for i in val_idx],
        [id_l[i] for i in val_idx]
    )

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True,
                            collate_fn=collate_fn)

    # Model
    model = AttentionAwareProjector(
        embedding_weight=embedding_weight,
        h1_dim=128, embed_dim=128, d_model=128,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim, dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nEpochs: {args.epochs}, LR: {args.lr}, Temp: {args.temperature}")
    print(f"Loss: Global InfoNCE (1 vs {item_bank.shape[0]-1} negatives)")
    print(flush=True)

    best_val_metric = float('inf') # Minimizing loss
    best_epoch = -1
    save_prefix = f'attention_projector_nce_h{args.num_heads}_f{args.ffn_dim}_t{args.temperature}_lr{args.lr}_e{args.epochs}'

    for epoch in range(args.epochs):
        # Train
        model.train()
        losses = []
        for bi, (h1, enc_seq, enc_mask, v_item, d1, target_ids) in enumerate(train_loader):
            if args.test and bi >= 5: break
            h1, enc_seq, enc_mask, d1, target_ids = \
                h1.to(device), enc_seq.to(device), enc_mask.to(device), d1.to(device), target_ids.to(device)

            pred = model(h1, d1, enc_seq, enc_mask)
            
            # INFO NCE LOSS
            loss = info_nce_loss(pred, target_ids, item_bank, temperature=args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        # Validate
        model.eval()
        val_losses, val_cos = [], []
        with torch.no_grad():
            for bi, (h1, enc_seq, enc_mask, v_item, d1, target_ids) in enumerate(val_loader):
                if args.test and bi >= 3: break
                h1, enc_seq, enc_mask, d1, target_ids = \
                    h1.to(device), enc_seq.to(device), enc_mask.to(device), d1.to(device), target_ids.to(device)
                
                # Check Cosine Similarity as a sanity metric (though we optimize InfoNCE)
                v_item = v_item.to(device) 

                pred = model(h1, d1, enc_seq, enc_mask)
                loss = info_nce_loss(pred, target_ids, item_bank, temperature=args.temperature)

                val_losses.append(loss.item())
                val_cos.extend(F.cosine_similarity(pred, v_item, dim=1).cpu().tolist())

        avg_tl = np.mean(losses)
        avg_vl = np.mean(val_losses)
        avg_vc = np.mean(val_cos)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train Loss: {avg_tl:.4f} | Val Loss: {avg_vl:.4f} | "
              f"Val Cos: {avg_vc:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        if avg_vl < best_val_metric:
            best_val_metric = avg_vl
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_vl,
                'val_cos_sim': avg_vc,
                'args': vars(args),
                'model_type': 'AttentionAwareProjector',
                'embedding_shape': list(embedding_weight.shape),
                'loss_type': 'InfoNCE'
            }, os.path.join(output_dir, f'{save_prefix}_best.pth'))

    print(f"\nBest Epoch: {best_epoch}, Val Loss: {best_val_metric:.4f}")

    # Save flat index (Same as before, structure needed for inference)
    # Note: Inference code needs to handle building the index.
    # We save the dicts needed to reconstruct 'item_v' and 'digit1_groups'.
    with open(mapping_path) as f:
        mapping = json.load(f)
    item_digit1_map = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx in item_v_dict:
            item_digit1_map[idx] = info['semantic_id'][0]

    torch.save({
        'digit1_means': d1_means,
        'item_v': item_v_dict,
        'item_digit1': item_digit1_map,
        'model_type': 'AttentionAwareProjector',
        'raw2dense': raw2dense # Might be useful
    }, os.path.join(output_dir, 'flat_index.pt'))
    print("Flat index saved.")


def main():
    parser = argparse.ArgumentParser(description='Train Attention-Aware Projector (InfoNCE)')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--temperature', type=float, default=0.1, help='Softmax temperature')
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ffn_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()