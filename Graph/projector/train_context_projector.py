"""
Train Context-Aware Projector: (h1 + encoder_output) → V_item = C3 - μ_d1

Key insight: The original ResidualProjector failed (cos_sim=0.072) because h1 alone
doesn't contain enough information to predict h3. T5's decoder layers 2-4 use
Cross-Attention to repeatedly read the Encoder Output — this is where the item-
distinguishing signal comes from. By providing the encoder output (mean-pooled) as
additional input, we restore this information pathway.

Architecture:
  Input: concat(h1, encoder_output) = [256] (d_model=128 for both)
  Model: MLP (256 → 512 → 256 → 128) + LayerNorm
  Output: predicted V_item = h3_residual [128]

Loss options:
  - cosine: 1 - cos_sim(pred, target)  — simple baseline
  - infonce: Group InfoNCE with hard negatives within digit1 groups

Usage:
  python Graph/projector/train_context_projector.py --loss cosine --epochs 30
  python Graph/projector/train_context_projector.py --loss infonce --epochs 30
  python Graph/projector/train_context_projector.py --loss cosine --test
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


# ============================================================
# Model
# ============================================================

class ContextAwareProjector(nn.Module):
    """
    Projects concat(h1, encoder_output) → V_item (h3 residual space).

    Unlike ResidualProjector which only sees h1 (gap=0.119),
    this model also sees the full user history via encoder output,
    restoring the cross-attention information pathway.
    """

    def __init__(self, h1_dim=128, enc_dim=128, hidden_dim=512, output_dim=128, dropout=0.1):
        super().__init__()
        input_dim = h1_dim + enc_dim  # 256

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )
        self.final_norm = nn.LayerNorm(output_dim)

    def forward(self, h1, enc_out):
        """
        Args:
            h1: [B, 128] - decoder hidden state at position 0
            enc_out: [B, 128] - mean-pooled encoder output
        Returns:
            [B, 128] - predicted V_item
        """
        x = torch.cat([h1, enc_out], dim=1)  # [B, 256]
        out = self.net(x)
        return self.final_norm(out)


# ============================================================
# Dataset
# ============================================================

class ContextProjectorDataset(Dataset):
    """
    Each sample: (h1_vec, enc_out_vec, v_item, digit1_id)
    """

    def __init__(self, h1_vectors, enc_vectors, v_item_vectors, digit1_ids):
        self.h1 = h1_vectors       # [N, 128]
        self.enc = enc_vectors     # [N, 128]
        self.v_item = v_item_vectors  # [N, 128]
        self.digit1 = digit1_ids   # [N]

    def __len__(self):
        return self.h1.shape[0]

    def __getitem__(self, idx):
        return self.h1[idx], self.enc[idx], self.v_item[idx], self.digit1[idx]


# ============================================================
# Loss Functions
# ============================================================

def cosine_loss(pred, target):
    """Simple cosine loss: 1 - cos_sim(pred, target), averaged over batch."""
    cos_sim = F.cosine_similarity(pred, target, dim=1)
    return (1 - cos_sim).mean()


def info_nce_group_loss(query, target, digit1_labels, temperature=0.05):
    """
    Group InfoNCE: contrastive within same digit1 group.

    For each query i, positive = target[i], negatives = all target[j]
    where digit1[j] == digit1[i] and j != i.
    """
    B = query.shape[0]
    query_n = F.normalize(query, dim=1)
    target_n = F.normalize(target, dim=1)

    # Similarity matrix: [B, B]
    sim = torch.mm(query_n, target_n.t()) / temperature

    # Group mask: [B, B]
    d1 = digit1_labels.unsqueeze(0)
    group_mask = (d1 == d1.t())  # [B, B]

    # Vectorized: for efficiency, use masked softmax approach
    # Set non-group entries to -inf so they don't participate in softmax
    neg_inf = torch.full_like(sim, float('-inf'))
    masked_sim = torch.where(group_mask, sim, neg_inf)

    # Labels: positive is always at diagonal position
    # But we need to handle rows where group has < 2 members
    group_sizes = group_mask.sum(dim=1)  # [B]
    valid = group_sizes >= 2  # need at least self + 1 negative

    if valid.sum() == 0:
        return torch.tensor(0.0, device=query.device, requires_grad=True)

    # For valid rows, compute cross entropy with diagonal as target
    masked_sim_valid = masked_sim[valid]  # [N_valid, B]
    labels = torch.arange(B, device=query.device)[valid]  # [N_valid]

    loss = F.cross_entropy(masked_sim_valid, labels)
    return loss


# ============================================================
# Data Preparation
# ============================================================

def prepare_data(hs_path, enc_path, mapping_path):
    """
    Load hidden_states.pt, encoder_outputs.pt, and item_mapping.json.

    Returns:
        h1_all, enc_all, v_item_all, digit1_all: per-sample tensors
        item_v: {item_idx: V_item tensor}
        digit1_means: {d1: tensor [128]}
        h1_global_mean: tensor [128]
    """
    print("Loading hidden_states.pt...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu', weights_only=False)
    print(f"  Loaded {len(hs_dict)} items", flush=True)

    print("Loading encoder_outputs.pt...", flush=True)
    enc_dict = torch.load(enc_path, map_location='cpu', weights_only=False)
    print(f"  Loaded {len(enc_dict)} items", flush=True)

    with open(mapping_path) as f:
        mapping = json.load(f)

    # Step 1: Per-item mean C3
    print("Computing per-item mean C3...", flush=True)
    item_c3_mean = {}
    item_digit1 = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx not in hs_dict:
            continue
        c3_all = hs_dict[idx][:, 2, :]  # [n_ctx, 128]
        item_c3_mean[idx] = c3_all.mean(dim=0)
        item_digit1[idx] = info['semantic_id'][0]

    # Step 2: Per-digit1 group mean μ_d1 of C3
    print("Computing per-digit1 group means (μ_d1)...", flush=True)
    digit1_groups = defaultdict(list)
    for idx, d1 in item_digit1.items():
        digit1_groups[d1].append(item_c3_mean[idx])

    digit1_means = {}
    for d1, vecs in digit1_groups.items():
        digit1_means[d1] = torch.stack(vecs).mean(dim=0)
    print(f"  {len(digit1_means)} digit1 groups", flush=True)

    # Step 3: V_item = C3_mean - μ_d1
    item_v = {}
    for idx in item_c3_mean:
        d1 = item_digit1[idx]
        item_v[idx] = item_c3_mean[idx] - digit1_means[d1]

    # Step 4: Global h1 mean
    print("Computing global h1 mean...", flush=True)
    all_h1_vecs = [hs_dict[idx][0, 0, :] for idx in hs_dict]
    h1_global_mean = torch.stack(all_h1_vecs).mean(dim=0)
    print(f"  h1 global mean norm: {h1_global_mean.norm().item():.2f}", flush=True)

    # Step 5: Expand to per-sample tensors
    print("Expanding to per-sample tensors...", flush=True)
    h1_list, enc_list, v_item_list, digit1_list = [], [], [], []

    for idx in hs_dict:
        if idx not in item_v or idx not in enc_dict:
            continue
        n_ctx_hs = hs_dict[idx].shape[0]
        n_ctx_enc = enc_dict[idx].shape[0]
        n_ctx = min(n_ctx_hs, n_ctx_enc)  # should be same, but be safe

        h1_vecs = hs_dict[idx][:n_ctx, 0, :] - h1_global_mean  # centered h1
        enc_vecs = enc_dict[idx][:n_ctx, :]  # [n_ctx, 128]

        h1_list.append(h1_vecs)
        enc_list.append(enc_vecs)
        v_item_list.append(item_v[idx].unsqueeze(0).expand(n_ctx, -1))
        digit1_list.append(torch.full((n_ctx,), item_digit1[idx], dtype=torch.long))

    h1_all = torch.cat(h1_list, dim=0)
    enc_all = torch.cat(enc_list, dim=0)
    v_item_all = torch.cat(v_item_list, dim=0)
    digit1_all = torch.cat(digit1_list, dim=0)

    print(f"  Total samples: {h1_all.shape[0]}", flush=True)
    print(f"  Items with data: {len(item_v)}", flush=True)

    return h1_all, enc_all, v_item_all, digit1_all, item_v, digit1_means, h1_global_mean


# ============================================================
# Training
# ============================================================

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    # Paths
    base = os.path.join(os.path.dirname(__file__), '..')
    hs_path = os.path.join(base, 'hidden_states', 'hidden_states.pt')
    enc_path = os.path.join(base, 'hidden_states', 'encoder_outputs.pt')
    mapping_path = os.path.join(base, 'hidden_states', 'item_mapping.json')
    output_dir = os.path.dirname(__file__)

    # Load data
    h1_all, enc_all, v_item_all, digit1_all, item_v, digit1_means, h1_global_mean = \
        prepare_data(hs_path, enc_path, mapping_path)

    # Train/val split
    N = h1_all.shape[0]
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_dataset = ContextProjectorDataset(
        h1_all[train_idx], enc_all[train_idx], v_item_all[train_idx], digit1_all[train_idx]
    )
    val_dataset = ContextProjectorDataset(
        h1_all[val_idx], enc_all[val_idx], v_item_all[val_idx], digit1_all[val_idx]
    )

    print(f"\nTrain: {len(train_dataset)}, Val: {len(val_dataset)}", flush=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = ContextAwareProjector(
        h1_dim=128, enc_dim=128, hidden_dim=args.hidden_dim,
        output_dim=128, dropout=args.dropout
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}", flush=True)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nTraining: {args.loss} loss, {args.epochs} epochs, lr={args.lr}")
    print(f"Hidden dim: {args.hidden_dim}, Dropout: {args.dropout}")
    if args.loss == 'infonce':
        print(f"Temperature: {args.temperature}")
    print(flush=True)

    best_val_loss = float('inf')
    best_epoch = -1

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_losses = []

        for batch_idx, (h1, enc, v_item, d1) in enumerate(train_loader):
            if args.test and batch_idx >= 5:
                break

            h1, enc, v_item, d1 = h1.to(device), enc.to(device), v_item.to(device), d1.to(device)
            pred = model(h1, enc)

            if args.loss == 'cosine':
                loss = cosine_loss(pred, v_item)
            else:
                loss = info_nce_group_loss(pred, v_item, d1, temperature=args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()
        avg_train_loss = np.mean(train_losses)

        # Validate
        model.eval()
        val_losses = []
        val_cos_sims = []

        with torch.no_grad():
            for batch_idx, (h1, enc, v_item, d1) in enumerate(val_loader):
                if args.test and batch_idx >= 3:
                    break

                h1, enc, v_item, d1 = h1.to(device), enc.to(device), v_item.to(device), d1.to(device)
                pred = model(h1, enc)

                if args.loss == 'cosine':
                    loss = cosine_loss(pred, v_item)
                else:
                    loss = info_nce_group_loss(pred, v_item, d1, temperature=args.temperature)

                val_losses.append(loss.item())
                cos = F.cosine_similarity(pred, v_item, dim=1)
                val_cos_sims.extend(cos.cpu().tolist())

        avg_val_loss = np.mean(val_losses)
        avg_val_cos = np.mean(val_cos_sims)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train: {avg_train_loss:.4f} | "
              f"Val: {avg_val_loss:.4f} | "
              f"Cos: {avg_val_cos:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            save_path = os.path.join(output_dir, 'context_projector_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_val_loss,
                'val_cos_sim': avg_val_cos,
                'args': vars(args),
                'model_type': 'ContextAwareProjector',
            }, save_path)

    print(f"\nBest at epoch {best_epoch}, val_loss={best_val_loss:.4f}")
    print(f"Saved to {os.path.join(output_dir, 'context_projector_best.pth')}")

    # Save final
    final_path = os.path.join(output_dir, 'context_projector_final.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_val_loss,
        'val_cos_sim': avg_val_cos,
        'args': vars(args),
        'model_type': 'ContextAwareProjector',
    }, final_path)
    print(f"Final saved to {final_path}")

    # Save flat index
    mapping_path_src = os.path.join(base, 'hidden_states', 'item_mapping.json')
    with open(mapping_path_src) as f:
        mapping = json.load(f)
    item_digit1_map = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx in item_v:
            item_digit1_map[idx] = info['semantic_id'][0]

    index_path = os.path.join(output_dir, 'flat_index.pt')
    torch.save({
        'digit1_means': digit1_means,
        'item_v': item_v,
        'item_digit1': item_digit1_map,
        'h1_global_mean': h1_global_mean,
        'center_h1': True,
        'model_type': 'ContextAwareProjector',
    }, index_path)
    print(f"Flat index saved to {index_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Context-Aware Projector')
    parser.add_argument('--loss', type=str, default='cosine', choices=['cosine', 'infonce'])
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
