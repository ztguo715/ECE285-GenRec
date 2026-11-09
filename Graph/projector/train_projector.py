"""
Train Residual Projector: h1 → V_item = C3 - μ_d1

The Projector learns to map a user's h1 hidden state (128-dim, from T5 decoder
position 0) to the h3 residual vector of the target item. The h3 residual is
defined as C3 - μ_d1, where C3 is the per-item mean h3 vector and μ_d1 is the
per-digit1-group mean of all C3 vectors in that group.

Key facts (from analysis):
  - h3 within-digit1 local gap = 0.957 (highest of all layers)
  - h3 intra-item cosine sim = 0.943 → each item needs only 1 mean vector
  - μ_d1 centering is essential to remove shared digit1 component

Training data:
  - Each training sample is one (user_context → target_item) pair from TIGER
  - Input: h1 vector of that sample (128-dim)
  - Target: V_item = C3_mean - μ_d1 of the target item (128-dim)
  - digit1 group ID for Group InfoNCE (later)

Loss options:
  - Phase 1: Cosine loss = 1 - cos(h3_pred, V_item)
  - Phase 2: Group InfoNCE (hard negatives within same digit1 group)

Usage:
  python Graph/projector/train_projector.py --loss cosine
  python Graph/projector/train_projector.py --loss infonce
  python Graph/projector/train_projector.py --loss cosine --test  # quick test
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

class ResidualProjector(nn.Module):
    """MLP + Residual Connection to project h1 → h3 residual space."""

    def __init__(self, input_dim=128, hidden_dim=256, output_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.final_norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        residual = self.net(x)
        out = x + residual
        return self.final_norm(out)


# ============================================================
# Dataset
# ============================================================

class H3ProjectorDataset(Dataset):
    """
    Each sample: (h1_vec, v_item, digit1_id)
    where v_item = C3_mean[target_item] - μ_d1[digit1_of_target_item]
    """

    def __init__(self, h1_vectors, v_item_vectors, digit1_ids):
        """
        Args:
            h1_vectors: tensor [N, 128] - per-sample h1 hidden states
            v_item_vectors: tensor [N, 128] - target V_item for each sample
            digit1_ids: tensor [N] - digit1 group ID for each sample
        """
        self.h1 = h1_vectors
        self.v_item = v_item_vectors
        self.digit1 = digit1_ids

    def __len__(self):
        return self.h1.shape[0]

    def __getitem__(self, idx):
        return self.h1[idx], self.v_item[idx], self.digit1[idx]


# ============================================================
# Loss Functions
# ============================================================

def cosine_loss(pred, target):
    """Simple cosine loss: 1 - cos_sim(pred, target), averaged over batch."""
    cos_sim = F.cosine_similarity(pred, target, dim=1)
    return (1 - cos_sim).mean()


def info_nce_group_loss(query, target, digit1_labels, temperature=0.07):
    """
    Group InfoNCE: contrastive loss with hard negatives from the same digit1 group.

    For each query, the positive is its paired target. Negatives are all other
    targets in the batch that share the same digit1 (hard negatives).

    Args:
        query: [B, D] - projected h1 vectors (h3_pred)
        target: [B, D] - ground truth V_item vectors
        digit1_labels: [B] - digit1 group IDs
        temperature: scaling temperature
    """
    B = query.shape[0]
    query_n = F.normalize(query, dim=1)
    target_n = F.normalize(target, dim=1)

    # Similarity matrix: [B, B]
    sim = torch.mm(query_n, target_n.t()) / temperature

    # Group mask: [B, B] - True where digit1[i] == digit1[j]
    d1 = digit1_labels.unsqueeze(0)  # [1, B]
    group_mask = (d1 == d1.t())  # [B, B]

    # For each row i, we want softmax over columns j where group_mask[i,j]=True
    # Positive is at position (i, i)
    loss = 0.0
    count = 0
    for i in range(B):
        mask_i = group_mask[i]  # [B], True for same-group samples
        if mask_i.sum() < 2:
            continue  # need at least positive + 1 negative

        logits = sim[i][mask_i]  # [K] where K = number of same-group samples

        # Find position of positive (i) within the masked set
        indices = torch.where(mask_i)[0]
        pos_in_masked = (indices == i).nonzero(as_tuple=True)[0]

        loss_i = F.cross_entropy(logits.unsqueeze(0), pos_in_masked)
        loss += loss_i
        count += 1

    return loss / max(count, 1)


# ============================================================
# Data Preparation
# ============================================================

def prepare_data(hs_path, mapping_path, center_h1=True, device='cpu'):
    """
    Load hidden_states.pt and item_mapping.json, prepare training tensors.

    Args:
        center_h1: if True, subtract global h1 mean from all h1 vectors.
            h1's global mean accounts for 84.7% of vector norm — centering
            exposes the discriminative residual signal.

    Returns:
        h1_all: [N_total, 128] - all h1 vectors (centered if center_h1=True)
        v_item_all: [N_total, 128] - corresponding V_item = C3_mean - μ_d1
        digit1_all: [N_total] - digit1 group ID for each sample
        item_v_dict: {item_idx: V_item tensor [128]} - for building flat index
        digit1_means: {d1: tensor [128]} - per-digit1 C3 means
        n_items: number of items with hidden states
        h1_global_mean: tensor [128] - global h1 mean (for inference centering)
    """
    print("Loading hidden_states.pt...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu')
    print(f"  Loaded {len(hs_dict)} items", flush=True)

    with open(mapping_path) as f:
        mapping = json.load(f)
    print(f"  Loaded mapping for {len(mapping)} items", flush=True)

    # Step 1: Compute per-item mean C3 (h3 mean over all contexts)
    print("Computing per-item mean C3...", flush=True)
    item_c3_mean = {}  # item_idx → tensor [128]
    item_digit1 = {}   # item_idx → digit1 value
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx not in hs_dict:
            continue
        # hs_dict[idx] shape: [n_contexts, 4, 128]
        # layer 2 = h3 (0-indexed: h1=0, h2=1, h3=2, h4=3)
        c3_all = hs_dict[idx][:, 2, :]  # [n_contexts, 128]
        item_c3_mean[idx] = c3_all.mean(dim=0)  # [128]
        item_digit1[idx] = info['semantic_id'][0]

    # Step 2: Compute per-digit1 group mean μ_d1 of C3
    print("Computing per-digit1 group means (μ_d1)...", flush=True)
    digit1_groups = defaultdict(list)
    for idx, d1 in item_digit1.items():
        digit1_groups[d1].append(item_c3_mean[idx])

    digit1_means = {}
    for d1, vecs in digit1_groups.items():
        digit1_means[d1] = torch.stack(vecs).mean(dim=0)  # [128]
    print(f"  {len(digit1_means)} digit1 groups", flush=True)

    # Step 3: Compute V_item = C3_mean - μ_d1 for each item
    item_v = {}
    for idx in item_c3_mean:
        d1 = item_digit1[idx]
        item_v[idx] = item_c3_mean[idx] - digit1_means[d1]  # [128]

    # Step 4: Compute global h1 mean for centering
    print("Computing global h1 mean...", flush=True)
    all_h1_vecs = []
    for idx in hs_dict:
        # Use first context's h1 to avoid memory issues (mean is stable, >0.9999 cos sim)
        all_h1_vecs.append(hs_dict[idx][0, 0, :])
    h1_global_mean = torch.stack(all_h1_vecs).mean(dim=0)  # [128]
    h1_mean_norm = h1_global_mean.norm().item()
    print(f"  h1 global mean norm: {h1_mean_norm:.2f}", flush=True)
    print(f"  Center h1: {center_h1}", flush=True)

    # Step 5: Expand to per-sample tensors
    # Each training sample (each context) has its own h1 vector,
    # but shares the same V_item target with other contexts of the same item
    print("Expanding to per-sample tensors...", flush=True)
    h1_list = []
    v_item_list = []
    digit1_list = []

    for idx in hs_dict:
        if idx not in item_v:
            continue
        n_ctx = hs_dict[idx].shape[0]
        # h1 vectors: all contexts for this item, layer 0
        h1_vecs = hs_dict[idx][:, 0, :]  # [n_ctx, 128]
        if center_h1:
            h1_vecs = h1_vecs - h1_global_mean
        h1_list.append(h1_vecs)
        # V_item is the same for all contexts of this item
        v_item_list.append(item_v[idx].unsqueeze(0).expand(n_ctx, -1))
        digit1_list.append(torch.full((n_ctx,), item_digit1[idx], dtype=torch.long))

    h1_all = torch.cat(h1_list, dim=0)        # [N_total, 128]
    v_item_all = torch.cat(v_item_list, dim=0)  # [N_total, 128]
    digit1_all = torch.cat(digit1_list, dim=0)  # [N_total]

    print(f"  Total training samples: {h1_all.shape[0]}", flush=True)
    print(f"  Total items with data: {len(item_v)}", flush=True)

    return h1_all, v_item_all, digit1_all, item_v, digit1_means, len(item_v), h1_global_mean


# ============================================================
# Training
# ============================================================

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    # Paths
    hs_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'item_mapping.json')
    output_dir = os.path.join(os.path.dirname(__file__))

    # Load and prepare data
    h1_all, v_item_all, digit1_all, item_v, digit1_means, n_items, h1_global_mean = \
        prepare_data(hs_path, mapping_path, center_h1=args.center_h1)

    # Train/val split (90/10, shuffled)
    N = h1_all.shape[0]
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_dataset = H3ProjectorDataset(
        h1_all[train_idx], v_item_all[train_idx], digit1_all[train_idx]
    )
    val_dataset = H3ProjectorDataset(
        h1_all[val_idx], v_item_all[val_idx], digit1_all[val_idx]
    )

    print(f"\nTrain samples: {len(train_dataset)}, Val samples: {len(val_dataset)}", flush=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = ResidualProjector(
        input_dim=128, hidden_dim=args.hidden_dim, output_dim=128, dropout=args.dropout
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}", flush=True)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Loss function
    if args.loss == 'cosine':
        loss_fn = cosine_loss
    elif args.loss == 'infonce':
        loss_fn = lambda q, t, d1: info_nce_group_loss(q, t, d1, temperature=args.temperature)
    else:
        raise ValueError(f"Unknown loss: {args.loss}")

    print(f"\nTraining with {args.loss} loss, {args.epochs} epochs, lr={args.lr}")
    print(f"Hidden dim: {args.hidden_dim}, Dropout: {args.dropout}")
    if args.loss == 'infonce':
        print(f"Temperature: {args.temperature}")
    print(flush=True)

    best_val_loss = float('inf')
    best_epoch = -1

    for epoch in range(args.epochs):
        # ---- Train ----
        model.train()
        train_losses = []

        for batch_idx, (h1, v_item, d1) in enumerate(train_loader):
            if args.test and batch_idx >= 5:
                break

            h1 = h1.to(device)
            v_item = v_item.to(device)
            d1 = d1.to(device)

            pred = model(h1)  # [B, 128]

            if args.loss == 'cosine':
                loss = loss_fn(pred, v_item)
            else:
                loss = loss_fn(pred, v_item, d1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        scheduler.step()

        avg_train_loss = np.mean(train_losses)

        # ---- Validate ----
        model.eval()
        val_losses = []
        val_cos_sims = []

        with torch.no_grad():
            for batch_idx, (h1, v_item, d1) in enumerate(val_loader):
                if args.test and batch_idx >= 3:
                    break

                h1 = h1.to(device)
                v_item = v_item.to(device)
                d1 = d1.to(device)

                pred = model(h1)

                if args.loss == 'cosine':
                    loss = loss_fn(pred, v_item)
                else:
                    loss = loss_fn(pred, v_item, d1)

                val_losses.append(loss.item())

                # Always compute cosine sim for monitoring
                cos = F.cosine_similarity(pred, v_item, dim=1)
                val_cos_sims.extend(cos.cpu().tolist())

        avg_val_loss = np.mean(val_losses)
        avg_val_cos = np.mean(val_cos_sims)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train loss: {avg_train_loss:.4f} | "
              f"Val loss: {avg_val_loss:.4f} | "
              f"Val cos_sim: {avg_val_cos:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        # Save best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            save_path = os.path.join(output_dir, 'projector_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'val_cos_sim': avg_val_cos,
                'args': vars(args),
            }, save_path)

    print(f"\nBest model at epoch {best_epoch}, val_loss={best_val_loss:.4f}")
    print(f"Saved to {os.path.join(output_dir, 'projector_best.pth')}")

    # Save final model too
    final_path = os.path.join(output_dir, 'projector_final.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_val_loss,
        'val_cos_sim': avg_val_cos,
        'args': vars(args),
    }, final_path)
    print(f"Final model saved to {final_path}")

    # Build proper item_digit1 mapping
    mapping_path_src = os.path.join(os.path.dirname(__file__), '..', 'hidden_states', 'item_mapping.json')
    with open(mapping_path_src) as f:
        mapping = json.load(f)
    item_digit1_map = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx in item_v:
            item_digit1_map[idx] = info['semantic_id'][0]

    # Save flat index with all inference-time data
    index_path = os.path.join(output_dir, 'flat_index.pt')
    torch.save({
        'digit1_means': digit1_means,       # {d1: tensor [128]} - per-digit1 C3 means
        'item_v': item_v,                    # {item_idx: tensor [128]} - V_item = C3 - μ_d1
        'item_digit1': item_digit1_map,      # {item_idx: d1}
        'h1_global_mean': h1_global_mean,    # tensor [128] - for centering h1 at inference
        'center_h1': args.center_h1,         # whether h1 centering was used in training
    }, index_path)
    print(f"Flat index saved to {index_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Residual Projector (h1 → h3 residual)')
    parser.add_argument('--loss', type=str, default='cosine', choices=['cosine', 'infonce'],
                        help='Loss function: cosine or infonce')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='Temperature for InfoNCE loss')
    parser.add_argument('--center_h1', action='store_true', default=True,
                        help='Center h1 by subtracting global mean (default: True)')
    parser.add_argument('--no_center_h1', action='store_false', dest='center_h1',
                        help='Disable h1 centering')
    parser.add_argument('--test', action='store_true',
                        help='Quick test mode (5 train batches, 3 val batches per epoch)')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
