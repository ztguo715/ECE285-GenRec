"""
Train Conditional Projector: (h1 + Embedding(d1)) → V_item = C3 - μ_d1

Critical Fix (vs previous failed attempts):
  h1 alone (cos_sim=0.072) and h1+encoder (cos_sim=0.073) both failed because:

  P(Item) = P(d1|User) × P(d2|User,d1) × P(d3|User,d1,d2)

  h1 encodes P(d1|User) — it does NOT contain d2/d3 info because d1 hasn't been
  chosen yet. Asking MLP(h1) → h3 is asking "what's the item?" before knowing
  "which category?". The output can only be a blurry average.

  Fix: feed Embedding(d1) alongside h1. This restores the autoregressive
  conditioning: now the Projector knows WHICH path was taken, and can predict
  the specific item fingerprint along that path.

Architecture:
  Input: concat(h1, T5_Embedding(d1)) = [256] (d_model=128 for both)
  Model: MLP (256 → 512 → 256 → 128) + LayerNorm
  Output: predicted V_item [128]

Inference flow:
  1. T5 gives h1 + Top-50 d1 candidates
  2. For EACH d1: Projector(h1, Embed(d1)) → h3_pred_for_this_d1
  3. Each h3_pred only competes against items in its d1 group
  4. = Parallel conditional decoding (50 paths explored simultaneously)

Usage:
  python Graph/projector/train_conditional_projector.py --loss cosine --epochs 30
  python Graph/projector/train_conditional_projector.py --loss infonce --epochs 30
  python Graph/projector/train_conditional_projector.py --loss cosine --test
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

class ConditionalProjector(nn.Module):
    """
    Conditional Projector: (h1 + d1_embedding) → V_item

    Uses pre-trained T5 decoder embedding to encode digit1,
    restoring the autoregressive conditioning that MLP alone cannot capture.
    """

    def __init__(self, embedding_weight, h1_dim=128, embed_dim=128,
                 hidden_dim=512, output_dim=128, dropout=0.1, n_layers=2):
        """
        Args:
            embedding_weight: tensor [vocab_size, embed_dim] from T5 shared embeddings
            n_layers: number of hidden layers (default 2, use 3+ for larger models)
        """
        super().__init__()
        # Frozen T5 embedding — same embeddings the decoder uses for digit1 input
        self.embedding = nn.Embedding.from_pretrained(embedding_weight, freeze=True)

        input_dim = h1_dim + embed_dim  # 256

        layers = []
        in_dim = input_dim
        for i in range(n_layers):
            out_dim = hidden_dim if i == 0 else hidden_dim // (2 ** i)
            out_dim = max(out_dim, output_dim)  # don't go below output_dim
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)
        self.final_norm = nn.LayerNorm(output_dim)

    def forward(self, h1, digit1_ids):
        """
        Args:
            h1: [B, 128] - decoder position 0 hidden state
            digit1_ids: [B] - digit1 token IDs (integer, same as T5 vocab IDs)
        Returns:
            [B, 128] - predicted V_item for items in each d1 group
        """
        with torch.no_grad():
            d1_emb = self.embedding(digit1_ids)  # [B, 128]

        x = torch.cat([h1, d1_emb], dim=1)  # [B, 256]
        out = self.net(x)
        return self.final_norm(out)


# ============================================================
# Dataset
# ============================================================

class ConditionalDataset(Dataset):
    """Each sample: (h1, v_item, digit1_id)"""

    def __init__(self, h1_vectors, v_item_vectors, digit1_ids):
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
    return (1 - F.cosine_similarity(pred, target, dim=1)).mean()


def info_nce_group_loss(query, target, digit1_labels, temperature=0.05):
    """Group InfoNCE: contrastive within same digit1 group."""
    B = query.shape[0]
    query_n = F.normalize(query, dim=1)
    target_n = F.normalize(target, dim=1)

    sim = torch.mm(query_n, target_n.t()) / temperature

    d1 = digit1_labels.unsqueeze(0)
    group_mask = (d1 == d1.t())

    neg_inf = torch.full_like(sim, float('-inf'))
    masked_sim = torch.where(group_mask, sim, neg_inf)

    group_sizes = group_mask.sum(dim=1)
    valid = group_sizes >= 2

    if valid.sum() == 0:
        return torch.tensor(0.0, device=query.device, requires_grad=True)

    masked_sim_valid = masked_sim[valid]
    labels = torch.arange(B, device=query.device)[valid]

    return F.cross_entropy(masked_sim_valid, labels)


# ============================================================
# Data Preparation
# ============================================================

def prepare_data(hs_path, mapping_path):
    """
    Load hidden_states.pt and item_mapping.json.

    Returns per-sample tensors:
        h1_all: [N, 128] - raw h1 (NOT centered — the d1 embedding provides context)
        v_item_all: [N, 128] - V_item = C3_mean - μ_d1
        digit1_all: [N] - digit1 token IDs
        item_v: {item_idx: tensor [128]}
        digit1_means: {d1: tensor [128]}
    """
    print("Loading hidden_states.pt...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu', weights_only=False)
    print(f"  {len(hs_dict)} items", flush=True)

    with open(mapping_path) as f:
        mapping = json.load(f)

    # Per-item mean C3 and digit1
    item_c3_mean = {}
    item_digit1 = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx not in hs_dict:
            continue
        item_c3_mean[idx] = hs_dict[idx][:, 2, :].mean(dim=0)  # [128]
        item_digit1[idx] = info['semantic_id'][0]

    # Per-digit1 group mean μ_d1
    print("Computing μ_d1...", flush=True)
    d1_groups = defaultdict(list)
    for idx, d1 in item_digit1.items():
        d1_groups[d1].append(item_c3_mean[idx])

    digit1_means = {}
    for d1, vecs in d1_groups.items():
        digit1_means[d1] = torch.stack(vecs).mean(dim=0)
    print(f"  {len(digit1_means)} groups", flush=True)

    # V_item = C3_mean - μ_d1
    item_v = {}
    for idx in item_c3_mean:
        item_v[idx] = item_c3_mean[idx] - digit1_means[item_digit1[idx]]

    # Expand to per-sample
    print("Expanding to per-sample...", flush=True)
    h1_list, v_item_list, d1_list = [], [], []

    for idx in hs_dict:
        if idx not in item_v:
            continue
        n_ctx = hs_dict[idx].shape[0]
        h1_list.append(hs_dict[idx][:, 0, :])  # raw h1, [n_ctx, 128]
        v_item_list.append(item_v[idx].unsqueeze(0).expand(n_ctx, -1))
        d1_list.append(torch.full((n_ctx,), item_digit1[idx], dtype=torch.long))

    h1_all = torch.cat(h1_list)
    v_item_all = torch.cat(v_item_list)
    digit1_all = torch.cat(d1_list)

    print(f"  {h1_all.shape[0]} samples, {len(item_v)} items", flush=True)
    return h1_all, v_item_all, digit1_all, item_v, digit1_means


# ============================================================
# Training
# ============================================================

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    base = os.path.join(os.path.dirname(__file__), '..')
    hs_path = os.path.join(base, 'hidden_states', 'hidden_states.pt')
    mapping_path = os.path.join(base, 'hidden_states', 'item_mapping.json')
    output_dir = os.path.dirname(__file__)

    # Load T5 embedding weight from checkpoint
    print("Loading T5 embedding from checkpoint...", flush=True)
    checkpoint_path = os.path.abspath(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    embedding_weight = ckpt['t5.shared.weight']  # [1027, 128]
    print(f"  Embedding shape: {embedding_weight.shape}", flush=True)
    del ckpt  # free memory

    # Prepare data
    h1_all, v_item_all, digit1_all, item_v, digit1_means = \
        prepare_data(hs_path, mapping_path)

    # Split
    N = h1_all.shape[0]
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = ConditionalDataset(h1_all[train_idx], v_item_all[train_idx], digit1_all[train_idx])
    val_ds = ConditionalDataset(h1_all[val_idx], v_item_all[val_idx], digit1_all[val_idx])

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = ConditionalProjector(
        embedding_weight=embedding_weight,
        h1_dim=128, embed_dim=128,
        hidden_dim=args.hidden_dim, output_dim=128,
        dropout=args.dropout, n_layers=args.n_layers
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nLoss: {args.loss}, Epochs: {args.epochs}, LR: {args.lr}")
    print(f"Hidden: {args.hidden_dim}, Layers: {args.n_layers}, Dropout: {args.dropout}")
    if args.loss == 'infonce':
        print(f"Temperature: {args.temperature}")
    print(flush=True)

    best_val_loss = float('inf')
    best_val_cos = 0.0
    best_epoch = -1

    for epoch in range(args.epochs):
        # Train
        model.train()
        losses = []
        for bi, (h1, v_item, d1) in enumerate(train_loader):
            if args.test and bi >= 5:
                break
            h1, v_item, d1 = h1.to(device), v_item.to(device), d1.to(device)

            pred = model(h1, d1)

            if args.loss == 'cosine':
                loss = cosine_loss(pred, v_item)
            else:
                loss = info_nce_group_loss(pred, v_item, d1, args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        # Validate
        model.eval()
        val_losses, val_cos = [], []
        with torch.no_grad():
            for bi, (h1, v_item, d1) in enumerate(val_loader):
                if args.test and bi >= 3:
                    break
                h1, v_item, d1 = h1.to(device), v_item.to(device), d1.to(device)
                pred = model(h1, d1)

                if args.loss == 'cosine':
                    loss = cosine_loss(pred, v_item)
                else:
                    loss = info_nce_group_loss(pred, v_item, d1, args.temperature)

                val_losses.append(loss.item())
                val_cos.extend(F.cosine_similarity(pred, v_item, dim=1).cpu().tolist())

        avg_tl = np.mean(losses)
        avg_vl = np.mean(val_losses)
        avg_vc = np.mean(val_cos)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train: {avg_tl:.4f} | Val: {avg_vl:.4f} | "
              f"Cos: {avg_vc:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        if avg_vl < best_val_loss:
            best_val_loss = avg_vl
            best_val_cos = avg_vc
            best_epoch = epoch + 1
            save_name = f'conditional_projector_{args.loss}_h{args.hidden_dim}_l{args.n_layers}_best.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_vl,
                'val_cos_sim': avg_vc,
                'args': vars(args),
                'model_type': 'ConditionalProjector',
                'embedding_shape': list(embedding_weight.shape),
            }, os.path.join(output_dir, save_name))

    print(f"\nBest: epoch {best_epoch}, val_loss={best_val_loss:.4f}, cos={best_val_cos:.4f}")

    # Save final
    save_name_final = f'conditional_projector_{args.loss}_h{args.hidden_dim}_l{args.n_layers}_final.pth'
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_vl,
        'val_cos_sim': avg_vc,
        'args': vars(args),
        'model_type': 'ConditionalProjector',
        'embedding_shape': list(embedding_weight.shape),
    }, os.path.join(output_dir, save_name_final))

    # Save flat index (only once, not loss-specific)
    with open(mapping_path) as f:
        mapping = json.load(f)
    item_digit1_map = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx in item_v:
            item_digit1_map[idx] = info['semantic_id'][0]

    torch.save({
        'digit1_means': digit1_means,
        'item_v': item_v,
        'item_digit1': item_digit1_map,
        'model_type': 'ConditionalProjector',
    }, os.path.join(output_dir, 'flat_index.pt'))
    print("Flat index saved.")


def main():
    parser = argparse.ArgumentParser(description='Train Conditional Projector')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='TIGER checkpoint path (for T5 embeddings)')
    parser.add_argument('--loss', type=str, default='cosine', choices=['cosine', 'infonce'])
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
