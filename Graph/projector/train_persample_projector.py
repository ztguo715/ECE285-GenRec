"""
Diagnostic: Train projector with per-SAMPLE h3 target (not per-item mean).

Purpose: Test whether the poor cos_sim is due to:
  A) Per-item mean C3 being too "averaged out" → per-sample h3 should help
  B) The mapping h1→h3 being fundamentally unpredictable → per-sample h3 won't help either

If per-sample h3 dramatically improves cos_sim, it means the per-item mean target
was too smooth and lost the user-context-specific signal.

If per-sample h3 doesn't help either, it confirms the information bottleneck is real.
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


class ContextAwareProjector(nn.Module):
    def __init__(self, h1_dim=128, enc_dim=128, hidden_dim=512, output_dim=128, dropout=0.1):
        super().__init__()
        input_dim = h1_dim + enc_dim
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
        x = torch.cat([h1, enc_out], dim=1)
        return self.final_norm(self.net(x))


class PerSampleDataset(Dataset):
    def __init__(self, h1, enc, h3_target, digit1):
        self.h1 = h1
        self.enc = enc
        self.h3 = h3_target
        self.digit1 = digit1

    def __len__(self):
        return self.h1.shape[0]

    def __getitem__(self, idx):
        return self.h1[idx], self.enc[idx], self.h3[idx], self.digit1[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base = os.path.join(os.path.dirname(__file__), '..')

    print("Loading data...", flush=True)
    hs_dict = torch.load(os.path.join(base, 'hidden_states', 'hidden_states.pt'),
                         map_location='cpu', weights_only=False)
    enc_dict = torch.load(os.path.join(base, 'hidden_states', 'encoder_outputs.pt'),
                          map_location='cpu', weights_only=False)
    with open(os.path.join(base, 'hidden_states', 'item_mapping.json')) as f:
        mapping = json.load(f)

    # Get digit1 per item
    item_digit1 = {}
    for idx_str, info in mapping.items():
        idx = int(idx_str)
        if idx in hs_dict:
            item_digit1[idx] = info['semantic_id'][0]

    # Compute per-digit1 mean of h3 (for centering)
    digit1_groups = defaultdict(list)
    for idx in hs_dict:
        if idx not in item_digit1:
            continue
        c3_mean = hs_dict[idx][:, 2, :].mean(dim=0)
        digit1_groups[item_digit1[idx]].append(c3_mean)

    digit1_means = {}
    for d1, vecs in digit1_groups.items():
        digit1_means[d1] = torch.stack(vecs).mean(dim=0)

    # Global h1 mean
    h1_global_mean = torch.stack([hs_dict[idx][0, 0, :] for idx in hs_dict]).mean(dim=0)

    # Build per-sample tensors with PER-SAMPLE h3 target (not per-item mean)
    print("Building per-sample data...", flush=True)
    h1_list, enc_list, h3_list, d1_list = [], [], [], []

    for idx in hs_dict:
        if idx not in item_digit1 or idx not in enc_dict:
            continue
        d1 = item_digit1[idx]
        n_ctx = min(hs_dict[idx].shape[0], enc_dict[idx].shape[0])

        h1_vecs = hs_dict[idx][:n_ctx, 0, :] - h1_global_mean  # centered h1
        enc_vecs = enc_dict[idx][:n_ctx, :]
        h3_vecs = hs_dict[idx][:n_ctx, 2, :] - digit1_means[d1]  # per-sample h3 - μ_d1

        h1_list.append(h1_vecs)
        enc_list.append(enc_vecs)
        h3_list.append(h3_vecs)
        d1_list.append(torch.full((n_ctx,), d1, dtype=torch.long))

    h1_all = torch.cat(h1_list)
    enc_all = torch.cat(enc_list)
    h3_all = torch.cat(h3_list)
    d1_all = torch.cat(d1_list)
    print(f"  Total samples: {h1_all.shape[0]}", flush=True)

    # Also prepare per-item mean target for comparison
    item_v = {}
    for idx in hs_dict:
        if idx not in item_digit1:
            continue
        d1 = item_digit1[idx]
        item_v[idx] = hs_dict[idx][:, 2, :].mean(dim=0) - digit1_means[d1]

    v_item_list = []
    for idx in hs_dict:
        if idx not in item_v or idx not in enc_dict:
            continue
        n_ctx = min(hs_dict[idx].shape[0], enc_dict[idx].shape[0])
        v_item_list.append(item_v[idx].unsqueeze(0).expand(n_ctx, -1))
    v_item_all = torch.cat(v_item_list)

    # Split
    N = h1_all.shape[0]
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = PerSampleDataset(h1_all[train_idx], enc_all[train_idx], h3_all[train_idx], d1_all[train_idx])
    val_ds = PerSampleDataset(h1_all[val_idx], enc_all[val_idx], h3_all[val_idx], d1_all[val_idx])
    val_v_item = v_item_all[val_idx]  # for comparison

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")

    model = ContextAwareProjector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nTraining with per-sample h3 target, {args.epochs} epochs", flush=True)

    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for batch_idx, (h1, enc, h3, d1) in enumerate(train_loader):
            if args.test and batch_idx >= 5:
                break
            h1, enc, h3 = h1.to(device), enc.to(device), h3.to(device)
            pred = model(h1, enc)
            loss = (1 - F.cosine_similarity(pred, h3, dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # Validate: compute cos_sim with both per-sample h3 AND per-item mean V_item
        model.eval()
        cos_persample = []
        cos_itemmean = []
        val_losses = []
        with torch.no_grad():
            offset = 0
            for batch_idx, (h1, enc, h3, d1) in enumerate(val_loader):
                if args.test and batch_idx >= 3:
                    break
                h1, enc, h3 = h1.to(device), enc.to(device), h3.to(device)
                pred = model(h1, enc)
                loss = (1 - F.cosine_similarity(pred, h3, dim=1)).mean()
                val_losses.append(loss.item())

                cos_persample.extend(F.cosine_similarity(pred, h3, dim=1).cpu().tolist())

                # Also compare with per-item mean target
                bs = h1.shape[0]
                v_item_batch = val_v_item[offset:offset+bs].to(device)
                cos_itemmean.extend(F.cosine_similarity(pred, v_item_batch, dim=1).cpu().tolist())
                offset += bs

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train: {np.mean(train_losses):.4f} | "
              f"Val: {np.mean(val_losses):.4f} | "
              f"Cos(per-sample): {np.mean(cos_persample):.4f} | "
              f"Cos(item-mean): {np.mean(cos_itemmean):.4f}", flush=True)


if __name__ == '__main__':
    main()
