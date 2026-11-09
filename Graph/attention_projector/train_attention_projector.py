"""
Train Attention-Aware Projector: Cross-Attention over full Encoder Sequence.

Why this should break the 0.23 ceiling:
  MLP Projector only sees h1 (128-dim summary) + d1_emb (128-dim).
  T5 decoder uses Cross-Attention to look at EACH TOKEN in the encoder output.
  This Projector mimics that: Query = (h1 + d1_emb), Key/Value = encoder sequence.

Architecture:
  Query: Linear(concat(h1, d1_emb)) → [B, 1, d_model]
  Key/Value: Full encoder output [B, seq_len, 128]
  Cross-Attention: MultiheadAttention(Q, K, V) → [B, 1, d_model]
  FFN: Linear(d_model → 4*d_model → d_model) with residual
  Output: predicted V_item [B, 128]

Data:
  - hidden_states.pt: {item_idx: tensor [n_ctx, 4, 128]} → h1 = [:, 0, :]
  - encoder_sequences.pt: {item_idx: list of tensors [seq_len_i, 128]}
  - item_mapping.json: semantic IDs for digit1
  - TIGER checkpoint: for frozen T5 embedding

Usage:
  python Graph/attention_projector/train_attention_projector.py \
    --checkpoint downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth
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

    Mimics T5 decoder's cross-attention mechanism:
    Q = f(h1, d1_emb), K = V = encoder_output[all tokens]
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
            encoder_mask: [B, max_seq_len] bool, True = PADDING (to ignore)
        Returns:
            [B, 128]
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
    """Each sample: (h1, encoder_seq, v_item, digit1_id, seq_len)"""

    def __init__(self, h1_list, enc_seq_list, v_item_list, digit1_list):
        """
        h1_list: list of [128] tensors
        enc_seq_list: list of [seq_len_i, 128] tensors (variable length)
        v_item_list: list of [128] tensors
        digit1_list: list of int
        """
        self.h1_list = h1_list
        self.enc_seq_list = enc_seq_list
        self.v_item_list = v_item_list
        self.digit1_list = digit1_list

    def __len__(self):
        return len(self.h1_list)

    def __getitem__(self, idx):
        return (self.h1_list[idx], self.enc_seq_list[idx],
                self.v_item_list[idx], self.digit1_list[idx])


def collate_fn(batch):
    """Custom collate: pad encoder sequences to max_seq_len in batch."""
    h1s, enc_seqs, v_items, d1s = zip(*batch)

    h1 = torch.stack(h1s)  # [B, 128]
    v_item = torch.stack(v_items)  # [B, 128]
    d1 = torch.tensor(d1s, dtype=torch.long)  # [B]

    # Pad encoder sequences
    # enc_seqs: list of [seq_len_i, 128]
    padded_enc = pad_sequence(enc_seqs, batch_first=True)  # [B, max_seq_len, 128]

    # Create padding mask: True = padding position (to be ignored by attention)
    seq_lens = torch.tensor([s.shape[0] for s in enc_seqs])
    max_len = padded_enc.shape[1]
    enc_mask = torch.arange(max_len).unsqueeze(0) >= seq_lens.unsqueeze(1)  # [B, max_len]

    return h1, padded_enc, enc_mask, v_item, d1


# ============================================================
# Loss
# ============================================================

def cosine_loss(pred, target):
    return (1 - F.cosine_similarity(pred, target, dim=1)).mean()


# ============================================================
# Data Preparation
# ============================================================

def prepare_data(hs_path, enc_seq_path, mapping_path):
    """
    Load hidden_states.pt, encoder_sequences.pt, item_mapping.json.

    Returns per-sample lists (not tensors, because encoder seqs have variable length).
    """
    print("Loading hidden_states.pt...", flush=True)
    hs_dict = torch.load(hs_path, map_location='cpu', weights_only=False)
    print(f"  {len(hs_dict)} items", flush=True)

    print("Loading encoder_sequences.pt...", flush=True)
    enc_seq_dict = torch.load(enc_seq_path, map_location='cpu', weights_only=False)
    print(f"  {len(enc_seq_dict)} items", flush=True)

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

    # Expand to per-sample (with variable-length encoder sequences)
    print("Expanding to per-sample...", flush=True)
    h1_list, enc_seq_list, v_item_list, d1_list = [], [], [], []
    skipped = 0

    for idx in hs_dict:
        if idx not in item_v or idx not in enc_seq_dict:
            skipped += 1
            continue

        n_hs = hs_dict[idx].shape[0]
        n_enc = len(enc_seq_dict[idx])
        n_ctx = min(n_hs, n_enc)

        for ctx_i in range(n_ctx):
            h1_list.append(hs_dict[idx][ctx_i, 0, :])  # [128]
            enc_seq_list.append(enc_seq_dict[idx][ctx_i])  # [seq_len_i, 128]
            v_item_list.append(item_v[idx])  # [128]
            d1_list.append(item_digit1[idx])

    print(f"  {len(h1_list)} samples ({skipped} items skipped)", flush=True)
    return h1_list, enc_seq_list, v_item_list, d1_list, item_v, digit1_means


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

    # Load T5 embedding weight
    print("Loading T5 embedding from checkpoint...", flush=True)
    checkpoint_path = os.path.abspath(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    embedding_weight = ckpt['t5.shared.weight']  # [1027, 128]
    print(f"  Embedding shape: {embedding_weight.shape}", flush=True)
    del ckpt

    # Prepare data
    h1_list, enc_seq_list, v_item_list, d1_list, item_v, digit1_means = \
        prepare_data(hs_path, enc_seq_path, mapping_path)

    # Split
    N = len(h1_list)
    indices = list(range(N))
    random.seed(42)
    random.shuffle(indices)
    split = int(N * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = AttentionDataset(
        [h1_list[i] for i in train_idx],
        [enc_seq_list[i] for i in train_idx],
        [v_item_list[i] for i in train_idx],
        [d1_list[i] for i in train_idx],
    )
    val_ds = AttentionDataset(
        [h1_list[i] for i in val_idx],
        [enc_seq_list[i] for i in val_idx],
        [v_item_list[i] for i in val_idx],
        [d1_list[i] for i in val_idx],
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
        h1_dim=128, embed_dim=128,
        d_model=128, num_heads=args.num_heads,
        ffn_dim=args.ffn_dim, dropout=args.dropout,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nEpochs: {args.epochs}, LR: {args.lr}")
    print(f"Heads: {args.num_heads}, FFN dim: {args.ffn_dim}, Dropout: {args.dropout}")
    print(flush=True)

    best_val_loss = float('inf')
    best_val_cos = 0.0
    best_epoch = -1

    save_prefix = f'attention_projector_h{args.num_heads}_f{args.ffn_dim}'

    for epoch in range(args.epochs):
        # Train
        model.train()
        losses = []
        for bi, (h1, enc_seq, enc_mask, v_item, d1) in enumerate(train_loader):
            if args.test and bi >= 5:
                break
            h1 = h1.to(device)
            enc_seq = enc_seq.to(device)
            enc_mask = enc_mask.to(device)
            v_item = v_item.to(device)
            d1 = d1.to(device)

            pred = model(h1, d1, enc_seq, enc_mask)
            loss = cosine_loss(pred, v_item)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        # Validate
        model.eval()
        val_losses, val_cos = [], []
        with torch.no_grad():
            for bi, (h1, enc_seq, enc_mask, v_item, d1) in enumerate(val_loader):
                if args.test and bi >= 3:
                    break
                h1 = h1.to(device)
                enc_seq = enc_seq.to(device)
                enc_mask = enc_mask.to(device)
                v_item = v_item.to(device)
                d1 = d1.to(device)

                pred = model(h1, d1, enc_seq, enc_mask)
                loss = cosine_loss(pred, v_item)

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
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_vl,
                'val_cos_sim': avg_vc,
                'args': vars(args),
                'model_type': 'AttentionAwareProjector',
                'embedding_shape': list(embedding_weight.shape),
            }, os.path.join(output_dir, f'{save_prefix}_best.pth'))

    print(f"\nBest: epoch {best_epoch}, val_loss={best_val_loss:.4f}, cos={best_val_cos:.4f}")

    # Save final
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_vl,
        'val_cos_sim': avg_vc,
        'args': vars(args),
        'model_type': 'AttentionAwareProjector',
        'embedding_shape': list(embedding_weight.shape),
    }, os.path.join(output_dir, f'{save_prefix}_final.pth'))

    # Save flat index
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
        'model_type': 'AttentionAwareProjector',
    }, os.path.join(output_dir, 'flat_index.pt'))
    print("Flat index saved.")


def main():
    parser = argparse.ArgumentParser(description='Train Attention-Aware Projector')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='TIGER checkpoint path (for T5 embeddings)')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ffn_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
