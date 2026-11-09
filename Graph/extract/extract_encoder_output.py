"""
Extract T5 Encoder Output (mean-pooled) for each training sample.

The encoder output captures the full user history context that the decoder's
cross-attention layers use. By providing this to the Projector, we restore
the information pathway that was lost when using h1 alone.

Output:
  - Graph/hidden_states/encoder_outputs.pt:
    {item_idx: tensor [n_contexts, 128]}  (mean-pooled encoder output per sample)

Note: d_model=128 for this T5 model, so encoder output is [seq_len, 128].
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from genrec.pipeline import Pipeline


def extract(args):
    sem_ids_path = os.path.join(
        os.path.dirname(__file__), '..', '..',
        'downloaded_models', 'semantic_ids',
        f'AmazonReviews2023-{args.category}_sentence-t5-base_256,256,256,256.sem_ids'
    )
    sem_ids_path = os.path.abspath(sem_ids_path)
    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Initializing Pipeline...")
    pipeline = Pipeline(
        model_name='TIGER',
        dataset_name='AmazonReviews2023',
        checkpoint_path=checkpoint_path,
        config_dict={
            'category': args.category,
            'custom_sem_ids_path': sem_ids_path,
        },
    )

    model = pipeline.model
    tokenizer = pipeline.tokenizer
    dataset = pipeline.raw_dataset
    device = pipeline.config['device']
    model.eval()
    model.to(device)

    # Build reverse mapping
    id2item = dataset.id_mapping['id2item']
    item2id = dataset.item2id
    tokens_to_item_idx = {}
    for item_str, token_tuple in tokenizer.item2tokens.items():
        if item_str not in item2id:
            continue
        tokens_to_item_idx[token_tuple] = item2id[item_str] - 1

    # Training DataLoader
    train_dataset = pipeline.tokenized_datasets['train']
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=tokenizer.collate_fn['train'],
    )

    print(f"Extracting encoder outputs...")
    print(f"  Total training samples: {len(train_dataset)}")
    print(f"  Batch size: {args.batch_size}")

    n_digit = tokenizer.n_digit
    encoder_outputs_per_item = defaultdict(list)
    total_samples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(train_dataloader, desc="Extracting")):
            if args.test and batch_idx >= 2:
                break

            batch_on_device = {k: v.to(device) for k, v in batch.items()}

            # Run encoder only (faster than full forward pass)
            encoder_out = model.t5.get_encoder()(
                input_ids=batch_on_device['input_ids'],
                attention_mask=batch_on_device['attention_mask'],
                return_dict=True,
            )

            # encoder_out.last_hidden_state: [B, seq_len, 128]
            # Mean pool over non-padding positions
            enc_hs = encoder_out.last_hidden_state  # [B, seq_len, 128]
            mask = batch_on_device['attention_mask'].unsqueeze(-1).float()  # [B, seq_len, 1]
            pooled = (enc_hs * mask).sum(dim=1) / mask.sum(dim=1)  # [B, 128]
            pooled = pooled.cpu()

            # Map labels → item index
            labels = batch_on_device['labels'].cpu()

            for i in range(pooled.shape[0]):
                label_tokens = tuple(labels[i, :n_digit].tolist())
                item_idx = tokens_to_item_idx.get(label_tokens)
                if item_idx is not None:
                    encoder_outputs_per_item[item_idx].append(pooled[i])
                    total_samples += 1

            if args.test and batch_idx == 0:
                print(f"\n  [DEBUG] encoder hidden state shape: {enc_hs.shape}")
                print(f"  [DEBUG] pooled shape: {pooled.shape}")

    print(f"\n  Total samples: {total_samples}")
    print(f"  Items with encoder outputs: {len(encoder_outputs_per_item)}")

    # Stack per-item
    print("Stacking tensors...")
    enc_dict = {}
    for item_idx, vecs in tqdm(encoder_outputs_per_item.items(), desc="Stacking"):
        enc_dict[item_idx] = torch.stack(vecs)  # [n_contexts, 128]

    # Save
    out_path = os.path.join(output_dir, 'encoder_outputs.pt')
    print(f"Saving to {out_path}...")
    torch.save(enc_dict, out_path)
    file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.1f} MB")
    print("Done!")


def main():
    parser = argparse.ArgumentParser(description='Extract T5 Encoder Outputs')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--category', type=str, default='Musical_Instruments')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(__file__), '..', 'hidden_states')

    extract(args)


if __name__ == '__main__':
    main()
