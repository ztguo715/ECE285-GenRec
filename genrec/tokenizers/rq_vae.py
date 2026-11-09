"""
RQ-VAE item tokenizer using Residual Quantization with Variational AutoEncoder.

Sinkhorn is disabled by default (for TIGER), enabled via config (for LCRec).
"""

from logging import getLogger
from typing import Dict, Union
import numpy as np
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from genrec.tokenizers.base import AbstractItemTokenizer


# ============================================================================
# RQ-VAE Model Components
# ============================================================================

class MLP(nn.Module):
    def __init__(self, hidden_sizes: list, dropout: float = 0.0):
        super().__init__()
        mlp_modules = []
        for idx, (input_size, output_size) in enumerate(
            zip(hidden_sizes[:-1], hidden_sizes[1:])
        ):
            mlp_modules.append(nn.Dropout(p=dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))
            if idx != len(hidden_sizes) - 2:
                mlp_modules.append(nn.ReLU())
        self.mlp = nn.Sequential(*mlp_modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class QuantizationLayer(nn.Module):
    def __init__(self, latent_size, codebook_size, low_usage_threshold,
                 decay=0.99, eps=1e-5, sk_epsilon=-1.0, sk_iters=0):
        super().__init__()
        self.dim = latent_size
        self.n_embed = codebook_size
        self.decay = decay
        self.eps = eps
        self.use_sk = sk_epsilon > 0 and sk_iters > 0
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        embed = torch.zeros(latent_size, codebook_size)
        self.embed = nn.Parameter(embed, requires_grad=False)
        self.low_usage_threshold = low_usage_threshold
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed_avg", embed.clone())

    @torch.no_grad()
    def sinkhorn(self, distances, epsilon=0.003, iterations=1):
        Q = torch.exp(-distances / epsilon)
        B, K = Q.shape
        sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
        Q /= sum_Q
        for _ in range(iterations):
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= K
            Q /= torch.sum(Q, dim=1, keepdim=True)
            Q /= B
        Q *= B
        return Q

    def forward(self, x: torch.Tensor, use_sk=False):
        dist = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ self.embed
            + self.embed.pow(2).sum(0, keepdim=True)
        )

        if (self.training and self.use_sk) or use_sk:
            max_d, min_d = dist.max(), dist.min()
            middle = (max_d + min_d) / 2
            amplitude = max_d - middle + 1e-5
            centered = (dist - middle) / amplitude
            Q = self.sinkhorn(centered.double(), self.sk_epsilon, self.sk_iters)
            if torch.isnan(Q).any() or torch.isinf(Q).any():
                raise RuntimeError("Sinkhorn returns nan/inf.")
            embed_ind = torch.argmax(Q, dim=-1)
        else:
            _, embed_ind = (-dist).max(1)

        embed_onehot = F.one_hot(embed_ind, self.n_embed).type(x.dtype)
        embed_ind = embed_ind.view(*x.shape[:-1])
        quantize = self.embed_code(embed_ind)

        if self.training:
            embed_onehot_sum = embed_onehot.sum(0)
            embed_sum = x.transpose(0, 1) @ embed_onehot
            self.cluster_size.data.mul_(self.decay).add_(embed_onehot_sum, alpha=1 - self.decay)
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

            small_clusters = self.cluster_size < 1.0
            n_small = small_clusters.sum().item()
            if self.low_usage_threshold != -1 and n_small > self.low_usage_threshold:
                sampled = torch.randint(0, x.size(0), (n_small,), device=x.device)
                self.embed[:, small_clusters] = x[sampled].clone().detach().T
                self.embed_avg[:, small_clusters] = self.embed[:, small_clusters].clone()
                self.cluster_size[small_clusters] = 0.99

            n = self.cluster_size.sum()
            cluster_size = (self.cluster_size + self.eps) / (n + self.n_embed * self.eps) * n
            self.embed.data.copy_(self.embed_avg / cluster_size.unsqueeze(0))
        else:
            small_clusters = self.cluster_size < 1.0
            n_small = small_clusters.sum().item()

        quant_loss = F.mse_loss(quantize.detach(), x)
        quantize = x + (quantize - x).detach()
        return quantize, quant_loss, n_small, embed_ind

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.embed.transpose(0, 1))

    def generate_codebook(self, x: torch.Tensor, device: torch.device):
        kmeans = KMeans(n_clusters=self.n_embed, n_init='auto').fit(x.detach().cpu().numpy())
        self.embed.data = torch.tensor(
            kmeans.cluster_centers_, dtype=torch.float, device=device
        ).view(self.dim, self.n_embed)
        self.embed_avg.data = self.embed.data.clone()
        self.cluster_size.data = torch.tensor(
            np.bincount(kmeans.labels_), dtype=torch.float, device=device
        )
        dist = x.pow(2).sum(1, keepdim=True) - 2 * x @ self.embed + self.embed.pow(2).sum(0, keepdim=True)
        _, embed_ind = (-dist).max(1)
        return x - self.embed_code(embed_ind.view(*x.shape[:-1]))


class ResidualQuantizationLayer(nn.Module):
    def __init__(self, n_codebooks, codebook_size, latent_size, low_usage_threshold,
                 sk_epsilon=-1.0, sk_iters=0, decay=0.99, eps=1e-5):
        super().__init__()
        self.n_codebooks = n_codebooks
        self.latent_size = latent_size

        if isinstance(codebook_size, int):
            self.codebook_sizes = [codebook_size] * n_codebooks
        elif isinstance(codebook_size, list):
            assert len(codebook_size) == n_codebooks
            self.codebook_sizes = codebook_size
        else:
            raise ValueError("codebook_size must be int or list")

        layers = []
        for i, cb_size in enumerate(self.codebook_sizes):
            if i == n_codebooks - 1:
                layers.append(QuantizationLayer(
                    latent_size, cb_size, low_usage_threshold, decay, eps, sk_epsilon, sk_iters
                ))
            else:
                layers.append(QuantizationLayer(
                    latent_size, cb_size, low_usage_threshold, decay, eps
                ))
        self.quantization_layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, use_sk=False):
        batch_size = x.shape[0]
        quantized_x = torch.zeros(batch_size, self.latent_size, device=x.device)
        sum_quant_loss = 0.0
        num_small = 0.0
        output = torch.empty(batch_size, self.n_codebooks, dtype=torch.long, device=x.device)

        for level, layer in enumerate(self.quantization_layers):
            use_sk_here = use_sk if level == self.n_codebooks - 1 else False
            quant, loss, n_small, output[:, level] = layer(x, use_sk_here)
            x = x - quant
            quantized_x += quant
            sum_quant_loss += loss
            num_small += n_small

        return output, quantized_x, num_small, sum_quant_loss

    def generate_codebook(self, x: torch.Tensor, device: torch.device):
        for layer in self.quantization_layers:
            x = layer.generate_codebook(x, device)
        return x


class RQVAEModel(nn.Module):
    def __init__(self, hidden_sizes, n_codebooks, codebook_size, dropout,
                 low_usage_threshold, sk_epsilon=-1.0, sk_iters=0):
        super().__init__()
        self.encoder = MLP(hidden_sizes, dropout=dropout)
        self.quantization_layer = ResidualQuantizationLayer(
            n_codebooks, codebook_size, hidden_sizes[-1], low_usage_threshold,
            sk_epsilon, sk_iters
        )
        self.decoder = MLP(hidden_sizes[::-1], dropout=dropout)

    def forward(self, x):
        encoded = self.encoder(x)
        output_ids, quantized_x, num_small, quant_loss = self.quantization_layer(encoded)
        decoded = self.decoder(quantized_x)
        return decoded, quant_loss, num_small, output_ids

    def encode(self, x, use_sk=False):
        encoded = self.encoder(x)
        output, _, _, _ = self.quantization_layer(encoded, use_sk)
        return output.detach().cpu().numpy()

    def generate_codebook(self, x, device):
        encoded = self.encoder(x)
        self.quantization_layer.generate_codebook(encoded, device)


# ============================================================================
# RQ-VAE Item Tokenizer
# ============================================================================

class RQVAETokenizer(AbstractItemTokenizer):
    """
    RQ-VAE item tokenizer.

    Sinkhorn disabled by default (TIGER). Enable via sk_epsilon / sk_iters for LCRec.
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.logger = getLogger(__name__)

        self.hidden_sizes = config.get('rqvae_hidden_sizes', [768, 512, 256, 128])
        self.latent_size = self.hidden_sizes[-1]
        self.dropout = config.get('rqvae_dropout', 0.0)
        self.low_usage_threshold = config.get('rqvae_low_usage_threshold', 10)
        self.sk_epsilon = config.get('sk_epsilon', -1.0)
        self.sk_iters = config.get('sk_iters', 0)
        self.num_epochs = config.get('rqvae_epoch', 100)
        self.batch_size = config.get('ravae_batch_size', 256)
        self.lr = config.get('rqvae_lr', 0.001)
        self.beta = config.get('rqvae_beta', 0.25)
        self.verbose = config.get('rqvae_verbose', True)
        self.device = config.get('device', 'cpu')

    def fit(self, sent_embs: np.ndarray, train_mask: np.ndarray, **kwargs) -> None:
        self.logger.info(
            f'[RQ-VAE] Training: {self.n_codebooks} codebooks, '
            f'size {self.codebook_size}, latent {self.latent_size}'
        )

        train_embs = torch.FloatTensor(sent_embs[train_mask]).to(self.device)
        all_hidden_sizes = [sent_embs.shape[1]] + self.hidden_sizes

        model = RQVAEModel(
            hidden_sizes=all_hidden_sizes,
            n_codebooks=self.n_codebooks,
            codebook_size=self.codebook_size,
            dropout=self.dropout,
            low_usage_threshold=self.low_usage_threshold,
            sk_epsilon=self.sk_epsilon,
            sk_iters=self.sk_iters,
        ).to(self.device)

        # Check cached model
        import os
        model_path = kwargs.get('model_path')
        if model_path and os.path.exists(model_path):
            self.logger.info(f'[RQ-VAE] Loading model from {model_path}...')
            model.load_state_dict(torch.load(model_path, weights_only=False))
            self.model = model
            return

        model.generate_codebook(train_embs, self.device)
        optimizer = torch.optim.Adagrad(model.parameters(), lr=self.lr)
        dataloader = DataLoader(TensorDataset(train_embs), batch_size=self.batch_size, shuffle=True)

        model.train()
        for epoch in tqdm(range(self.num_epochs), desc='Training RQ-VAE'):
            total_loss = 0.0
            for batch in dataloader:
                x_batch = batch[0]
                optimizer.zero_grad()
                recon_x, quant_loss, _, _ = model(x_batch)
                loss = F.mse_loss(recon_x, x_batch) + self.beta * quant_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * x_batch.shape[0]

            if isinstance(self.verbose, int) and self.verbose > 0 and epoch % self.verbose == 0:
                self.logger.info(f'  Epoch {epoch}, Loss: {total_loss / len(dataloader.dataset):.4f}')

        if model_path:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(model.state_dict(), model_path)
            self.logger.info(f'[RQ-VAE] Model saved to {model_path}')

        self.model = model

    def tokenize(self, sent_embs: np.ndarray) -> Dict[str, tuple]:
        all_embs = torch.FloatTensor(sent_embs).to(self.device)
        self.model.eval()
        with torch.no_grad():
            sem_ids_list = []
            for i in range(0, all_embs.shape[0], self.batch_size):
                _, _, _, sem_ids = self.model(all_embs[i:i + self.batch_size])
                sem_ids_list.append(sem_ids.cpu().numpy())
            sem_ids = np.vstack(sem_ids_list)

        item2sem_ids = {}
        for i in range(sem_ids.shape[0]):
            item2sem_ids[str(i)] = tuple(sem_ids[i].tolist())

        self.logger.info(f'[RQ-VAE] Generated {len(item2sem_ids)} semantic IDs')
        return item2sem_ids

    def get_method_name(self) -> str:
        return "RQVAE"

    def get_cache_key(self) -> str:
        sk_suffix = f"_sk{self.sk_epsilon}_{self.sk_iters}" if self.sk_epsilon > 0 else ""
        return (
            f"RQVAE_nc{self.n_codebooks}_cs{self.codebook_size}_"
            f"ls{self.latent_size}{sk_suffix}"
        )
