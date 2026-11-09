"""
Item tokenization methods for generative recommendation models.

Available tokenizers:
- UniqueItemID: Direct item IDs, no embedding-based tokenization
- OPQ: Optimized Product Quantization via FAISS (VQRec, RPG)
- RQVAE: Residual Quantization with VAE (TIGER)
- RQKMeans: Residual Quantization via K-Means (TIGER, PSID)
"""

from genrec.tokenizers.base import AbstractItemTokenizer
from genrec.tokenizers.unique_item_id import UniqueItemIDTokenizer
from genrec.tokenizers.opq import OPQTokenizer
from genrec.tokenizers.rq_vae import RQVAETokenizer
from genrec.tokenizers.rq_kmeans import RQKMeansTokenizer

__all__ = [
    'AbstractItemTokenizer',
    'UniqueItemIDTokenizer',
    'OPQTokenizer',
    'RQVAETokenizer',
    'RQKMeansTokenizer',
]

TOKENIZER_REGISTRY = {
    'unique_item_id': UniqueItemIDTokenizer,
    'opq': OPQTokenizer,
    'rq_vae': RQVAETokenizer,
    'rq_kmeans': RQKMeansTokenizer,
}


def get_item_tokenizer(name: str):
    """Get item tokenizer class by name."""
    if name not in TOKENIZER_REGISTRY:
        raise ValueError(
            f"Unknown tokenizer: {name}. "
            f"Available: {list(TOKENIZER_REGISTRY.keys())}"
        )
    return TOKENIZER_REGISTRY[name]
