"""
Abstract base class for item tokenization methods.

These tokenizers convert item embeddings into discrete semantic IDs.
They are independent of model-level tokenizers (TIGER, RPG, etc.) and
can be used standalone or plugged into any model's tokenizer.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class AbstractItemTokenizer(ABC):
    """
    Base class for all item tokenization methods.

    A tokenizer converts item embeddings into discrete tokens (semantic IDs).
    Different methods (OPQ, RQ-VAE, RQ-KMeans, etc.) can be swapped across models.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.n_codebooks = config.get('n_codebooks', config.get('rq_n_codebooks', 3))
        self.codebook_size = config.get('codebook_size', config.get('rq_codebook_size', 256))

    @abstractmethod
    def fit(self, sent_embs: np.ndarray, train_mask: np.ndarray, **kwargs) -> None:
        """
        Fit tokenizer on training data.

        Args:
            sent_embs: Sentence embeddings for all items, shape (n_items, emb_dim)
            train_mask: Boolean mask indicating training items
        """
        raise NotImplementedError

    @abstractmethod
    def tokenize(self, sent_embs: np.ndarray) -> Dict[str, tuple]:
        """
        Encode items into semantic IDs using the fitted tokenizer.

        Args:
            sent_embs: Sentence embeddings to encode, shape (n_items, emb_dim)

        Returns:
            Dictionary mapping item index (str) to semantic ID tuple.
            Example: {'0': (12, 45, 78), '1': (23, 56, 89), ...}
        """
        raise NotImplementedError

    @abstractmethod
    def get_method_name(self) -> str:
        """Return the name of this tokenization method."""
        raise NotImplementedError

    def get_cache_key(self) -> str:
        """Generate cache key for this tokenizer configuration."""
        return (
            f"{self.get_method_name()}_"
            f"nc{self.n_codebooks}_"
            f"cs{self.codebook_size}"
        )
