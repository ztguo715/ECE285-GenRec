"""
Unique Item ID tokenizer — uses item IDs directly without embedding-based tokenization.
"""

from typing import Dict
import numpy as np
from genrec.tokenizers.base import AbstractItemTokenizer


class UniqueItemIDTokenizer(AbstractItemTokenizer):
    """Identity tokenizer — each item maps to its own unique ID."""

    def fit(self, sent_embs: np.ndarray, train_mask: np.ndarray, **kwargs) -> None:
        pass

    def tokenize(self, sent_embs: np.ndarray) -> Dict[str, tuple]:
        n_items = sent_embs.shape[0]
        return {str(i): (i,) for i in range(n_items)}

    def get_method_name(self) -> str:
        return "unique_item_id"

    def get_cache_key(self) -> str:
        return "unique_item_id"
