"""
RQ-KMeans item tokenizer using FAISS IndexResidualQuantizer.

Uses FAISS's optimized C++ implementation for residual quantization
with K-Means clustering. Much faster than RQ-VAE (no gradient descent).
"""

from logging import getLogger
from typing import Dict
import numpy as np
from genrec.tokenizers.base import AbstractItemTokenizer


class RQKMeansTokenizer(AbstractItemTokenizer):
    """
    RQ-KMeans item tokenizer using FAISS IndexResidualQuantizer.

    Advantages over RQ-VAE:
    - Very fast (optimized C++ with SIMD)
    - No training loop needed (single-pass K-Means)
    - GPU support (if FAISS compiled with CUDA)
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.logger = getLogger(__name__)
        self.faiss_omp_num_threads = config.get('faiss_omp_num_threads', 32)
        self.metric = config.get('faiss_metric', 'inner_product')

    def fit(self, sent_embs: np.ndarray, train_mask: np.ndarray, **kwargs) -> None:
        import faiss

        self.logger.info(
            f'[RQ-KMeans] Training: {self.n_codebooks} levels, '
            f'{self.codebook_size} clusters/level, metric={self.metric}'
        )

        self._n_bits = int(np.log2(self.codebook_size))
        if 2 ** self._n_bits != self.codebook_size:
            raise ValueError(
                f'codebook_size must be a power of 2. Got {self.codebook_size}'
            )

        faiss.omp_set_num_threads(self.faiss_omp_num_threads)

        if self.metric == 'inner_product':
            metric_type = faiss.METRIC_INNER_PRODUCT
        elif self.metric == 'l2':
            metric_type = faiss.METRIC_L2
        else:
            raise ValueError(f'Unknown metric: {self.metric}')

        emb_dim = sent_embs.shape[1]
        train_embs = sent_embs[train_mask]

        self.logger.info(f'[RQ-KMeans] Creating IndexResidualQuantizer (d={emb_dim})...')
        self.index = faiss.IndexResidualQuantizer(
            emb_dim, self.n_codebooks, self._n_bits, metric_type
        )

        self.logger.info(f'[RQ-KMeans] Training on {train_embs.shape[0]} items...')
        self.index.train(train_embs)

    def tokenize(self, sent_embs: np.ndarray) -> Dict[str, tuple]:
        import faiss

        n_items = sent_embs.shape[0]
        self.logger.info(f'[RQ-KMeans] Encoding {n_items} items...')

        uint8_code = self.index.rq.compute_codes(sent_embs)
        n_bytes = uint8_code.shape[1]

        faiss_sem_ids = []
        for u8_code in uint8_code:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8_code), n_bytes)
            code = []
            for _ in range(self.n_codebooks):
                code.append(bs.read(self._n_bits))
            faiss_sem_ids.append(code)
        faiss_sem_ids = np.array(faiss_sem_ids, dtype=np.int32)

        item2sem_ids = {}
        for i in range(n_items):
            item2sem_ids[str(i)] = tuple(faiss_sem_ids[i].tolist())

        self.logger.info(f'[RQ-KMeans] Generated semantic IDs for {len(item2sem_ids)} items')
        return item2sem_ids

    def get_method_name(self) -> str:
        return "RQKMeans"

    def get_rq_centroids(self, emb_dim: int) -> np.ndarray:
        """Return RQ codebook centroids with shape (n_codebooks, codebook_size, emb_dim)."""
        import faiss

        if getattr(self, 'index', None) is None:
            raise RuntimeError('Call fit() before get_rq_centroids().')
        flat = faiss.vector_to_array(self.index.rq.codebooks)
        return flat.reshape(self.n_codebooks, self.codebook_size, emb_dim)

    def get_cache_key(self) -> str:
        return (
            f"RQKMeans_nc{self.n_codebooks}_"
            f"cs{self.codebook_size}_{self.metric}"
        )
