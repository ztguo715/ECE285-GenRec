"""
OPQ item tokenizer using FAISS Optimized Product Quantization.
"""

import math
from logging import getLogger
from typing import Dict
import numpy as np
from genrec.tokenizers.base import AbstractItemTokenizer


class OPQTokenizer(AbstractItemTokenizer):
    """
    OPQ (Optimized Product Quantization) item tokenizer using FAISS.
    Uses FAISS's OPQ+IVF+PQ pipeline for compact semantic IDs.
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.logger = getLogger(__name__)

        self.n_codebook_bits = self._get_codebook_bits(self.codebook_size)
        self.index_factory = (
            f'OPQ{self.n_codebooks},'
            f'IVF1,'
            f'PQ{self.n_codebooks}x{self.n_codebook_bits}'
        )
        self.opq_use_gpu = config.get('opq_use_gpu', False)
        self.opq_gpu_id = config.get('opq_gpu_id', 0)
        self.faiss_omp_num_threads = config.get('faiss_omp_num_threads', 16)

    def _get_codebook_bits(self, codebook_size):
        x = math.log2(codebook_size)
        assert x.is_integer() and x >= 0, (
            f"Invalid codebook_size: {codebook_size}. Must be a power of 2."
        )
        return int(x)

    def fit(self, sent_embs: np.ndarray, train_mask: np.ndarray, **kwargs) -> None:
        import faiss

        if self.opq_use_gpu:
            res = faiss.StandardGpuResources()
            res.setTempMemory(1024 * 1024 * 512)
            co = faiss.GpuClonerOptions()
            co.useFloat16 = self.n_codebooks >= 56

        faiss.omp_set_num_threads(self.faiss_omp_num_threads)

        index = faiss.index_factory(
            sent_embs.shape[1], self.index_factory, faiss.METRIC_INNER_PRODUCT
        )

        self.logger.info(f'[OPQ] Training index with {self.index_factory}...')

        if self.opq_use_gpu:
            index = faiss.index_cpu_to_gpu(res, self.opq_gpu_id, index, co)
        index.train(sent_embs[train_mask])
        if self.opq_use_gpu:
            index = faiss.index_gpu_to_cpu(index)

        self.index = index

    def tokenize(self, sent_embs: np.ndarray) -> Dict[str, tuple]:
        import faiss

        self.index.reset()
        self.index.add(sent_embs)

        ivf_index = faiss.downcast_index(self.index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        ls = invlists.list_size(0)
        pq_codes = faiss.rev_swig_ptr(
            invlists.get_codes(0), ls * invlists.code_size
        )
        pq_codes = pq_codes.reshape(-1, invlists.code_size)

        faiss_sem_ids = []
        n_bytes = pq_codes.shape[1]
        for u8code in pq_codes:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)
            code = []
            for _ in range(self.n_codebooks):
                code.append(bs.read(self.n_codebook_bits))
            faiss_sem_ids.append(code)
        pq_codes = np.array(faiss_sem_ids)

        item2sem_ids = {}
        for i in range(pq_codes.shape[0]):
            item2sem_ids[str(i)] = tuple(pq_codes[i].tolist())

        self.logger.info(f'[OPQ] Generated semantic IDs for {len(item2sem_ids)} items')
        return item2sem_ids

    def get_method_name(self) -> str:
        return "OPQ"

    def get_pq_centroids(self) -> np.ndarray:
        """Return PQ centroids with shape (n_codebooks, codebook_size, dsub)."""
        import faiss

        if getattr(self, 'index', None) is None:
            raise RuntimeError('Call fit() and tokenize() before get_pq_centroids().')
        ivf_index = faiss.downcast_index(self.index.index)
        pq = ivf_index.pq
        return faiss.vector_to_array(pq.centroids).reshape(pq.M, pq.ksub, pq.dsub)

    def get_cache_key(self) -> str:
        return f"OPQ_nc{self.n_codebooks}_cs{self.codebook_size}"
