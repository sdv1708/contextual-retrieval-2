from __future__ import annotations

from collections.abc import Sequence

import bm25s
from scipy.sparse import csc_matrix

from contextual_retrieval.domain import SparseVectorData
from contextual_retrieval.registry import SparseEncoderSpec

_EMPTY_SPARSE = SparseVectorData(indices=(), values=())


class BM25SSparseEncoder:
    """Fits corpus-level bm25s weights and emits Qdrant-compatible Sparse Vectors."""

    def __init__(self, spec: SparseEncoderSpec) -> None:
        self._spec = spec
        self._vocab: dict[str, int] | None = None

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) if self._vocab is not None else 0

    def _stopwords_arg(self) -> str | list[str]:
        sw = self._spec.stopwords
        if sw is None or sw == "":
            return []
        return list(sw) if isinstance(sw, tuple) else sw

    def fit_transform_corpus(self, texts: Sequence[str]) -> list[SparseVectorData]:
        if not texts:
            self._vocab = {}
            return []

        tokenized = bm25s.tokenize(
            list(texts),
            lower=True,
            token_pattern=self._spec.token_pattern,
            stopwords=self._stopwords_arg(),
            return_ids=True,
            show_progress=False,
            allow_empty=True,
        )
        # bm25s.index() fails when no tokens survive tokenization/stopword removal.
        if not tokenized.vocab:
            self._vocab = {}
            return [_EMPTY_SPARSE for _ in texts]

        retriever = bm25s.BM25(
            k1=self._spec.k1,
            b=self._spec.b,
            method=self._spec.method,
        )
        retriever.index(tokenized, create_empty_token=True, show_progress=False)

        scores = retriever.scores
        # Use indptr length rather than len(vocab_dict) so synthetic empty-doc tokens are excluded.
        num_cols = int(len(scores["indptr"]) - 1)
        self._vocab = {
            token: int(tid)
            for token, tid in retriever.vocab_dict.items()
            if 0 <= int(tid) < num_cols
        }

        csr = csc_matrix(
            (scores["data"], scores["indices"], scores["indptr"]),
            shape=(int(scores["num_docs"]), num_cols),
        ).tocsr()
        csr.eliminate_zeros()

        indptr = csr.indptr.tolist()
        col_indices: list[int] = csr.indices.tolist()
        weights: list[float] = csr.data.tolist()

        vectors: list[SparseVectorData] = []
        for row_idx in range(len(texts)):
            start = indptr[row_idx]
            end = indptr[row_idx + 1]
            if start == end:
                vectors.append(_EMPTY_SPARSE)
                continue
            vectors.append(
                SparseVectorData.model_construct(
                    indices=tuple(col_indices[start:end]),
                    values=tuple(weights[start:end]),
                )
            )
        return vectors

    def encode_queries(self, queries: Sequence[str]) -> list[SparseVectorData]:
        if self._vocab is None:
            raise RuntimeError(
                "BM25SSparseEncoder must be fitted on a corpus before encoding queries"
            )
        if not queries:
            return []
        if not self._vocab:
            return [_EMPTY_SPARSE for _ in queries]

        tokenized_queries = bm25s.tokenize(
            list(queries),
            lower=True,
            token_pattern=self._spec.token_pattern,
            stopwords=self._stopwords_arg(),
            return_ids=False,
            show_progress=False,
            allow_empty=True,
        )

        # Query TF weights paired with precomputed bm25s doc weights reproduce exact bm25s scores.
        vectors: list[SparseVectorData] = []
        for tokens in tokenized_queries:
            counts: dict[int, float] = {}
            for token in tokens:
                tid = self._vocab.get(token)
                if tid is not None:
                    counts[tid] = counts.get(tid, 0.0) + 1.0
            if not counts:
                vectors.append(_EMPTY_SPARSE)
                continue
            ordered = sorted(counts.items())
            vectors.append(
                SparseVectorData(
                    indices=tuple(tid for tid, _ in ordered),
                    values=tuple(val for _, val in ordered),
                )
            )
        return vectors
