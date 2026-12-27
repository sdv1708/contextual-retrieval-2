from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import bm25s
from scipy.sparse import csc_matrix

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import InputType, SparseEmbeddingStats, SparseVectorData
from contextual_retrieval.registry import SparseEncoderSpec

SPARSE_EMBEDDINGS_NAMESPACE = "sparse_embeddings"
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


class LearnedSparseEncoder(Protocol):
    @property
    def encoder_spec(self) -> SparseEncoderSpec: ...

    def encode(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> list[SparseVectorData]: ...


def _is_canonical_sparse_vector(sv: SparseVectorData) -> bool:
    prev = -1
    for idx, val in zip(sv.indices, sv.values, strict=True):
        if idx <= prev or val == 0.0 or not math.isfinite(val):
            return False
        prev = idx
    return True


def _canonicalize_sparse_vector(
    indices: Iterable[Any],
    values: Iterable[Any],
) -> SparseVectorData:
    raw_indices = indices.tolist() if hasattr(indices, "tolist") else list(indices)
    raw_values = values.tolist() if hasattr(values, "tolist") else list(values)
    if len(raw_indices) != len(raw_values):
        raise ValueError(
            f"Sparse vector indices ({len(raw_indices)}) != values ({len(raw_values)})"
        )
    merged: dict[int, float] = {}
    for raw_idx, raw_val in zip(raw_indices, raw_values, strict=True):
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite sparse vector weight: {val}")
        if val == 0.0:
            continue
        idx = int(raw_idx)
        merged[idx] = merged.get(idx, 0.0) + val

    ordered = sorted((idx, val) for idx, val in merged.items() if val != 0.0)
    if not ordered:
        return _EMPTY_SPARSE
    return SparseVectorData.model_construct(
        indices=tuple(idx for idx, _ in ordered),
        values=tuple(val for _, val in ordered),
    )


class FastEmbedSparseEncoder:
    """Lazy ONNX-backed learned sparse encoder (SPLADE / miniCOIL) via FastEmbed."""

    def __init__(
        self,
        spec: SparseEncoderSpec,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        if spec.provider != "fastembed" or not spec.model_id:
            raise ValueError(
                f"FastEmbedSparseEncoder requires provider='fastembed' and model_id, got {spec}"
            )
        self._spec = spec
        self._cache_dir = cache_dir
        self._model: Any | None = None

    @property
    def encoder_spec(self) -> SparseEncoderSpec:
        return self._spec

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            kwargs: dict[str, Any] = {"model_name": self._spec.model_id}
            if self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(self._cache_dir)
            if self._spec.threads is not None:
                kwargs["threads"] = self._spec.threads
            bm25_params = self._spec.fastembed_bm25_params()
            if bm25_params:
                kwargs["k"] = bm25_params["k1"]
                kwargs["b"] = bm25_params["b"]
                if "avg_len" in bm25_params:
                    kwargs["avg_len"] = bm25_params["avg_len"]
            self._model = SparseTextEmbedding(**kwargs)
        return self._model

    def encode(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> list[SparseVectorData]:
        if not texts:
            return []
        model = self._get_model()
        text_list = list(texts)
        if input_type == "query":
            raw_embeddings = list(model.query_embed(text_list, batch_size=self._spec.batch_size))
        else:
            raw_embeddings = list(model.passage_embed(text_list, batch_size=self._spec.batch_size))

        if len(raw_embeddings) != len(text_list):
            raise RuntimeError(
                f"FastEmbed returned {len(raw_embeddings)} sparse vectors for "
                f"{len(text_list)} texts"
            )
        return [
            _canonicalize_sparse_vector(item.indices, item.values)
            for item in raw_embeddings
        ]


def create_learned_sparse_encoder(
    spec: SparseEncoderSpec,
    *,
    cache_dir: Path | None = None,
) -> LearnedSparseEncoder:
    if spec.provider == "fastembed":
        return FastEmbedSparseEncoder(spec, cache_dir=cache_dir)
    raise ValueError(f"Unsupported learned sparse provider '{spec.provider}'")


def sparse_embedding_cache_payload(
    spec: SparseEncoderSpec,
    text: str,
    input_type: InputType,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "input_type": input_type,
        "requires_idf": spec.requires_idf,
        "text": text,
    }
    payload.update(spec.fastembed_bm25_params())
    return payload


class CachedSparseEncoder:
    def __init__(self, encoder: LearnedSparseEncoder, cache: ArtifactCache) -> None:
        self._encoder = encoder
        self._cache = cache

    @property
    def encoder_spec(self) -> SparseEncoderSpec:
        return self._encoder.encoder_spec

    def encode_texts(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> tuple[list[SparseVectorData], SparseEmbeddingStats]:
        spec = self._encoder.encoder_spec
        model_id = spec.model_id or spec.provider
        if not texts:
            return [], SparseEmbeddingStats(model_id=model_id)

        unique_texts = list(dict.fromkeys(texts))
        payloads = [sparse_embedding_cache_payload(spec, text, input_type) for text in unique_texts]
        cached_entries = self._cache.get_many(SPARSE_EMBEDDINGS_NAMESPACE, payloads)

        vectors_by_text: dict[str, SparseVectorData] = {}
        missing_texts: list[str] = []
        for text, entry in zip(unique_texts, cached_entries, strict=True):
            if entry is not None:
                vectors_by_text[text] = SparseVectorData.model_validate(entry)
            else:
                missing_texts.append(text)

        cache_hits = len(vectors_by_text)
        inference_batches = 0
        encoding_latency_s = 0.0

        for start in range(0, len(missing_texts), spec.batch_size):
            batch_texts = missing_texts[start : start + spec.batch_size]
            t0 = time.perf_counter()
            raw_vectors = self._encoder.encode(batch_texts, input_type)
            encoding_latency_s += time.perf_counter() - t0
            inference_batches += 1

            if len(raw_vectors) != len(batch_texts):
                raise RuntimeError(
                    f"Sparse encoder returned {len(raw_vectors)} vectors for "
                    f"{len(batch_texts)} texts"
                )

            to_store: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for text, vec in zip(batch_texts, raw_vectors, strict=True):
                canonical = (
                    vec
                    if _is_canonical_sparse_vector(vec)
                    else _canonicalize_sparse_vector(vec.indices, vec.values)
                )
                vectors_by_text[text] = canonical
                to_store.append(
                    (sparse_embedding_cache_payload(spec, text, input_type), canonical.model_dump())
                )
            self._cache.put_many(SPARSE_EMBEDDINGS_NAMESPACE, to_store)

        final_vectors = [vectors_by_text[text] for text in texts]
        stats = SparseEmbeddingStats(
            model_id=model_id,
            cache_hits=cache_hits,
            cache_misses=len(missing_texts),
            inference_batches=inference_batches,
            encoding_latency_s=encoding_latency_s,
        )
        return final_vectors, stats
