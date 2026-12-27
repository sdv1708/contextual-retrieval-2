from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel
from voyageai.client import Client as VoyageClient
from voyageai.error import (
    APIConnectionError,
    InvalidRequestError,
    RateLimitError,
    ServerError,
    ServiceUnavailableError,
    Timeout,
)

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import TokenCounter
from contextual_retrieval.domain import (
    ContextualizedEmbeddingBatch,
    Corpus,
    EmbeddingBatch,
    EmbeddingStats,
    InputType,
)
from contextual_retrieval.registry import ModelSpec

DENSE_EMBEDDINGS_NAMESPACE = "dense_embeddings"
CONTEXTUALIZED_EMBEDDINGS_NAMESPACE = "contextualized_dense_embeddings"

_TRANSIENT_VOYAGE_ERRORS: tuple[type[Exception], ...] = (
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    APIConnectionError,
    ServerError,
)


class CachedDenseVector(BaseModel):
    vector: list[float]
    tokens: int


class CachedDocumentVectors(BaseModel):
    vectors: list[list[float]]
    tokens: int


@dataclass(frozen=True)
class DocumentChunkGroup:
    chunk_texts: tuple[str, ...]
    corpus_indices: tuple[int, ...]


class DenseEmbedder(Protocol):
    @property
    def model_spec(self) -> ModelSpec: ...

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch: ...


def resolve_voyage_api_key(api_key: str | None) -> str:
    resolved_key = api_key or os.environ.get("VOYAGE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "VOYAGE_API_KEY is not set. Add it to your .env file or environment."
        )
    return resolved_key


def call_with_voyage_retry[T](
    fn: Callable[[], T],
    *,
    max_retries: int,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except _TRANSIENT_VOYAGE_ERRORS:
            if attempt >= max_retries:
                raise
            sleep_fn(min(16.0, float(2**attempt)))
    raise RuntimeError("Unreachable retry loop exit")


def _validate_vectors(
    vectors: Sequence[Sequence[float]],
    expected_count: int,
    dimensions: int,
    item_label: str,
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {expected_count} {item_label}"
        )
    validated: list[list[float]] = []
    for vec in vectors:
        if len(vec) != dimensions:
            raise RuntimeError(f"Expected vector dimension {dimensions}, got {len(vec)}")
        validated.append([float(v) for v in vec])
    return validated


def _build_embedding_stats(
    spec: ModelSpec,
    *,
    cache_hits: int,
    cache_misses: int,
    external_calls: int,
    cached_tokens: int,
    uncached_tokens: int,
) -> EmbeddingStats:
    total_tokens = cached_tokens + uncached_tokens
    return EmbeddingStats(
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        external_calls=external_calls,
        total_tokens=total_tokens,
        uncached_tokens=uncached_tokens,
        estimated_cost_usd=tokens_to_usd(total_tokens, spec.cost_per_million_tokens_usd),
        actual_run_cost_usd=tokens_to_usd(uncached_tokens, spec.cost_per_million_tokens_usd),
    )


class VoyageDenseEmbedder:
    def __init__(self, model_spec: ModelSpec, api_key: str | None = None) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client: VoyageClient | None = None

    @property
    def model_spec(self) -> ModelSpec:
        return self._model_spec

    def _get_client(self) -> VoyageClient:
        if self._client is None:
            self._client = VoyageClient(
                api_key=resolve_voyage_api_key(self._api_key),
                max_retries=self._model_spec.max_retries,
            )
        return self._client

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        response = self._get_client().embed(
            texts=list(texts),
            model=self._model_spec.model_id,
            input_type=input_type,
            output_dimension=self._model_spec.dimensions,
        )
        vectors = [[float(v) for v in row] for row in response.embeddings]
        return EmbeddingBatch(vectors=vectors, total_tokens=int(response.total_tokens))


def create_dense_embedder(model_spec: ModelSpec) -> DenseEmbedder:
    if model_spec.provider == "voyage":
        return VoyageDenseEmbedder(model_spec)
    raise ValueError(f"Unsupported embedding provider '{model_spec.provider}'")


def _apportion_tokens(texts: Sequence[str], total_tokens: int) -> list[int]:
    # Distribute batch tokens proportionally by text length while preserving exact integer sum.
    if not texts:
        return []
    if total_tokens <= 0:
        return [0] * len(texts)
    weights = [max(1, len(text)) for text in texts]
    weight_sum = sum(weights)
    exact = [(total_tokens * w) / weight_sum for w in weights]
    floors = [int(v) for v in exact]
    remainder = total_tokens - sum(floors)
    order = sorted(range(len(texts)), key=lambda i: exact[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors


def tokens_to_usd(tokens: int, cost_per_million_usd: float) -> float:
    return (tokens / 1_000_000.0) * cost_per_million_usd


def dense_embedding_cache_payload(
    spec: ModelSpec,
    text: str,
    input_type: InputType,
) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "dimensions": spec.dimensions,
        "input_type": input_type,
        "text": text,
    }


def _partition_cached_embeddings(
    cache: ArtifactCache,
    spec: ModelSpec,
    texts: Sequence[str],
    input_type: InputType,
) -> tuple[dict[str, CachedDenseVector], list[str]]:
    if not texts:
        return {}, []
    unique_texts = list(dict.fromkeys(texts))
    payloads = [dense_embedding_cache_payload(spec, text, input_type) for text in unique_texts]
    cached_entries = cache.get_many(DENSE_EMBEDDINGS_NAMESPACE, payloads)
    cached_by_text: dict[str, CachedDenseVector] = {}
    missing: list[str] = []
    for text, entry in zip(unique_texts, cached_entries, strict=True):
        if entry is not None:
            cached_by_text[text] = CachedDenseVector.model_validate(entry)
        else:
            missing.append(text)
    return cached_by_text, missing


def inspect_embedding_cache(
    cache: ArtifactCache,
    spec: ModelSpec,
    texts: Sequence[str],
    input_type: InputType,
) -> tuple[int, list[str]]:
    cached_by_text, missing = _partition_cached_embeddings(cache, spec, texts, input_type)
    return len(cached_by_text), missing


class CachedDenseEmbedder:
    def __init__(self, embedder: DenseEmbedder, cache: ArtifactCache) -> None:
        self._embedder = embedder
        self._cache = cache

    @property
    def model_spec(self) -> ModelSpec:
        return self._embedder.model_spec

    def _payload(self, text: str, input_type: InputType) -> dict[str, Any]:
        return dense_embedding_cache_payload(self._embedder.model_spec, text, input_type)

    def embed_texts(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> tuple[list[list[float]], EmbeddingStats]:
        if not texts:
            return [], EmbeddingStats()

        spec = self._embedder.model_spec
        cached_by_text, missing_texts = _partition_cached_embeddings(
            self._cache,
            spec,
            texts,
            input_type,
        )
        vectors_by_text = {text: entry.vector for text, entry in cached_by_text.items()}
        cache_hits = len(cached_by_text)
        cached_tokens = sum(entry.tokens for entry in cached_by_text.values())

        external_calls = 0
        uncached_tokens = 0

        for start in range(0, len(missing_texts), spec.max_batch_size):
            batch_texts = missing_texts[start : start + spec.max_batch_size]
            batch_result = self._embedder.embed(batch_texts, input_type)
            external_calls += 1

            validated = _validate_vectors(
                batch_result.vectors,
                len(batch_texts),
                spec.dimensions,
                "texts",
            )
            allocated = _apportion_tokens(batch_texts, batch_result.total_tokens)
            uncached_tokens += batch_result.total_tokens

            to_store: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for text, vec, tok in zip(batch_texts, validated, allocated, strict=True):
                entry = CachedDenseVector(vector=vec, tokens=tok)
                vectors_by_text[text] = entry.vector
                to_store.append((self._payload(text, input_type), entry.model_dump()))

            self._cache.put_many(DENSE_EMBEDDINGS_NAMESPACE, to_store)

        final_vectors = [vectors_by_text[text] for text in texts]
        stats = _build_embedding_stats(
            spec,
            cache_hits=cache_hits,
            cache_misses=len(missing_texts),
            external_calls=external_calls,
            cached_tokens=cached_tokens,
            uncached_tokens=uncached_tokens,
        )
        return final_vectors, stats


class ContextualizedDenseEmbedder(Protocol):
    @property
    def model_spec(self) -> ModelSpec: ...

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch: ...

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch: ...


class VoyageContextualizedEmbedder:
    def __init__(
        self,
        model_spec: ModelSpec,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client: Any | None = client
        self._sleep_fn = sleep_fn

    @property
    def model_spec(self) -> ModelSpec:
        return self._model_spec

    def _get_client(self) -> Any:
        if self._client is None:
            # Disable SDK-internal retries so call_with_voyage_retry controls backoff cleanly.
            self._client = VoyageClient(
                api_key=resolve_voyage_api_key(self._api_key),
                max_retries=1,
            )
        return self._client

    def _call_with_retry[T](self, fn: Callable[[], T]) -> T:
        return call_with_voyage_retry(
            fn,
            max_retries=self._model_spec.max_retries,
            sleep_fn=self._sleep_fn,
        )

    @staticmethod
    def _ordered_results(response: Any, expected_count: int) -> list[Any]:
        ordered = sorted(response.results, key=lambda item: int(item.index))
        indices = [int(item.index) for item in ordered]
        if indices != list(range(expected_count)):
            raise RuntimeError(
                f"Voyage contextualized_embed returned indices {indices}, "
                f"expected 0..{expected_count - 1}"
            )
        return ordered

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch:
        payload = [list(doc) for doc in documents]
        if not payload:
            return ContextualizedEmbeddingBatch(document_vectors=[], total_tokens=0)

        response = self._call_with_retry(
            lambda: self._get_client().contextualized_embed(
                inputs=payload,
                model=self._model_spec.model_id,
                input_type="document",
                output_dimension=self._model_spec.dimensions,
            )
        )
        ordered = self._ordered_results(response, len(payload))
        doc_vectors = [
            [[float(v) for v in vec] for vec in item.embeddings]
            for item in ordered
        ]
        return ContextualizedEmbeddingBatch(
            document_vectors=doc_vectors,
            total_tokens=int(response.total_tokens),
        )

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        if not queries:
            return EmbeddingBatch(vectors=[], total_tokens=0)

        payload = [[q] for q in queries]
        response = self._call_with_retry(
            lambda: self._get_client().contextualized_embed(
                inputs=payload,
                model=self._model_spec.model_id,
                input_type="query",
                output_dimension=self._model_spec.dimensions,
            )
        )
        ordered = self._ordered_results(response, len(payload))
        vectors: list[list[float]] = []
        for item in ordered:
            if len(item.embeddings) != 1:
                raise RuntimeError(
                    f"Expected 1 vector for query index {item.index}, got {len(item.embeddings)}"
                )
            vectors.append([float(v) for v in item.embeddings[0]])
        return EmbeddingBatch(vectors=vectors, total_tokens=int(response.total_tokens))


def create_contextualized_embedder(model_spec: ModelSpec) -> ContextualizedDenseEmbedder:
    if model_spec.provider != "voyage":
        raise ValueError(f"Unsupported contextualized embedding provider '{model_spec.provider}'")
    if not model_spec.contextualized:
        raise ValueError(
            f"Model '{model_spec.model_id}' is not configured as a contextualized embedding model"
        )
    return VoyageContextualizedEmbedder(model_spec)


def contextualized_doc_cache_payload(
    spec: ModelSpec,
    chunk_texts: Sequence[str],
) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "dimensions": spec.dimensions,
        "input_type": "document",
        "chunks": list(chunk_texts),
    }


def group_corpus_documents(
    corpus: Corpus,
    spec: ModelSpec,
    token_counter: TokenCounter,
) -> list[DocumentChunkGroup]:
    """Group Chunks by parent Document in original_index order, windowing oversized Documents."""
    groups: list[DocumentChunkGroup] = []
    offset = 0
    max_doc_tokens = spec.max_tokens_per_document

    for doc in corpus.documents:
        if not doc.chunks:
            continue
        indexed = sorted(
            ((offset + i, i, chunk) for i, chunk in enumerate(doc.chunks)),
            key=lambda item: (item[2].original_index, item[1]),
        )
        offset += len(doc.chunks)

        # Fast upper bound: UTF-8 byte length >= BPE token count, skipping tokenizer on normal docs.
        if sum(len(chunk.content.encode("utf-8")) for _, _, chunk in indexed) <= max_doc_tokens:
            groups.append(
                DocumentChunkGroup(
                    chunk_texts=tuple(chunk.content for _, _, chunk in indexed),
                    corpus_indices=tuple(flat_idx for flat_idx, _, _ in indexed),
                )
            )
            continue

        cur_texts: list[str] = []
        cur_indices: list[int] = []
        cur_tokens = 0
        for flat_idx, _, chunk in indexed:
            chunk_toks = token_counter(chunk.content)
            if cur_texts and cur_tokens + chunk_toks > max_doc_tokens:
                groups.append(
                    DocumentChunkGroup(
                        chunk_texts=tuple(cur_texts),
                        corpus_indices=tuple(cur_indices),
                    )
                )
                cur_texts = []
                cur_indices = []
                cur_tokens = 0
            cur_texts.append(chunk.content)
            cur_indices.append(flat_idx)
            cur_tokens += chunk_toks

        if cur_texts:
            groups.append(
                DocumentChunkGroup(
                    chunk_texts=tuple(cur_texts),
                    corpus_indices=tuple(cur_indices),
                )
            )

    return groups


def _partition_cached_doc_groups(
    cache: ArtifactCache,
    spec: ModelSpec,
    groups: Sequence[DocumentChunkGroup],
) -> tuple[dict[tuple[str, ...], CachedDocumentVectors], list[tuple[str, ...]]]:
    if not groups:
        return {}, []
    unique_keys = list(dict.fromkeys(group.chunk_texts for group in groups))
    payloads = [contextualized_doc_cache_payload(spec, key) for key in unique_keys]
    cached_entries = cache.get_many(CONTEXTUALIZED_EMBEDDINGS_NAMESPACE, payloads)

    cached_by_key: dict[tuple[str, ...], CachedDocumentVectors] = {}
    missing: list[tuple[str, ...]] = []
    for key, entry in zip(unique_keys, cached_entries, strict=True):
        if entry is not None:
            cached_by_key[key] = CachedDocumentVectors.model_validate(entry)
        else:
            missing.append(key)
    return cached_by_key, missing


def inspect_contextualized_doc_cache(
    cache: ArtifactCache,
    spec: ModelSpec,
    groups: Sequence[DocumentChunkGroup],
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    cached_by_key, missing = _partition_cached_doc_groups(cache, spec, groups)
    return list(cached_by_key.keys()), missing


def _pack_document_batches(
    doc_groups: Sequence[tuple[str, ...]],
    spec: ModelSpec,
    token_counter: TokenCounter,
) -> list[list[tuple[str, ...]]]:
    batches: list[list[tuple[str, ...]]] = []
    cur_batch: list[tuple[str, ...]] = []
    cur_chunks = 0
    cur_tokens = 0

    for group in doc_groups:
        group_chunks = len(group)
        group_tokens = sum(token_counter(text) for text in group)
        exceeds_limits = cur_batch and (
            len(cur_batch) + 1 > spec.max_batch_size
            or cur_chunks + group_chunks > spec.max_chunks_per_batch
            or cur_tokens + group_tokens > spec.max_tokens_per_batch
        )
        if exceeds_limits:
            batches.append(cur_batch)
            cur_batch = []
            cur_chunks = 0
            cur_tokens = 0
        cur_batch.append(group)
        cur_chunks += group_chunks
        cur_tokens += group_tokens

    if cur_batch:
        batches.append(cur_batch)
    return batches


def _pack_query_batches(
    queries: Sequence[str],
    spec: ModelSpec,
    token_counter: TokenCounter | None = None,
) -> list[list[str]]:
    batches: list[list[str]] = []
    cur_batch: list[str] = []
    cur_tokens = 0

    for query in queries:
        byte_len = len(query.encode("utf-8"))
        q_tokens = (
            token_counter(query)
            if token_counter is not None and byte_len > spec.max_tokens_per_batch
            else byte_len
        )
        if cur_batch and (
            len(cur_batch) + 1 > spec.max_batch_size
            or cur_tokens + q_tokens > spec.max_tokens_per_batch
        ):
            batches.append(cur_batch)
            cur_batch = []
            cur_tokens = 0
        cur_batch.append(query)
        cur_tokens += q_tokens

    if cur_batch:
        batches.append(cur_batch)
    return batches


class CachedContextualizedEmbedder:
    def __init__(
        self,
        embedder: ContextualizedDenseEmbedder,
        cache: ArtifactCache,
    ) -> None:
        self._embedder = embedder
        self._cache = cache

    @property
    def model_spec(self) -> ModelSpec:
        return self._embedder.model_spec

    def _validate_doc_batch(
        self,
        batch_groups: Sequence[tuple[str, ...]],
        doc_vectors: Sequence[Sequence[Sequence[float]]],
    ) -> list[list[list[float]]]:
        spec = self._embedder.model_spec
        if len(doc_vectors) != len(batch_groups):
            raise RuntimeError(
                f"Embedder returned {len(doc_vectors)} documents for {len(batch_groups)} groups"
            )
        return [
            _validate_vectors(vecs, len(group), spec.dimensions, "chunks")
            for group, vecs in zip(batch_groups, doc_vectors, strict=True)
        ]

    def _store_doc_batch(
        self,
        batch_groups: Sequence[tuple[str, ...]],
        batch_vecs: Sequence[list[list[float]]],
        batch_tokens: int,
        vectors_by_key: dict[tuple[str, ...], list[list[float]]],
    ) -> None:
        spec = self._embedder.model_spec
        allocated = _apportion_tokens(
            ["".join(group) for group in batch_groups],
            batch_tokens,
        )
        to_store: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for group, vecs, tok in zip(batch_groups, batch_vecs, allocated, strict=True):
            entry = CachedDocumentVectors(vectors=vecs, tokens=tok)
            vectors_by_key[group] = entry.vectors
            to_store.append((contextualized_doc_cache_payload(spec, group), entry.model_dump()))
        self._cache.put_many(CONTEXTUALIZED_EMBEDDINGS_NAMESPACE, to_store)

    def _embed_single_doc_split(
        self,
        chunks: tuple[str, ...],
    ) -> tuple[list[list[float]], int, int]:
        try:
            batch = self._embedder.embed_documents([chunks])
            validated = self._validate_doc_batch([chunks], batch.document_vectors)
            return validated[0], batch.total_tokens, 1
        except InvalidRequestError:
            if len(chunks) <= 1:
                raise
            mid = len(chunks) // 2
            left_vecs, left_tok, left_calls = self._embed_single_doc_split(chunks[:mid])
            right_vecs, right_tok, right_calls = self._embed_single_doc_split(chunks[mid:])
            return left_vecs + right_vecs, left_tok + right_tok, left_calls + right_calls

    def _embed_and_cache_doc_batch(
        self,
        batch_groups: Sequence[tuple[str, ...]],
        vectors_by_key: dict[tuple[str, ...], list[list[float]]],
    ) -> tuple[int, int]:
        try:
            batch = self._embedder.embed_documents(batch_groups)
            validated = self._validate_doc_batch(batch_groups, batch.document_vectors)
            self._store_doc_batch(batch_groups, validated, batch.total_tokens, vectors_by_key)
            return batch.total_tokens, 1
        except InvalidRequestError:
            if len(batch_groups) > 1:
                mid = len(batch_groups) // 2
                left_tok, left_calls = self._embed_and_cache_doc_batch(
                    batch_groups[:mid],
                    vectors_by_key,
                )
                right_tok, right_calls = self._embed_and_cache_doc_batch(
                    batch_groups[mid:],
                    vectors_by_key,
                )
                return left_tok + right_tok, left_calls + right_calls

            single_doc = batch_groups[0]
            if len(single_doc) > 1:
                # Reassemble bisected halves under the requested group key so replays avoid errors.
                mid = len(single_doc) // 2
                left_vecs, left_tok, left_calls = self._embed_single_doc_split(single_doc[:mid])
                right_vecs, right_tok, right_calls = self._embed_single_doc_split(single_doc[mid:])
                total_tok = left_tok + right_tok
                self._store_doc_batch(
                    [single_doc],
                    [left_vecs + right_vecs],
                    total_tok,
                    vectors_by_key,
                )
                return total_tok, left_calls + right_calls
            raise

    def _embed_query_batch_with_fallback(
        self,
        batch_queries: Sequence[str],
    ) -> tuple[list[list[float]], int, int]:
        spec = self._embedder.model_spec
        try:
            batch = self._embedder.embed_queries(batch_queries)
            validated = _validate_vectors(
                batch.vectors,
                len(batch_queries),
                spec.dimensions,
                "queries",
            )
            return validated, batch.total_tokens, 1
        except InvalidRequestError:
            if len(batch_queries) > 1:
                mid = len(batch_queries) // 2
                left_vecs, left_tok, left_calls = self._embed_query_batch_with_fallback(
                    batch_queries[:mid]
                )
                right_vecs, right_tok, right_calls = self._embed_query_batch_with_fallback(
                    batch_queries[mid:]
                )
                return left_vecs + right_vecs, left_tok + right_tok, left_calls + right_calls
            raise

    def embed_corpus(
        self,
        corpus: Corpus,
        token_counter: TokenCounter,
    ) -> tuple[list[list[float]], EmbeddingStats]:
        total_chunks = len(corpus.chunks)
        if total_chunks == 0:
            return [], EmbeddingStats()

        spec = self._embedder.model_spec
        groups = group_corpus_documents(corpus, spec, token_counter)
        cached_by_key, missing_keys = _partition_cached_doc_groups(self._cache, spec, groups)

        vectors_by_key = {key: entry.vectors for key, entry in cached_by_key.items()}
        cache_hits = len(cached_by_key)
        cached_tokens = sum(entry.tokens for entry in cached_by_key.values())

        external_calls = 0
        uncached_tokens = 0

        for batch_groups in _pack_document_batches(missing_keys, spec, token_counter):
            batch_tokens, calls = self._embed_and_cache_doc_batch(batch_groups, vectors_by_key)
            external_calls += calls
            uncached_tokens += batch_tokens

        final_vectors: list[list[float]] = [[] for _ in range(total_chunks)]
        for doc_group in groups:
            doc_vecs = vectors_by_key[doc_group.chunk_texts]
            for flat_idx, vec in zip(doc_group.corpus_indices, doc_vecs, strict=True):
                final_vectors[flat_idx] = vec

        stats = _build_embedding_stats(
            spec,
            cache_hits=cache_hits,
            cache_misses=len(missing_keys),
            external_calls=external_calls,
            cached_tokens=cached_tokens,
            uncached_tokens=uncached_tokens,
        )
        return final_vectors, stats

    def embed_queries(
        self,
        queries: Sequence[str],
        token_counter: TokenCounter | None = None,
    ) -> tuple[list[list[float]], EmbeddingStats]:
        if not queries:
            return [], EmbeddingStats()

        spec = self._embedder.model_spec
        cached_by_text, missing_texts = _partition_cached_embeddings(
            self._cache,
            spec,
            queries,
            "query",
        )
        vectors_by_text = {text: entry.vector for text, entry in cached_by_text.items()}
        cache_hits = len(cached_by_text)
        cached_tokens = sum(entry.tokens for entry in cached_by_text.values())

        external_calls = 0
        uncached_tokens = 0

        for batch_texts in _pack_query_batches(missing_texts, spec, token_counter):
            batch_vecs, batch_tokens, calls = self._embed_query_batch_with_fallback(batch_texts)
            external_calls += calls
            uncached_tokens += batch_tokens

            allocated = _apportion_tokens(batch_texts, batch_tokens)
            to_store: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for text, vec, tok in zip(batch_texts, batch_vecs, allocated, strict=True):
                entry = CachedDenseVector(vector=vec, tokens=tok)
                vectors_by_text[text] = entry.vector
                to_store.append(
                    (dense_embedding_cache_payload(spec, text, "query"), entry.model_dump())
                )

            self._cache.put_many(DENSE_EMBEDDINGS_NAMESPACE, to_store)

        final_vectors = [vectors_by_text[text] for text in queries]
        stats = _build_embedding_stats(
            spec,
            cache_hits=cache_hits,
            cache_misses=len(missing_texts),
            external_calls=external_calls,
            cached_tokens=cached_tokens,
            uncached_tokens=uncached_tokens,
        )
        return final_vectors, stats
