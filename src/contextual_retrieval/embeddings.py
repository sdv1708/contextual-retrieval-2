from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Protocol

from pydantic import BaseModel
from voyageai.client import Client as VoyageClient

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import EmbeddingBatch, EmbeddingStats, InputType
from contextual_retrieval.registry import ModelSpec

DENSE_EMBEDDINGS_NAMESPACE = "dense_embeddings"


class CachedDenseVector(BaseModel):
    vector: list[float]
    tokens: int


class DenseEmbedder(Protocol):
    @property
    def model_spec(self) -> ModelSpec: ...

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch: ...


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
            resolved_key = self._api_key or os.environ.get("VOYAGE_API_KEY")
            if not resolved_key:
                raise RuntimeError(
                    "VOYAGE_API_KEY is not set. Add it to your .env file or environment."
                )
            self._client = VoyageClient(
                api_key=resolved_key,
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

            if len(batch_result.vectors) != len(batch_texts):
                raise RuntimeError(
                    f"Embedder returned {len(batch_result.vectors)} vectors "
                    f"for {len(batch_texts)} texts"
                )

            allocated = _apportion_tokens(batch_texts, batch_result.total_tokens)
            uncached_tokens += batch_result.total_tokens

            to_store: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for text, vec, tok in zip(batch_texts, batch_result.vectors, allocated, strict=True):
                if len(vec) != spec.dimensions:
                    raise RuntimeError(
                        f"Expected vector dimension {spec.dimensions}, got {len(vec)}"
                    )
                entry = CachedDenseVector(vector=[float(v) for v in vec], tokens=tok)
                vectors_by_text[text] = entry.vector
                to_store.append((self._payload(text, input_type), entry.model_dump()))

            self._cache.put_many(DENSE_EMBEDDINGS_NAMESPACE, to_store)

        final_vectors = [vectors_by_text[text] for text in texts]
        total_tokens = cached_tokens + uncached_tokens
        stats = EmbeddingStats(
            cache_hits=cache_hits,
            cache_misses=len(missing_texts),
            external_calls=external_calls,
            total_tokens=total_tokens,
            uncached_tokens=uncached_tokens,
            estimated_cost_usd=tokens_to_usd(total_tokens, spec.cost_per_million_tokens_usd),
            actual_run_cost_usd=tokens_to_usd(uncached_tokens, spec.cost_per_million_tokens_usd),
        )
        return final_vectors, stats
