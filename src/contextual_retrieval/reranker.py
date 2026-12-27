from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, Field
from voyageai.client import Client as VoyageClient

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import TokenCounter
from contextual_retrieval.domain import Chunk, Query, RerankResponse, RerankStats, RetrievedChunk
from contextual_retrieval.embeddings import (
    call_with_voyage_retry,
    resolve_voyage_api_key,
    tokens_to_usd,
)
from contextual_retrieval.registry import RerankerSpec

RERANK_NAMESPACE = "rerank_scores"


class CachedRerankEntry(BaseModel):
    scores: list[float]
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class Reranker(Protocol):
    @property
    def model_spec(self) -> RerankerSpec: ...

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse: ...


def rerank_cache_payload(
    spec: RerankerSpec,
    query_text: str,
    candidate_texts: Sequence[str],
) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "truncation": spec.truncation,
        "query": query_text,
        "documents": list(candidate_texts),
    }


def capped_pair_tokens(q_tokens: int, doc_tokens: int, spec: RerankerSpec) -> int:
    if spec.truncation:
        q_tokens = min(q_tokens, spec.max_query_tokens)
        return min(q_tokens + doc_tokens, spec.max_tokens_per_pair)
    return q_tokens + doc_tokens


def estimate_rerank_tokens(
    query_text: str,
    candidate_texts: Sequence[str],
    spec: RerankerSpec,
    token_counter: TokenCounter,
) -> int:
    """Estimate Voyage reranker billed tokens: sum_i (query_tokens + doc_i_tokens)."""
    if not candidate_texts:
        return 0
    q_tokens = token_counter(query_text)
    return sum(capped_pair_tokens(q_tokens, token_counter(text), spec) for text in candidate_texts)


def _validate_top_k(top_k: int | None) -> None:
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")


def _deduplicate_candidates(candidates: Sequence[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    unique: list[Chunk] = []
    for chunk in candidates:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def _build_rerank_response(
    candidates: Sequence[Chunk],
    scores: Sequence[float],
    total_tokens: int,
    latency_ms: float,
    *,
    top_k: int | None = None,
) -> RerankResponse:
    _validate_top_k(top_k)
    if len(scores) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
        )
    # Break score ties deterministically by chunk_id so ordering never depends on backend jitter.
    ranked = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: (-item[1], item[0].chunk_id),
    )
    if top_k is not None:
        ranked = ranked[:top_k]
    hits = tuple(
        RetrievedChunk(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, score=float(score))
        for chunk, score in ranked
    )
    chunks = tuple(chunk for chunk, _ in ranked)
    return RerankResponse(
        hits=hits,
        chunks=chunks,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def inspect_rerank_cache(
    cache: ArtifactCache,
    spec: RerankerSpec,
    requests: Sequence[tuple[str, Sequence[str]]],
) -> list[CachedRerankEntry | None]:
    if not requests:
        return []
    payloads = [
        rerank_cache_payload(spec, query_text, doc_texts)
        for query_text, doc_texts in requests
    ]
    raw_entries = cache.get_many(RERANK_NAMESPACE, payloads)
    return [
        CachedRerankEntry.model_validate(entry) if entry is not None else None
        for entry in raw_entries
    ]


class VoyageReranker:
    def __init__(
        self,
        model_spec: RerankerSpec,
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
    def model_spec(self) -> RerankerSpec:
        return self._model_spec

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = VoyageClient(
                api_key=resolve_voyage_api_key(self._api_key),
                max_retries=1,
            )
        return self._client

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        _validate_top_k(top_k)
        unique = _deduplicate_candidates(candidates)
        if not unique:
            return RerankResponse(hits=(), chunks=(), total_tokens=0, latency_ms=0.0)
        if len(unique) > self._model_spec.max_documents:
            raise ValueError(
                f"Candidate Pool size ({len(unique)}) exceeds {self._model_spec.model_id} "
                f"max_documents ({self._model_spec.max_documents})"
            )

        doc_texts = [chunk.content for chunk in unique]
        client = self._get_client()

        # Time only the successful API round-trip so client init and retry backoff aren't cached.
        def _timed_call() -> tuple[Any, float]:
            t0 = time.perf_counter()
            resp = client.rerank(
                query=query.text,
                documents=doc_texts,
                model=self._model_spec.model_id,
                top_k=None,
                truncation=self._model_spec.truncation,
            )
            return resp, (time.perf_counter() - t0) * 1000.0

        response, latency_ms = call_with_voyage_retry(
            _timed_call,
            max_retries=self._model_spec.max_retries,
            sleep_fn=self._sleep_fn,
        )

        scores_by_idx: dict[int, float] = {}
        for item in response.results:
            idx = int(item.index)
            if idx < 0 or idx >= len(unique) or idx in scores_by_idx:
                raise RuntimeError(
                    f"Voyage rerank returned invalid or duplicate index {idx} "
                    f"for {len(unique)} candidates"
                )
            scores_by_idx[idx] = float(item.relevance_score)
        if len(scores_by_idx) != len(unique):
            raise RuntimeError(
                f"Voyage rerank returned {len(scores_by_idx)} scores for {len(unique)} candidates"
            )

        ordered_scores = [scores_by_idx[i] for i in range(len(unique))]
        return _build_rerank_response(
            unique,
            ordered_scores,
            int(response.total_tokens),
            latency_ms,
            top_k=top_k,
        )


def create_reranker(model_spec: RerankerSpec) -> Reranker:
    if model_spec.provider == "voyage":
        return VoyageReranker(model_spec)
    raise ValueError(f"Unsupported reranker provider '{model_spec.provider}'")


class CachedReranker:
    def __init__(self, reranker: Reranker, cache: ArtifactCache) -> None:
        self._reranker = reranker
        self._cache = cache

    @property
    def model_spec(self) -> RerankerSpec:
        return self._reranker.model_spec

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        response, _ = self.rerank_with_stats(query, candidates, top_k=top_k)
        return response

    def _compute_and_store(
        self,
        query: Query,
        unique: Sequence[Chunk],
        payload: dict[str, Any],
    ) -> CachedRerankEntry:
        # Score the entire Candidate Pool before caching so any top_k slice replays from cache.
        full_response = self._reranker.rerank(query, unique, top_k=None)
        score_by_chunk = {hit.chunk_id: hit.score for hit in full_response.hits}
        if len(score_by_chunk) != len(unique):
            raise RuntimeError(
                f"Reranker returned {len(score_by_chunk)} unique chunks for {len(unique)} inputs"
            )
        positional_scores = [score_by_chunk[chunk.chunk_id] for chunk in unique]
        entry = CachedRerankEntry(
            scores=positional_scores,
            total_tokens=full_response.total_tokens,
            latency_ms=full_response.latency_ms,
        )
        self._cache.put(RERANK_NAMESPACE, payload, entry.model_dump())
        return entry

    def _entry_to_response_and_stats(
        self,
        unique: Sequence[Chunk],
        entry: CachedRerankEntry,
        *,
        cache_hit: bool,
        top_k: int | None,
    ) -> tuple[RerankResponse, RerankStats]:
        spec = self._reranker.model_spec
        response = _build_rerank_response(
            unique,
            entry.scores,
            entry.total_tokens,
            entry.latency_ms,
            top_k=top_k,
        )
        cost = tokens_to_usd(entry.total_tokens, spec.cost_per_million_tokens_usd)
        stats = (
            RerankStats(
                model_id=spec.model_id,
                cache_hits=1,
                total_tokens=entry.total_tokens,
                estimated_cost_usd=cost,
            )
            if cache_hit
            else RerankStats(
                model_id=spec.model_id,
                cache_misses=1,
                external_calls=1,
                total_tokens=entry.total_tokens,
                uncached_tokens=entry.total_tokens,
                estimated_cost_usd=cost,
                actual_run_cost_usd=cost,
            )
        )
        return response, stats

    def rerank_with_stats(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> tuple[RerankResponse, RerankStats]:
        responses, stats = self.rerank_many_with_stats([(query, candidates)], top_k=top_k)
        return responses[0], stats

    def rerank_many_with_stats(
        self,
        requests: Sequence[tuple[Query, Sequence[Chunk]]],
        *,
        top_k: int | None = None,
    ) -> tuple[list[RerankResponse], RerankStats]:
        """Rerank a batch with one batched SQLite cache read and crash-safe per-miss writes."""
        _validate_top_k(top_k)
        spec = self._reranker.model_spec
        total_stats = RerankStats(model_id=spec.model_id)
        if not requests:
            return [], total_stats

        deduped: list[list[Chunk]] = [_deduplicate_candidates(cands) for _, cands in requests]
        non_empty_indices = [idx for idx, u in enumerate(deduped) if u]
        prefetched_raw = inspect_rerank_cache(
            self._cache,
            spec,
            [
                (requests[idx][0].text, [c.content for c in deduped[idx]])
                for idx in non_empty_indices
            ],
        )
        cached_by_key: dict[str, CachedRerankEntry] = {}
        payloads_by_idx: dict[int, tuple[str, dict[str, Any]]] = {}
        for idx, entry in zip(non_empty_indices, prefetched_raw, strict=True):
            payload = rerank_cache_payload(
                spec,
                requests[idx][0].text,
                [c.content for c in deduped[idx]],
            )
            key = self._cache.make_key(RERANK_NAMESPACE, payload)
            payloads_by_idx[idx] = (key, payload)
            if entry is not None:
                cached_by_key[key] = entry

        responses: list[RerankResponse] = []
        for idx, (query, _) in enumerate(requests):
            unique = deduped[idx]
            if not unique:
                responses.append(RerankResponse(hits=(), chunks=(), total_tokens=0, latency_ms=0.0))
                continue
            key, payload = payloads_by_idx[idx]
            entry = cached_by_key.get(key)
            if entry is not None:
                resp, call_stats = self._entry_to_response_and_stats(
                    unique, entry, cache_hit=True, top_k=top_k
                )
            else:
                entry = self._compute_and_store(query, unique, payload)
                cached_by_key[key] = entry
                resp, call_stats = self._entry_to_response_and_stats(
                    unique, entry, cache_hit=False, top_k=top_k
                )
            responses.append(resp)
            total_stats = total_stats.combine(call_stats)
        return responses, total_stats
