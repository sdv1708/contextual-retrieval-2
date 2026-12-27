from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import (
    CachedContextGenerator,
    ContextGenerator,
    TokenCounter,
    assemble_contextualized_chunk,
    create_context_generator,
    estimate_contextualization_cost,
    make_tiktoken_counter,
)
from contextual_retrieval.domain import (
    BenchmarkSlice,
    ContextStats,
    DenseStage,
    EmbeddingStats,
    FusionConfig,
    FusionStrategy,
    IngestionStats,
    LatencyMetrics,
    MetricLift,
    ModeEvaluation,
    QueryEvaluation,
    QueryRanking,
    RelevanceUnitType,
    RerankDepthCostEstimate,
    RerankStats,
    RetrievalMetrics,
    RetrievalMode,
    RetrievedChunk,
    RunResult,
    SparseEmbeddingStats,
    SparseVectorData,
    StageV1CostEstimate,
    StageV2CostEstimate,
    StageV4aCostEstimate,
)
from contextual_retrieval.embeddings import (
    CachedContextualizedEmbedder,
    CachedDenseEmbedder,
    ContextualizedDenseEmbedder,
    DenseEmbedder,
    create_contextualized_embedder,
    create_dense_embedder,
    group_corpus_documents,
    inspect_contextualized_doc_cache,
    inspect_embedding_cache,
    tokens_to_usd,
)
from contextual_retrieval.evaluation import (
    compute_latency_metrics,
    evaluate_rankings,
    project_to_relevance_units,
)
from contextual_retrieval.fusion import fuse_candidates
from contextual_retrieval.index import QdrantLocalIndex, measure_collection_memory_mb
from contextual_retrieval.registry import (
    LLMModelSpec,
    ModelSpec,
    RegistryConfig,
    RerankerSpec,
    SparseEncoderSpec,
)
from contextual_retrieval.reranker import (
    RERANK_NAMESPACE,
    CachedReranker,
    Reranker,
    capped_pair_tokens,
    create_reranker,
    estimate_rerank_tokens,
    inspect_rerank_cache,
    rerank_cache_payload,
)
from contextual_retrieval.slices import load_benchmark_slice
from contextual_retrieval.sparse import (
    BM25SSparseEncoder,
    CachedSparseEncoder,
    LearnedSparseEncoder,
    create_learned_sparse_encoder,
)


@dataclass(frozen=True)
class _DenseStageArtifacts:
    dense_stage: DenseStage
    embed_spec: ModelSpec
    chunk_vectors: list[list[float]]
    query_vectors: list[list[float]]
    embedding_stats: EmbeddingStats
    embedding_latency_s: float
    context_model: str | None = None
    context_stats: ContextStats | None = None
    context_latency_s: float = 0.0
    chunk_embed_estimated_cost_usd: float = 0.0
    chunk_embed_actual_cost_usd: float = 0.0


@dataclass(frozen=True)
class _DenseOverrides:
    model_name: str | None = None
    context_model_name: str | None = None
    embedder: DenseEmbedder | None = None
    contextualized_embedder: ContextualizedDenseEmbedder | None = None
    context_generator: ContextGenerator | None = None
    token_counter: TokenCounter | None = None


def _parse_dense_stage(raw: str) -> DenseStage:
    lowered = raw.lower()
    if lowered == "v0":
        return "v0"
    if lowered == "v1":
        return "v1"
    if lowered == "v2":
        return "v2"
    raise ValueError(f"Unsupported dense_stage '{raw}'. Available: v0, v1, v2")


class IngestionAbortedError(RuntimeError):
    """Raised when paid ingestion is cancelled by the dry-run confirmation guard."""


def _sanitize_identifier(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")


def _load_slice(
    registry: RegistryConfig,
    *,
    slice_id: str | None,
    benchmark_slice: BenchmarkSlice | None,
    auto_download: bool,
) -> BenchmarkSlice:
    if benchmark_slice is not None:
        return benchmark_slice
    resolved_slice_id = slice_id or registry.defaults.slice
    return load_benchmark_slice(registry, resolved_slice_id, auto_download=auto_download)


def _search_candidates_with_expansion(
    search_fn: Callable[[int], list[RetrievedChunk]],
    *,
    relevance_unit: RelevanceUnitType,
    top_k: int,
    initial_limit: int,
    total_chunks: int,
    indexed_documents: int,
) -> list[RetrievedChunk]:
    if total_chunks == 0:
        return []
    limit = min(initial_limit, total_chunks)
    if relevance_unit == "chunk":
        return search_fn(limit)

    # Expand pre-deduplication candidate fetch until at least top_k unique parent Documents appear.
    required_docs = min(top_k, indexed_documents)
    while True:
        hits = search_fn(limit)
        if (
            len({hit.doc_id for hit in hits}) >= required_docs
            or len(hits) < limit
            or limit >= total_chunks
        ):
            return hits
        limit = min(limit * 2, total_chunks)


def _project_hits_for_slice(
    hits: Sequence[RetrievedChunk],
    relevance_unit: RelevanceUnitType,
    top_k: int,
) -> tuple[str, ...]:
    if relevance_unit == "document":
        return project_to_relevance_units(hits, "document", top_k=top_k)
    return tuple(hit.chunk_id for hit in hits[:top_k])


def _evaluate_query_loop(
    loaded_slice: BenchmarkSlice,
    top_k: int,
    initial_limit: int,
    query_search_fn: Callable[[int, int], list[RetrievedChunk]],
) -> tuple[RetrievalMetrics, LatencyMetrics, list[QueryEvaluation]]:
    chunks = loaded_slice.corpus.chunks
    total_chunks = len(chunks)
    indexed_documents = len({chunk.doc_id for chunk in chunks})
    rankings: list[QueryRanking] = []

    for q_idx, query in enumerate(loaded_slice.queries):
        t0 = time.perf_counter()
        hits = _search_candidates_with_expansion(
            partial(query_search_fn, q_idx),
            relevance_unit=loaded_slice.relevance_unit,
            top_k=top_k,
            initial_limit=initial_limit,
            total_chunks=total_chunks,
            indexed_documents=indexed_documents,
        )
        retrieved_units = _project_hits_for_slice(hits, loaded_slice.relevance_unit, top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        rankings.append(
            QueryRanking(
                query_id=query.query_id,
                retrieved_relevance_units=retrieved_units,
                golden_relevance_units=query.golden_relevance_units,
                latency_ms=latency_ms,
            )
        )

    return evaluate_rankings(rankings, record_top_k=top_k)


def _metric_lift(
    baseline_stage: str,
    current: RetrievalMetrics,
    baseline: RetrievalMetrics,
) -> MetricLift:
    return MetricLift(
        baseline_stage=baseline_stage,
        ndcg_at_10_delta=current.ndcg_at_10 - baseline.ndcg_at_10,
        recall_at_5_delta=current.recall_at_5 - baseline.recall_at_5,
        recall_at_10_delta=current.recall_at_10 - baseline.recall_at_10,
        mrr_at_10_delta=current.mrr_at_10 - baseline.mrr_at_10,
    )


def _index_and_evaluate_dense(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    collection_name: str,
    dimensions: int,
    chunk_vectors: Sequence[Sequence[float]],
    query_vectors: Sequence[Sequence[float]],
) -> tuple[RetrievalMetrics, LatencyMetrics, list[QueryEvaluation], float, float]:
    top_k = registry.defaults.top_k
    initial_limit = registry.initial_candidate_limit(
        loaded_slice.slice_id,
        loaded_slice.relevance_unit,
    )
    chunks = loaded_slice.corpus.chunks
    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)

    with QdrantLocalIndex(qdrant_dir) as index:
        t_idx = time.perf_counter()
        index.recreate_collection(
            collection_name,
            dimensions,
            distance=registry.index.distance,
        )
        index.index_chunks(
            collection_name,
            chunks,
            chunk_vectors,
            batch_size=registry.index.upsert_batch_size,
        )
        indexing_latency_s = time.perf_counter() - t_idx

        metrics, latency, per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            initial_limit,
            lambda q_idx, limit: index.search_dense(
                collection_name,
                query_vectors[q_idx],
                limit=limit,
            ),
        )

    # Measure on-disk collection storage after closing local Qdrant so SQLite flushes cleanly.
    index_memory_mb = measure_collection_memory_mb(qdrant_dir, collection_name)
    return metrics, latency, per_query, index_memory_mb, indexing_latency_s


def _write_run_result(
    registry: RegistryConfig,
    result: RunResult,
    *,
    output_path: Path | None,
    suffix_parts: Sequence[str] = (),
) -> Path:
    results_dir = registry.resolve_path(registry.paths.results_dir)
    if output_path is not None:
        target_path = output_path
    else:
        stem = f"{result.stage}_{result.slice_id}"
        if suffix_parts:
            suffix = "_".join(_sanitize_identifier(part) for part in suffix_parts)
            stem = f"{stem}_{suffix}"
        target_path = results_dir / f"{stem}.json"

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return target_path


def _resolve_embed_spec(
    registry: RegistryConfig,
    stage_id: str,
    *,
    model_name: str | None,
    embedder: DenseEmbedder | ContextualizedDenseEmbedder | None,
) -> tuple[ModelSpec, list[str]]:
    stage_spec = registry.get_stage(stage_id)
    selected_key = model_name or stage_spec.embedding_model
    embed_spec = (
        embedder.model_spec if embedder is not None else registry.get_model(selected_key)
    )
    suffix_parts = [model_name] if model_name and model_name != stage_spec.embedding_model else []
    return embed_spec, suffix_parts


def _resolve_v1_specs(
    registry: RegistryConfig,
    *,
    model_name: str | None,
    context_model_name: str | None,
    embedder: DenseEmbedder | None,
    context_generator: ContextGenerator | None,
) -> tuple[ModelSpec, LLMModelSpec, list[str]]:
    stage_spec = registry.get_stage("v1")
    embed_spec, suffix_parts = _resolve_embed_spec(
        registry,
        "v1",
        model_name=model_name,
        embedder=embedder,
    )

    selected_ctx_key = context_model_name or stage_spec.context_model
    if context_generator is not None:
        llm_spec = context_generator.model_spec
    elif selected_ctx_key:
        llm_spec = registry.get_llm_model(selected_ctx_key)
    else:
        raise ValueError("Stage V1 requires a configured context_model in the registry")

    if context_model_name and context_model_name != stage_spec.context_model:
        suffix_parts.append(context_model_name)
    return embed_spec, llm_spec, suffix_parts


def _resolve_v2_spec(
    registry: RegistryConfig,
    *,
    model_name: str | None,
    embedder: ContextualizedDenseEmbedder | None,
) -> tuple[ModelSpec, list[str]]:
    embed_spec, suffix_parts = _resolve_embed_spec(
        registry,
        "v2",
        model_name=model_name,
        embedder=embedder,
    )
    if not embed_spec.contextualized:
        raise ValueError(
            f"Stage V2 requires a contextualized embedding model; "
            f"'{embed_spec.model_id}' is not configured with contextualized=true."
        )
    return embed_spec, suffix_parts


def _compute_baseline_lift(
    registry: RegistryConfig,
    slice_id: str,
    embed_spec: ModelSpec,
    current_metrics: RetrievalMetrics,
    *,
    model_name: str | None = None,
    require_same_embedding_model: bool = True,
) -> MetricLift | None:
    results_dir = registry.resolve_path(registry.paths.results_dir)
    v0_default_model = registry.stages["v0"].embedding_model if "v0" in registry.stages else None

    candidate_paths: list[Path] = []
    if require_same_embedding_model and model_name and model_name != v0_default_model:
        candidate_paths.append(
            results_dir / f"v0_{slice_id}_{_sanitize_identifier(model_name)}.json"
        )
    candidate_paths.append(results_dir / f"v0_{slice_id}.json")

    for path in candidate_paths:
        if not path.exists():
            continue
        baseline = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        if baseline.dimensions != embed_spec.dimensions:
            continue
        if require_same_embedding_model and baseline.embedding_model != embed_spec.model_id:
            continue
        return _metric_lift(baseline.stage, current_metrics, baseline.metrics)
    return None


def _estimate_resolved_v1_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    embed_spec: ModelSpec,
    llm_spec: LLMModelSpec,
    token_counter: TokenCounter | None = None,
) -> StageV1CostEstimate:
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    counter = token_counter or make_tiktoken_counter(
        llm_spec.tiktoken_encoding,
        cache_dir=cache_dir,
    )

    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        ctx_est = estimate_contextualization_cost(loaded_slice.corpus, llm_spec, cache, counter)

        known_ctx_texts: list[str] = []
        uncached_ctx_chunks: list[str] = []
        for pair in ctx_est.unique_pairs:
            cached_ctx = ctx_est.cached_contexts_by_pair.get(pair)
            if cached_ctx is not None:
                known_ctx_texts.append(
                    assemble_contextualized_chunk(cached_ctx, pair.chunk_content)
                )
            else:
                uncached_ctx_chunks.append(pair.chunk_content)

        known_embed_hits, known_embed_missing = inspect_embedding_cache(
            cache,
            embed_spec,
            known_ctx_texts,
            "document",
        )
        query_embed_hits, query_embed_missing = inspect_embedding_cache(
            cache,
            embed_spec,
            [query.text for query in loaded_slice.queries],
            "query",
        )

    embedding_cache_hits = known_embed_hits + query_embed_hits
    embedding_cache_misses = (
        len(known_embed_missing) + len(uncached_ctx_chunks) + len(query_embed_missing)
    )
    embedding_uncached_tokens = (
        sum(counter(text) for text in known_embed_missing)
        + sum(counter(chunk) + llm_spec.expected_output_tokens for chunk in uncached_ctx_chunks)
        + sum(counter(text) for text in query_embed_missing)
    )
    projected_embedding_cost_usd = tokens_to_usd(
        embedding_uncached_tokens,
        embed_spec.cost_per_million_tokens_usd,
    )

    return StageV1CostEstimate(
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        context_model=llm_spec.model_id,
        embedding_model=embed_spec.model_id,
        total_documents=len(loaded_slice.corpus.documents),
        total_chunks=len(loaded_slice.corpus.chunks),
        unique_context_pairs=len(ctx_est.unique_pairs),
        llm_cache_hits=ctx_est.cache_hits,
        llm_cache_misses=ctx_est.cache_misses,
        projected_prompt_cache_hits=ctx_est.projected_prompt_cache_hits,
        llm_uncached_input_tokens=ctx_est.uncached_input_tokens,
        llm_cached_input_tokens=ctx_est.cached_input_tokens,
        llm_projected_output_tokens=ctx_est.projected_output_tokens,
        embedding_cache_hits=embedding_cache_hits,
        embedding_cache_misses=embedding_cache_misses,
        embedding_uncached_tokens=embedding_uncached_tokens,
        projected_llm_cost_usd=ctx_est.projected_cost_usd,
        projected_embedding_cost_usd=projected_embedding_cost_usd,
        projected_total_cost_usd=ctx_est.projected_cost_usd + projected_embedding_cost_usd,
    )


def run_stage_v0(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    auto_download: bool = False,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    # Validate configured embedding model before loading or downloading slice files.
    _resolve_embed_spec(registry, "v0", model_name=model_name, embedder=embedder)
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    artifacts, suffix_parts = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        "v0",
        _DenseOverrides(model_name=model_name, embedder=embedder),
    )
    model_spec = artifacts.embed_spec
    collection_name = _sanitize_identifier(
        f"v0_{loaded_slice.slice_id}_{model_spec.model_id}_{model_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, _ = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        model_spec.dimensions,
        artifacts.chunk_vectors,
        artifacts.query_vectors,
    )

    result = RunResult(
        stage="v0",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=model_spec.model_id,
        dimensions=model_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=len(loaded_slice.queries),
        top_k=registry.defaults.top_k,
        metrics=metrics,
        latency=latency,
        index_memory_mb=index_memory_mb,
        embedding_stats=artifacts.embedding_stats,
        estimated_api_cost_usd=artifacts.embedding_stats.estimated_cost_usd,
        actual_run_cost_usd=artifacts.embedding_stats.actual_run_cost_usd,
        timestamp_utc=datetime.now(UTC).isoformat(),
        per_query=per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path



def estimate_stage_v1_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV1CostEstimate:
    embed_spec, llm_spec, _ = _resolve_v1_specs(
        registry,
        model_name=model_name,
        context_model_name=context_model_name,
        embedder=embedder,
        context_generator=context_generator,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    return _estimate_resolved_v1_cost(registry, loaded_slice, embed_spec, llm_spec, token_counter)


def run_stage_v1(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV1CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    embed_spec, llm_spec, suffix_parts = _resolve_v1_specs(
        registry,
        model_name=model_name,
        context_model_name=context_model_name,
        embedder=embedder,
        context_generator=context_generator,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )

    if not auto_approve:
        estimate = _estimate_resolved_v1_cost(
            registry,
            loaded_slice,
            embed_spec,
            llm_spec,
            token_counter,
        )
        if estimate.has_paid_work and (confirm_fn is None or not confirm_fn(estimate)):
            raise IngestionAbortedError(
                f"Stage V1 paid ingestion aborted for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )

    artifacts, _ = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        "v1",
        _DenseOverrides(
            model_name=model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            context_generator=context_generator,
        ),
    )
    assert artifacts.context_stats is not None
    context_stats = artifacts.context_stats
    embedding_stats = artifacts.embedding_stats
    collection_name = _sanitize_identifier(
        f"v1_{loaded_slice.slice_id}_{llm_spec.model_id}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, indexing_latency_s = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        embed_spec.dimensions,
        artifacts.chunk_vectors,
        artifacts.query_vectors,
    )

    ingestion = IngestionStats(
        context_latency_s=artifacts.context_latency_s,
        embedding_latency_s=artifacts.embedding_latency_s,
        indexing_latency_s=indexing_latency_s,
        total_latency_s=(
            artifacts.context_latency_s + artifacts.embedding_latency_s + indexing_latency_s
        ),
        estimated_cost_usd=(
            context_stats.estimated_cost_usd + artifacts.chunk_embed_estimated_cost_usd
        ),
        actual_run_cost_usd=(
            context_stats.actual_run_cost_usd + artifacts.chunk_embed_actual_cost_usd
        ),
    )
    lift_vs_baseline = _compute_baseline_lift(
        registry,
        loaded_slice.slice_id,
        embed_spec,
        metrics,
        model_name=model_name,
    )

    result = RunResult(
        stage="v1",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=embed_spec.model_id,
        dimensions=embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=len(loaded_slice.queries),
        top_k=registry.defaults.top_k,
        metrics=metrics,
        latency=latency,
        index_memory_mb=index_memory_mb,
        embedding_stats=embedding_stats,
        estimated_api_cost_usd=embedding_stats.estimated_cost_usd
        + context_stats.estimated_cost_usd,
        actual_run_cost_usd=embedding_stats.actual_run_cost_usd
        + context_stats.actual_run_cost_usd,
        timestamp_utc=datetime.now(UTC).isoformat(),
        context_model=llm_spec.model_id,
        context_stats=context_stats,
        ingestion=ingestion,
        lift_vs_baseline=lift_vs_baseline,
        per_query=per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path



def _estimate_resolved_v2_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    embed_spec: ModelSpec,
    token_counter: TokenCounter | None = None,
) -> StageV2CostEstimate:
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    counter = token_counter or make_tiktoken_counter(
        embed_spec.tiktoken_encoding,
        cache_dir=cache_dir,
    )
    groups = group_corpus_documents(loaded_slice.corpus, embed_spec, counter)

    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_groups, missing_groups = inspect_contextualized_doc_cache(cache, embed_spec, groups)
        query_hits, query_missing = inspect_embedding_cache(
            cache,
            embed_spec,
            [query.text for query in loaded_slice.queries],
            "query",
        )

    doc_uncached_tokens = sum(counter(text) for group in missing_groups for text in group)
    query_uncached_tokens = sum(counter(text) for text in query_missing)
    total_uncached_tokens = doc_uncached_tokens + query_uncached_tokens
    doc_cost = tokens_to_usd(doc_uncached_tokens, embed_spec.cost_per_million_tokens_usd)
    query_cost = tokens_to_usd(query_uncached_tokens, embed_spec.cost_per_million_tokens_usd)

    return StageV2CostEstimate(
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        embedding_model=embed_spec.model_id,
        total_documents=len(loaded_slice.corpus.documents),
        total_chunks=len(loaded_slice.corpus.chunks),
        unique_document_groups=len(cached_groups) + len(missing_groups),
        document_cache_hits=len(cached_groups),
        document_cache_misses=len(missing_groups),
        chunk_cache_hits=sum(len(group) for group in cached_groups),
        chunk_cache_misses=sum(len(group) for group in missing_groups),
        query_cache_hits=query_hits,
        query_cache_misses=len(query_missing),
        document_uncached_tokens=doc_uncached_tokens,
        query_uncached_tokens=query_uncached_tokens,
        total_uncached_tokens=total_uncached_tokens,
        projected_document_cost_usd=doc_cost,
        projected_query_cost_usd=query_cost,
        projected_total_cost_usd=doc_cost + query_cost,
    )


def estimate_stage_v2_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: ContextualizedDenseEmbedder | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV2CostEstimate:
    embed_spec, _ = _resolve_v2_spec(
        registry,
        model_name=model_name,
        embedder=embedder,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    return _estimate_resolved_v2_cost(registry, loaded_slice, embed_spec, token_counter)


def run_stage_v2(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: ContextualizedDenseEmbedder | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV2CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    embed_spec, suffix_parts = _resolve_v2_spec(
        registry,
        model_name=model_name,
        embedder=embedder,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    counter = token_counter or make_tiktoken_counter(
        embed_spec.tiktoken_encoding,
        cache_dir=cache_dir,
    )

    if not auto_approve:
        estimate = _estimate_resolved_v2_cost(registry, loaded_slice, embed_spec, counter)
        if estimate.has_paid_work and (confirm_fn is None or not confirm_fn(estimate)):
            raise IngestionAbortedError(
                f"Stage V2 paid ingestion aborted for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )

    artifacts, _ = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        "v2",
        _DenseOverrides(
            model_name=model_name,
            contextualized_embedder=embedder,
            token_counter=counter,
        ),
    )
    embedding_stats = artifacts.embedding_stats
    collection_name = _sanitize_identifier(
        f"v2_{loaded_slice.slice_id}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, indexing_latency_s = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        embed_spec.dimensions,
        artifacts.chunk_vectors,
        artifacts.query_vectors,
    )

    ingestion = IngestionStats(
        context_latency_s=0.0,
        embedding_latency_s=artifacts.embedding_latency_s,
        indexing_latency_s=indexing_latency_s,
        total_latency_s=artifacts.embedding_latency_s + indexing_latency_s,
        estimated_cost_usd=artifacts.chunk_embed_estimated_cost_usd,
        actual_run_cost_usd=artifacts.chunk_embed_actual_cost_usd,
    )
    lift_vs_baseline = _compute_baseline_lift(
        registry,
        loaded_slice.slice_id,
        embed_spec,
        metrics,
        require_same_embedding_model=False,
    )

    result = RunResult(
        stage="v2",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=embed_spec.model_id,
        dimensions=embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=len(loaded_slice.queries),
        top_k=registry.defaults.top_k,
        metrics=metrics,
        latency=latency,
        index_memory_mb=index_memory_mb,
        embedding_stats=embedding_stats,
        estimated_api_cost_usd=embedding_stats.estimated_cost_usd,
        actual_run_cost_usd=embedding_stats.actual_run_cost_usd,
        timestamp_utc=datetime.now(UTC).isoformat(),
        ingestion=ingestion,
        lift_vs_baseline=lift_vs_baseline,
        per_query=per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path


HybridStageId = Literal["v3a", "v3b"]


@dataclass(frozen=True)
class _HybridStageRule:
    default_sparse: str
    expected_provider: Literal["bm25s", "fastembed"]
    requires_bm25s_baseline: bool = False


_HYBRID_STAGE_RULES: dict[HybridStageId, _HybridStageRule] = {
    "v3a": _HybridStageRule(default_sparse="bm25s", expected_provider="bm25s"),
    "v3b": _HybridStageRule(
        default_sparse="splade-pp",
        expected_provider="fastembed",
        requires_bm25s_baseline=True,
    ),
}


@dataclass(frozen=True)
class _ResolvedHybridConfig:
    stage_id: HybridStageId
    dense_stage: DenseStage
    sparse_encoder_name: str
    sparse_spec: SparseEncoderSpec
    rrf_config: FusionConfig
    linear_config: FusionConfig
    primary_fusion: FusionConfig
    suffix_parts: list[str]
    bm25s_spec: SparseEncoderSpec | None = None


@dataclass(frozen=True)
class _CommonHybridFields:
    dense_stage: DenseStage
    sparse_encoder_name: str
    sparse_spec: SparseEncoderSpec
    rrf_config: FusionConfig
    linear_config: FusionConfig
    primary_fusion: FusionConfig
    suffix_parts: list[str]


def _resolve_common_hybrid_fields(
    registry: RegistryConfig,
    stage_id: str,
    *,
    default_sparse_fallback: str,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    context_model_name: str | None = None,
) -> _CommonHybridFields:
    stage_spec = registry.get_stage(stage_id)
    resolved_dense = _parse_dense_stage(dense_stage or stage_spec.dense_stage or "v2")
    if context_model_name is not None and resolved_dense != "v1":
        raise ValueError("--context-model is only supported when dense_stage is 'v1'.")

    default_sparse = stage_spec.sparse_encoder or default_sparse_fallback
    sparse_name = sparse_encoder_name or default_sparse
    sparse_spec = registry.get_sparse_encoder(sparse_name)

    resolved_fusion = fusion_strategy or stage_spec.fusion_strategy or "rrf"
    resolved_rrf_k = rrf_k if rrf_k is not None else stage_spec.rrf_k
    resolved_dense_w = dense_weight if dense_weight is not None else stage_spec.dense_weight
    resolved_sparse_w = sparse_weight if sparse_weight is not None else stage_spec.sparse_weight

    rrf_config = FusionConfig(strategy="rrf", rrf_k=resolved_rrf_k)
    linear_config = FusionConfig(
        strategy="linear",
        dense_weight=resolved_dense_w,
        sparse_weight=resolved_sparse_w,
    )
    primary_fusion = rrf_config if resolved_fusion == "rrf" else linear_config

    top_k = registry.defaults.top_k
    if candidate_pool_size is not None and candidate_pool_size < top_k:
        raise ValueError(
            f"candidate_pool_size ({candidate_pool_size}) must be at least top_k ({top_k})"
        )

    suffix_parts: list[str] = []
    if sparse_name != default_sparse:
        suffix_parts.append(sparse_name)
    default_dense = stage_spec.dense_stage or "v2"
    if resolved_dense != default_dense:
        suffix_parts.append(resolved_dense)
    default_fusion = stage_spec.fusion_strategy or "rrf"
    if resolved_fusion != default_fusion:
        suffix_parts.append(resolved_fusion)
    if rrf_k is not None and rrf_k != stage_spec.rrf_k:
        suffix_parts.append(f"k{rrf_k}")
    if (
        (dense_weight is not None and dense_weight != stage_spec.dense_weight)
        or (sparse_weight is not None and sparse_weight != stage_spec.sparse_weight)
    ):
        suffix_parts.append(f"w{resolved_dense_w:g}_{resolved_sparse_w:g}")

    return _CommonHybridFields(
        dense_stage=resolved_dense,
        sparse_encoder_name=sparse_name,
        sparse_spec=sparse_spec,
        rrf_config=rrf_config,
        linear_config=linear_config,
        primary_fusion=primary_fusion,
        suffix_parts=suffix_parts,
    )


def validate_hybrid_stage_options(
    registry: RegistryConfig,
    stage_id: HybridStageId,
    *,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    context_model_name: str | None = None,
) -> _ResolvedHybridConfig:
    rule = _HYBRID_STAGE_RULES[stage_id]
    common = _resolve_common_hybrid_fields(
        registry,
        stage_id,
        default_sparse_fallback=rule.default_sparse,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        context_model_name=context_model_name,
    )
    if common.sparse_spec.provider != rule.expected_provider:
        raise ValueError(
            f"Stage {stage_id.upper()} requires a '{rule.expected_provider}' sparse encoder, "
            f"got '{common.sparse_encoder_name}' (provider='{common.sparse_spec.provider}')."
        )

    bm25s_spec: SparseEncoderSpec | None = None
    if rule.requires_bm25s_baseline:
        bm25s_spec = registry.get_sparse_encoder("bm25s")
        if bm25s_spec.provider != "bm25s":
            raise ValueError("Baseline sparse encoder 'bm25s' must have provider='bm25s'.")

    return _ResolvedHybridConfig(
        stage_id=stage_id,
        dense_stage=common.dense_stage,
        sparse_encoder_name=common.sparse_encoder_name,
        sparse_spec=common.sparse_spec,
        rrf_config=common.rrf_config,
        linear_config=common.linear_config,
        primary_fusion=common.primary_fusion,
        suffix_parts=common.suffix_parts,
        bm25s_spec=bm25s_spec,
    )


def _estimate_dense_stage_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_stage: DenseStage,
    overrides: _DenseOverrides,
) -> StageV1CostEstimate | StageV2CostEstimate | None:
    if dense_stage == "v0":
        return None
    if dense_stage == "v1":
        embed_spec, llm_spec, _ = _resolve_v1_specs(
            registry,
            model_name=overrides.model_name,
            context_model_name=overrides.context_model_name,
            embedder=overrides.embedder,
            context_generator=overrides.context_generator,
        )
        return _estimate_resolved_v1_cost(
            registry,
            loaded_slice,
            embed_spec,
            llm_spec,
            overrides.token_counter,
        )
    embed_spec, _ = _resolve_v2_spec(
        registry,
        model_name=overrides.model_name,
        embedder=overrides.contextualized_embedder,
    )
    return _estimate_resolved_v2_cost(registry, loaded_slice, embed_spec, overrides.token_counter)


def estimate_hybrid_stage_cost(
    registry: RegistryConfig,
    stage_id: HybridStageId,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV1CostEstimate | StageV2CostEstimate | None:
    cfg = validate_hybrid_stage_options(
        registry,
        stage_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        context_model_name=context_model_name,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    return _estimate_dense_stage_cost(
        registry,
        loaded_slice,
        cfg.dense_stage,
        _DenseOverrides(
            model_name=model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            contextualized_embedder=contextualized_embedder,
            context_generator=context_generator,
            token_counter=token_counter,
        ),
    )


def estimate_stage_v3a_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV1CostEstimate | StageV2CostEstimate | None:
    return estimate_hybrid_stage_cost(
        registry,
        "v3a",
        slice_id=slice_id,
        dense_stage=dense_stage,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        token_counter=token_counter,
        auto_download=auto_download,
    )


def estimate_stage_v3b_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV1CostEstimate | StageV2CostEstimate | None:
    return estimate_hybrid_stage_cost(
        registry,
        "v3b",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        token_counter=token_counter,
        auto_download=auto_download,
    )


def _embed_flat_dense(
    cache: ArtifactCache,
    embed_spec: ModelSpec,
    embedder: DenseEmbedder | None,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
) -> tuple[list[list[float]], list[list[float]], EmbeddingStats, EmbeddingStats, float]:
    cached = CachedDenseEmbedder(embedder or create_dense_embedder(embed_spec), cache)
    t_emb = time.perf_counter()
    chunk_vectors, chunk_stats = cached.embed_texts(doc_texts, input_type="document")
    embedding_latency_s = time.perf_counter() - t_emb
    query_vectors, query_stats = cached.embed_texts(query_texts, input_type="query")
    return chunk_vectors, query_vectors, chunk_stats, query_stats, embedding_latency_s


def _load_dense_stage_artifacts(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_stage: DenseStage,
    overrides: _DenseOverrides,
) -> tuple[_DenseStageArtifacts, list[str]]:
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    cache_path = cache_dir / "artifact_cache.sqlite3"
    query_texts = [query.text for query in loaded_slice.queries]

    if dense_stage == "v0":
        embed_spec, model_suffix = _resolve_embed_spec(
            registry,
            "v0",
            model_name=overrides.model_name,
            embedder=overrides.embedder,
        )
        doc_texts = [chunk.content for chunk in loaded_slice.corpus.chunks]
        with ArtifactCache(cache_path) as cache:
            chunk_vectors, query_vectors, chunk_stats, query_stats, emb_s = _embed_flat_dense(
                cache, embed_spec, overrides.embedder, doc_texts, query_texts
            )
        return (
            _DenseStageArtifacts(
                dense_stage="v0",
                embed_spec=embed_spec,
                chunk_vectors=chunk_vectors,
                query_vectors=query_vectors,
                embedding_stats=chunk_stats.combine(query_stats),
                embedding_latency_s=emb_s,
                chunk_embed_estimated_cost_usd=chunk_stats.estimated_cost_usd,
                chunk_embed_actual_cost_usd=chunk_stats.actual_run_cost_usd,
            ),
            model_suffix,
        )

    if dense_stage == "v1":
        embed_spec, llm_spec, model_suffix = _resolve_v1_specs(
            registry,
            model_name=overrides.model_name,
            context_model_name=overrides.context_model_name,
            embedder=overrides.embedder,
            context_generator=overrides.context_generator,
        )
        active_ctx_gen = overrides.context_generator or create_context_generator(llm_spec)
        with ArtifactCache(cache_path) as cache:
            t_ctx = time.perf_counter()
            contextualized_texts, context_stats = CachedContextGenerator(
                active_ctx_gen,
                cache,
            ).contextualize_corpus(loaded_slice.corpus)
            context_latency_s = time.perf_counter() - t_ctx

            chunk_vectors, query_vectors, chunk_stats, query_stats, emb_s = _embed_flat_dense(
                cache, embed_spec, overrides.embedder, contextualized_texts, query_texts
            )
        return (
            _DenseStageArtifacts(
                dense_stage="v1",
                embed_spec=embed_spec,
                chunk_vectors=chunk_vectors,
                query_vectors=query_vectors,
                embedding_stats=chunk_stats.combine(query_stats),
                embedding_latency_s=emb_s,
                context_model=llm_spec.model_id,
                context_stats=context_stats,
                context_latency_s=context_latency_s,
                chunk_embed_estimated_cost_usd=chunk_stats.estimated_cost_usd,
                chunk_embed_actual_cost_usd=chunk_stats.actual_run_cost_usd,
            ),
            model_suffix,
        )

    embed_spec, model_suffix = _resolve_v2_spec(
        registry,
        model_name=overrides.model_name,
        embedder=overrides.contextualized_embedder,
    )
    counter = overrides.token_counter or make_tiktoken_counter(
        embed_spec.tiktoken_encoding,
        cache_dir=cache_dir,
    )
    active_ctx_embedder = (
        overrides.contextualized_embedder or create_contextualized_embedder(embed_spec)
    )
    with ArtifactCache(cache_path) as cache:
        cached_ctx = CachedContextualizedEmbedder(active_ctx_embedder, cache)
        t_emb = time.perf_counter()
        chunk_vectors, chunk_stats = cached_ctx.embed_corpus(loaded_slice.corpus, counter)
        emb_s = time.perf_counter() - t_emb
        query_vectors, query_stats = cached_ctx.embed_queries(query_texts, token_counter=counter)
    return (
        _DenseStageArtifacts(
            dense_stage="v2",
            embed_spec=embed_spec,
            chunk_vectors=chunk_vectors,
            query_vectors=query_vectors,
            embedding_stats=chunk_stats.combine(query_stats),
            embedding_latency_s=emb_s,
            chunk_embed_estimated_cost_usd=chunk_stats.estimated_cost_usd,
            chunk_embed_actual_cost_usd=chunk_stats.actual_run_cost_usd,
        ),
        model_suffix,
    )


def _measure_ephemeral_collection_mb(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    *,
    collection_name: str,
    dimensions: int | None = None,
    dense_vectors: Sequence[Sequence[float]] | None = None,
    sparse_vectors: Sequence[SparseVectorData] | None = None,
    sparse_idf: bool = False,
) -> tuple[float, float]:
    """Measure standalone dense or sparse Qdrant collection storage without bloating qdrant_dir."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with QdrantLocalIndex(tmp_dir) as index:
            t0 = time.perf_counter()
            index.recreate_collection(
                collection_name,
                dimensions,
                distance=registry.index.distance,
                enable_sparse=sparse_vectors is not None,
                sparse_idf=sparse_idf,
            )
            index.index_chunks(
                collection_name,
                loaded_slice.corpus.chunks,
                dense_vectors,
                sparse_vectors=sparse_vectors,
                batch_size=registry.index.upsert_batch_size,
            )
            idx_s = time.perf_counter() - t0
        return measure_collection_memory_mb(tmp_dir, collection_name), idx_s


def _prior_dense_collection_name(
    slice_id: str,
    dense_artifacts: _DenseStageArtifacts,
) -> str:
    embed_spec = dense_artifacts.embed_spec
    if dense_artifacts.dense_stage == "v1" and dense_artifacts.context_model:
        return _sanitize_identifier(
            f"v1_{slice_id}_{dense_artifacts.context_model}_"
            f"{embed_spec.model_id}_{embed_spec.dimensions}"
        )
    return _sanitize_identifier(
        f"{dense_artifacts.dense_stage}_{slice_id}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )


def _measure_dense_baseline_storage(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
) -> tuple[float, float]:
    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    prior_dense_col = _prior_dense_collection_name(loaded_slice.slice_id, dense_artifacts)
    if (qdrant_dir / "collection" / prior_dense_col).exists():
        return measure_collection_memory_mb(qdrant_dir, prior_dense_col), 0.0
    return _measure_ephemeral_collection_mb(
        registry,
        loaded_slice,
        collection_name="standalone_dense",
        dimensions=dense_artifacts.embed_spec.dimensions,
        dense_vectors=dense_artifacts.chunk_vectors,
    )


@dataclass(frozen=True)
class _SparseSuiteLabels:
    sparse_encoder_name: str
    sparse_mode: RetrievalMode
    sparse_label: str
    rrf_mode: RetrievalMode
    rrf_label: str
    linear_mode: RetrievalMode
    linear_label: str


@dataclass(frozen=True)
class _SparseSuiteResult:
    dense_eval: ModeEvaluation | None
    sparse_eval: ModeEvaluation
    rrf_eval: ModeEvaluation
    linear_eval: ModeEvaluation


def _evaluate_sparse_suite(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
    chunk_sparse: Sequence[SparseVectorData],
    query_sparse: Sequence[SparseVectorData],
    *,
    storage_dir: Path,
    collection_name: str,
    sparse_idf: bool,
    rrf_config: FusionConfig,
    linear_config: FusionConfig,
    pool_size: int,
    labels: _SparseSuiteLabels,
    evaluate_dense: bool,
    dense_baseline_metrics: RetrievalMetrics | None = None,
) -> _SparseSuiteResult:
    """Index a hybrid collection and evaluate sparse + fused modes via shared Qdrant search."""
    top_k = registry.defaults.top_k
    chunks = loaded_slice.corpus.chunks
    embed_spec = dense_artifacts.embed_spec

    with QdrantLocalIndex(storage_dir) as index:
        t_hybrid_idx = time.perf_counter()
        index.recreate_collection(
            collection_name,
            embed_spec.dimensions,
            distance=registry.index.distance,
            enable_sparse=True,
            sparse_idf=sparse_idf,
        )
        index.index_chunks(
            collection_name,
            chunks,
            dense_artifacts.chunk_vectors,
            sparse_vectors=chunk_sparse,
            batch_size=registry.index.upsert_batch_size,
        )
        hybrid_idx_s = time.perf_counter() - t_hybrid_idx

        dense_eval: ModeEvaluation | None = None
        if evaluate_dense:
            dense_metrics, dense_latency, dense_per_query = _evaluate_query_loop(
                loaded_slice,
                top_k,
                pool_size,
                lambda q_idx, limit: index.search_dense(
                    collection_name,
                    dense_artifacts.query_vectors[q_idx],
                    limit=limit,
                ),
            )
            dense_baseline_metrics = dense_metrics
            dense_mem_mb, dense_idx_s = _measure_dense_baseline_storage(
                registry,
                loaded_slice,
                dense_artifacts,
            )
            dense_eval = ModeEvaluation(
                mode="dense",
                label=f"Pure Dense ({dense_artifacts.dense_stage})",
                candidate_pool_size=pool_size,
                metrics=dense_metrics,
                latency=dense_latency,
                index_memory_mb=dense_mem_mb,
                indexing_latency_s=dense_idx_s,
                per_query=dense_per_query,
            )

        sparse_metrics, sparse_latency, sparse_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: index.search_sparse(
                collection_name,
                query_sparse[q_idx],
                limit=limit,
            ),
        )

        def _hybrid_search(q_idx: int, limit: int, fusion: FusionConfig) -> list[RetrievedChunk]:
            dense_hits = index.search_dense(
                collection_name,
                dense_artifacts.query_vectors[q_idx],
                limit=limit,
            )
            sparse_hits = index.search_sparse(
                collection_name,
                query_sparse[q_idx],
                limit=limit,
            )
            # Keep the full fused union so document-level MaxP dedup doesn't lose tail docs.
            return fuse_candidates(dense_hits, sparse_hits, fusion)

        rrf_metrics, rrf_latency, rrf_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: _hybrid_search(q_idx, limit, rrf_config),
        )
        linear_metrics, linear_latency, linear_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: _hybrid_search(q_idx, limit, linear_config),
        )

    hybrid_mem_mb = measure_collection_memory_mb(storage_dir, collection_name)
    sparse_mem_mb, sparse_idx_s = _measure_ephemeral_collection_mb(
        registry,
        loaded_slice,
        collection_name="standalone_sparse",
        sparse_vectors=chunk_sparse,
        sparse_idf=sparse_idf,
    )

    def _dense_lift(metrics: RetrievalMetrics) -> MetricLift | None:
        if dense_baseline_metrics is None:
            return None
        return _metric_lift("dense", metrics, dense_baseline_metrics)

    return _SparseSuiteResult(
        dense_eval=dense_eval,
        sparse_eval=ModeEvaluation(
            mode=labels.sparse_mode,
            label=labels.sparse_label,
            candidate_pool_size=pool_size,
            metrics=sparse_metrics,
            latency=sparse_latency,
            index_memory_mb=sparse_mem_mb,
            indexing_latency_s=sparse_idx_s,
            sparse_encoder=labels.sparse_encoder_name,
            lift_vs_dense=_dense_lift(sparse_metrics),
            per_query=sparse_per_query,
        ),
        rrf_eval=ModeEvaluation(
            mode=labels.rrf_mode,
            label=labels.rrf_label,
            candidate_pool_size=pool_size,
            metrics=rrf_metrics,
            latency=rrf_latency,
            index_memory_mb=hybrid_mem_mb,
            indexing_latency_s=hybrid_idx_s,
            sparse_encoder=labels.sparse_encoder_name,
            fusion_config=rrf_config,
            lift_vs_dense=_dense_lift(rrf_metrics),
            per_query=rrf_per_query,
        ),
        linear_eval=ModeEvaluation(
            mode=labels.linear_mode,
            label=labels.linear_label,
            candidate_pool_size=pool_size,
            metrics=linear_metrics,
            latency=linear_latency,
            index_memory_mb=hybrid_mem_mb,
            indexing_latency_s=hybrid_idx_s,
            sparse_encoder=labels.sparse_encoder_name,
            fusion_config=linear_config,
            lift_vs_dense=_dense_lift(linear_metrics),
            per_query=linear_per_query,
        ),
    )


def _hybrid_collection_name(
    stage_id: str,
    slice_id: str,
    dense_artifacts: _DenseStageArtifacts,
    sparse_encoder_name: str,
) -> str:
    embed_spec = dense_artifacts.embed_spec
    dense_tag = _sanitize_identifier(
        f"{dense_artifacts.dense_stage}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    if dense_artifacts.context_model:
        dense_tag = _sanitize_identifier(f"{dense_tag}_{dense_artifacts.context_model}")
    slice_tag = _sanitize_identifier(slice_id)
    sparse_tag = _sanitize_identifier(sparse_encoder_name)
    return f"{stage_id}_{slice_tag}_{dense_tag}_{sparse_tag}_hybrid"


def _build_stage_ingestion_stats(
    dense_artifacts: _DenseStageArtifacts,
    *,
    sparse_encode_s: float,
    indexing_latency_s: float,
) -> tuple[IngestionStats, float, float]:
    ctx_est_cost = (
        dense_artifacts.context_stats.estimated_cost_usd
        if dense_artifacts.context_stats is not None
        else 0.0
    )
    ctx_act_cost = (
        dense_artifacts.context_stats.actual_run_cost_usd
        if dense_artifacts.context_stats is not None
        else 0.0
    )
    ingestion = IngestionStats(
        context_latency_s=dense_artifacts.context_latency_s,
        embedding_latency_s=dense_artifacts.embedding_latency_s + sparse_encode_s,
        indexing_latency_s=indexing_latency_s,
        total_latency_s=(
            dense_artifacts.context_latency_s
            + dense_artifacts.embedding_latency_s
            + sparse_encode_s
            + indexing_latency_s
        ),
        estimated_cost_usd=ctx_est_cost + dense_artifacts.chunk_embed_estimated_cost_usd,
        actual_run_cost_usd=ctx_act_cost + dense_artifacts.chunk_embed_actual_cost_usd,
    )
    return ingestion, ctx_est_cost, ctx_act_cost


def _build_hybrid_run_result(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
    cfg: _ResolvedHybridConfig,
    mode_evaluations: list[ModeEvaluation],
    *,
    pool_size: int,
    sparse_encode_s: float,
    sparse_stats: SparseEmbeddingStats | None,
    suffix_parts: Sequence[str],
    output_path: Path | None,
) -> tuple[RunResult, Path]:
    primary_mode = next(
        entry for entry in mode_evaluations if entry.mode == cfg.primary_fusion.strategy
    )
    ingestion, ctx_est_cost, ctx_act_cost = _build_stage_ingestion_stats(
        dense_artifacts,
        sparse_encode_s=sparse_encode_s,
        indexing_latency_s=primary_mode.indexing_latency_s,
    )
    lift_vs_baseline = _compute_baseline_lift(
        registry,
        loaded_slice.slice_id,
        dense_artifacts.embed_spec,
        primary_mode.metrics,
        require_same_embedding_model=False,
    )

    result = RunResult(
        stage=cfg.stage_id,
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense_artifacts.embed_spec.model_id,
        dimensions=dense_artifacts.embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=len(loaded_slice.queries),
        top_k=registry.defaults.top_k,
        metrics=primary_mode.metrics,
        latency=primary_mode.latency,
        index_memory_mb=primary_mode.index_memory_mb,
        embedding_stats=dense_artifacts.embedding_stats,
        estimated_api_cost_usd=dense_artifacts.embedding_stats.estimated_cost_usd + ctx_est_cost,
        actual_run_cost_usd=dense_artifacts.embedding_stats.actual_run_cost_usd + ctx_act_cost,
        timestamp_utc=datetime.now(UTC).isoformat(),
        context_model=dense_artifacts.context_model,
        context_stats=dense_artifacts.context_stats,
        ingestion=ingestion,
        lift_vs_baseline=lift_vs_baseline,
        dense_stage=cfg.dense_stage,
        sparse_encoder=cfg.sparse_encoder_name,
        sparse_stats=sparse_stats,
        retrieval_mode=primary_mode.mode,
        fusion_config=cfg.primary_fusion,
        candidate_pool_size=pool_size,
        mode_comparisons=mode_evaluations,
        per_query=primary_mode.per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path


def _guard_and_load_dense_for_hybrid(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    cfg: _ResolvedHybridConfig,
    overrides: _DenseOverrides,
    *,
    auto_approve: bool,
    confirm_fn: Callable[[StageV1CostEstimate | StageV2CostEstimate], bool] | None,
) -> tuple[_DenseStageArtifacts, list[str]]:
    if not auto_approve:
        estimate = _estimate_dense_stage_cost(registry, loaded_slice, cfg.dense_stage, overrides)
        if (
            estimate is not None
            and estimate.has_paid_work
            and (confirm_fn is None or not confirm_fn(estimate))
        ):
            raise IngestionAbortedError(
                f"Stage {cfg.stage_id.upper()} paid dense ingestion ({cfg.dense_stage}) aborted "
                f"for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )
    return _load_dense_stage_artifacts(registry, loaded_slice, cfg.dense_stage, overrides)


@dataclass(frozen=True)
class _PreparedHybridRun:
    cfg: _ResolvedHybridConfig
    loaded_slice: BenchmarkSlice
    dense_artifacts: _DenseStageArtifacts
    pool_size: int
    suffix_parts: list[str]


def _prepare_hybrid_run(
    registry: RegistryConfig,
    stage_id: HybridStageId,
    *,
    slice_id: str | None,
    dense_stage: str | None,
    sparse_encoder_name: str | None,
    fusion_strategy: FusionStrategy | None,
    rrf_k: int | None,
    dense_weight: float | None,
    sparse_weight: float | None,
    candidate_pool_size: int | None,
    benchmark_slice: BenchmarkSlice | None,
    overrides: _DenseOverrides,
    auto_download: bool,
    auto_approve: bool,
    confirm_fn: Callable[[StageV1CostEstimate | StageV2CostEstimate], bool] | None,
) -> _PreparedHybridRun:
    cfg = validate_hybrid_stage_options(
        registry,
        stage_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        context_model_name=overrides.context_model_name,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    dense_artifacts, model_suffix = _guard_and_load_dense_for_hybrid(
        registry,
        loaded_slice,
        cfg,
        overrides,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
    )
    default_pool_size = registry.initial_candidate_limit(
        loaded_slice.slice_id,
        loaded_slice.relevance_unit,
        stage_id=stage_id,
    )
    pool_size = candidate_pool_size if candidate_pool_size is not None else default_pool_size
    suffix_parts = list(cfg.suffix_parts)
    if candidate_pool_size is not None and candidate_pool_size != default_pool_size:
        suffix_parts.append(f"pool{candidate_pool_size}")
    suffix_parts.extend(model_suffix)
    return _PreparedHybridRun(
        cfg=cfg,
        loaded_slice=loaded_slice,
        dense_artifacts=dense_artifacts,
        pool_size=pool_size,
        suffix_parts=suffix_parts,
    )


def _with_bm25s_lift(
    learned_eval: ModeEvaluation,
    baseline_eval: ModeEvaluation,
) -> ModeEvaluation:
    return learned_eval.model_copy(
        update={
            "lift_vs_bm25s": _metric_lift(
                baseline_eval.mode,
                learned_eval.metrics,
                baseline_eval.metrics,
            )
        }
    )


def _require_dense_eval(suite: _SparseSuiteResult) -> ModeEvaluation:
    if suite.dense_eval is None:
        raise RuntimeError("Expected pure dense ModeEvaluation from hybrid suite")
    return suite.dense_eval


def run_stage_v3a(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV1CostEstimate | StageV2CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    prep = _prepare_hybrid_run(
        registry,
        "v3a",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=None,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        benchmark_slice=benchmark_slice,
        overrides=_DenseOverrides(
            model_name=model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            contextualized_embedder=contextualized_embedder,
            context_generator=context_generator,
            token_counter=token_counter,
        ),
        auto_download=auto_download,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
    )
    cfg = prep.cfg
    loaded_slice = prep.loaded_slice

    t_sparse_fit = time.perf_counter()
    sparse_encoder = BM25SSparseEncoder(cfg.sparse_spec)
    chunk_sparse = sparse_encoder.fit_transform_corpus(
        [chunk.content for chunk in loaded_slice.corpus.chunks]
    )
    sparse_fit_s = time.perf_counter() - t_sparse_fit
    query_sparse = sparse_encoder.encode_queries([query.text for query in loaded_slice.queries])

    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    hybrid_col = _hybrid_collection_name(
        "v3a",
        loaded_slice.slice_id,
        prep.dense_artifacts,
        cfg.sparse_encoder_name,
    )
    suite = _evaluate_sparse_suite(
        registry,
        loaded_slice,
        prep.dense_artifacts,
        chunk_sparse,
        query_sparse,
        storage_dir=qdrant_dir,
        collection_name=hybrid_col,
        sparse_idf=False,
        rrf_config=cfg.rrf_config,
        linear_config=cfg.linear_config,
        pool_size=prep.pool_size,
        labels=_SparseSuiteLabels(
            sparse_encoder_name=cfg.sparse_encoder_name,
            sparse_mode="bm25s",
            sparse_label="Pure BM25S",
            rrf_mode="rrf",
            rrf_label=cfg.rrf_config.format_mode_label(),
            linear_mode="linear",
            linear_label=cfg.linear_config.format_mode_label(),
        ),
        evaluate_dense=True,
    )
    mode_evaluations = [
        _require_dense_eval(suite),
        suite.sparse_eval,
        suite.rrf_eval,
        suite.linear_eval,
    ]
    return _build_hybrid_run_result(
        registry,
        loaded_slice,
        prep.dense_artifacts,
        cfg,
        mode_evaluations,
        pool_size=prep.pool_size,
        sparse_encode_s=sparse_fit_s,
        sparse_stats=None,
        suffix_parts=prep.suffix_parts,
        output_path=output_path,
    )


def run_stage_v3b(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    sparse_encoder: LearnedSparseEncoder | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV1CostEstimate | StageV2CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    prep = _prepare_hybrid_run(
        registry,
        "v3b",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        benchmark_slice=benchmark_slice,
        overrides=_DenseOverrides(
            model_name=model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            contextualized_embedder=contextualized_embedder,
            context_generator=context_generator,
            token_counter=token_counter,
        ),
        auto_download=auto_download,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
    )
    cfg = prep.cfg
    if cfg.bm25s_spec is None:
        raise RuntimeError("Stage V3b requires baseline bm25s sparse encoder spec")
    loaded_slice = prep.loaded_slice

    # Keep metadata, collection naming, and output filename aligned when sparse_encoder is injected.
    active_sparse_spec = (
        sparse_encoder.encoder_spec if sparse_encoder is not None else cfg.sparse_spec
    )
    active_sparse_name = cfg.sparse_encoder_name
    suffix_parts = list(prep.suffix_parts)
    if (
        sparse_encoder is not None
        and sparse_encoder_name is None
        and active_sparse_spec.model_id
        and active_sparse_spec.model_id != cfg.sparse_spec.model_id
    ):
        active_sparse_name = active_sparse_spec.model_id
        suffix_parts.insert(0, active_sparse_name)
    effective_cfg = _ResolvedHybridConfig(
        stage_id=cfg.stage_id,
        dense_stage=cfg.dense_stage,
        sparse_encoder_name=active_sparse_name,
        sparse_spec=active_sparse_spec,
        rrf_config=cfg.rrf_config,
        linear_config=cfg.linear_config,
        primary_fusion=cfg.primary_fusion,
        suffix_parts=suffix_parts,
        bm25s_spec=cfg.bm25s_spec,
    )

    chunk_texts = [chunk.content for chunk in loaded_slice.corpus.chunks]
    query_texts = [query.text for query in loaded_slice.queries]

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    active_sparse = sparse_encoder or create_learned_sparse_encoder(
        active_sparse_spec,
        cache_dir=cache_dir / "fastembed",
    )
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_sparse = CachedSparseEncoder(active_sparse, cache)
        t_sparse = time.perf_counter()
        chunk_learned, chunk_sparse_stats = cached_sparse.encode_texts(chunk_texts, "document")
        sparse_encode_s = time.perf_counter() - t_sparse
        query_learned, query_sparse_stats = cached_sparse.encode_texts(query_texts, "query")
    sparse_stats = chunk_sparse_stats.combine(query_sparse_stats)

    bm25s_encoder = BM25SSparseEncoder(cfg.bm25s_spec)
    chunk_bm25s = bm25s_encoder.fit_transform_corpus(chunk_texts)
    query_bm25s = bm25s_encoder.encode_queries(query_texts)

    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    learned_col = _hybrid_collection_name(
        "v3b",
        loaded_slice.slice_id,
        prep.dense_artifacts,
        active_sparse_name,
    )
    learned_suite = _evaluate_sparse_suite(
        registry,
        loaded_slice,
        prep.dense_artifacts,
        chunk_learned,
        query_learned,
        storage_dir=qdrant_dir,
        collection_name=learned_col,
        sparse_idf=active_sparse_spec.requires_idf,
        rrf_config=cfg.rrf_config,
        linear_config=cfg.linear_config,
        pool_size=prep.pool_size,
        labels=_SparseSuiteLabels(
            sparse_encoder_name=active_sparse_name,
            sparse_mode="learned_sparse",
            sparse_label=f"Pure {active_sparse_name}",
            rrf_mode="rrf",
            rrf_label=f"{active_sparse_name} {cfg.rrf_config.format_mode_label()}",
            linear_mode="linear",
            linear_label=f"{active_sparse_name} {cfg.linear_config.format_mode_label()}",
        ),
        evaluate_dense=True,
    )
    dense_eval = _require_dense_eval(learned_suite)

    # Evaluate lexical bm25s head-to-head in an isolated collection with identical pool/fusion.
    with tempfile.TemporaryDirectory() as tmp:
        bm25s_suite = _evaluate_sparse_suite(
            registry,
            loaded_slice,
            prep.dense_artifacts,
            chunk_bm25s,
            query_bm25s,
            storage_dir=Path(tmp),
            collection_name="bm25s_comparison_hybrid",
            sparse_idf=False,
            rrf_config=cfg.rrf_config,
            linear_config=cfg.linear_config,
            pool_size=prep.pool_size,
            labels=_SparseSuiteLabels(
                sparse_encoder_name="bm25s",
                sparse_mode="bm25s",
                sparse_label="Pure BM25S",
                rrf_mode="bm25s_rrf",
                rrf_label=f"BM25S {cfg.rrf_config.format_mode_label()}",
                linear_mode="bm25s_linear",
                linear_label=f"BM25S {cfg.linear_config.format_mode_label()}",
            ),
            evaluate_dense=False,
            dense_baseline_metrics=dense_eval.metrics,
        )

    mode_evaluations = [
        dense_eval,
        bm25s_suite.sparse_eval,
        bm25s_suite.rrf_eval,
        bm25s_suite.linear_eval,
        _with_bm25s_lift(learned_suite.sparse_eval, bm25s_suite.sparse_eval),
        _with_bm25s_lift(learned_suite.rrf_eval, bm25s_suite.rrf_eval),
        _with_bm25s_lift(learned_suite.linear_eval, bm25s_suite.linear_eval),
    ]
    return _build_hybrid_run_result(
        registry,
        loaded_slice,
        prep.dense_artifacts,
        effective_cfg,
        mode_evaluations,
        pool_size=prep.pool_size,
        sparse_encode_s=sparse_encode_s,
        sparse_stats=sparse_stats,
        suffix_parts=suffix_parts,
        output_path=output_path,
    )


@dataclass(frozen=True)
class _ResolvedV4aConfig:
    dense_stage: DenseStage
    sparse_encoder_name: str
    sparse_spec: SparseEncoderSpec
    primary_fusion: FusionConfig
    reranker_name: str
    reranker_spec: RerankerSpec
    pool_depths: tuple[int, ...]
    candidate_pool_size: int | None
    suffix_parts: list[str]


@dataclass(frozen=True)
class _HybridCandidatePools:
    pools_per_query: list[list[RetrievedChunk]]
    baseline_hits_per_query: list[list[RetrievedChunk]]
    pool_latencies_ms: list[float]
    baseline_latencies_ms: list[float]
    sparse_encode_s: float
    sparse_stats: SparseEmbeddingStats | None
    index_memory_mb: float
    indexing_latency_s: float


def validate_v4a_options(
    registry: RegistryConfig,
    *,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    reranker_name: str | None = None,
    rerank_pool_depths: Sequence[int] | None = None,
    context_model_name: str | None = None,
) -> _ResolvedV4aConfig:
    stage_spec = registry.get_stage("v4a")
    common = _resolve_common_hybrid_fields(
        registry,
        "v4a",
        default_sparse_fallback="splade-pp",
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        context_model_name=context_model_name,
    )

    default_reranker = stage_spec.reranker_model or "rerank-3"
    resolved_reranker_name = reranker_name or default_reranker
    reranker_spec = registry.get_reranker(resolved_reranker_name)

    top_k = registry.defaults.top_k
    default_depths = tuple(sorted(stage_spec.rerank_pool_depths or (20, 50)))
    raw_depths = (
        list(rerank_pool_depths) if rerank_pool_depths is not None else list(default_depths)
    )
    if not raw_depths:
        raise ValueError("rerank_pool_depths must contain at least one depth")
    if len(set(raw_depths)) != len(raw_depths):
        raise ValueError(f"rerank_pool_depths contains duplicate values: {raw_depths}")
    if any(depth < top_k for depth in raw_depths):
        raise ValueError(
            f"All rerank_pool_depths ({raw_depths}) must be at least top_k ({top_k})"
        )
    resolved_depths = tuple(sorted(raw_depths))
    _validate_rerank_depths_limit(resolved_depths, reranker_spec)

    if candidate_pool_size is not None and candidate_pool_size < max(resolved_depths):
        raise ValueError(
            f"candidate_pool_size ({candidate_pool_size}) must be at least "
            f"max rerank pool depth ({max(resolved_depths)})"
        )

    suffix_parts: list[str] = []
    if resolved_reranker_name != default_reranker:
        suffix_parts.append(resolved_reranker_name)
    suffix_parts.extend(common.suffix_parts)
    if resolved_depths != default_depths:
        suffix_parts.append("depths" + "_".join(str(d) for d in resolved_depths))

    return _ResolvedV4aConfig(
        dense_stage=common.dense_stage,
        sparse_encoder_name=common.sparse_encoder_name,
        sparse_spec=common.sparse_spec,
        primary_fusion=common.primary_fusion,
        reranker_name=resolved_reranker_name,
        reranker_spec=reranker_spec,
        pool_depths=resolved_depths,
        candidate_pool_size=candidate_pool_size,
        suffix_parts=suffix_parts,
    )


def _validate_rerank_depths_limit(depths: Sequence[int], reranker_spec: RerankerSpec) -> None:
    if depths and max(depths) > reranker_spec.max_documents:
        raise ValueError(
            f"Max rerank pool depth ({max(depths)}) exceeds "
            f"{reranker_spec.model_id} max_documents ({reranker_spec.max_documents})"
        )


def _encode_sparse_for_slice(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    sparse_spec: SparseEncoderSpec,
    *,
    sparse_encoder: LearnedSparseEncoder | None = None,
) -> tuple[list[SparseVectorData], list[SparseVectorData], float, SparseEmbeddingStats | None]:
    chunk_texts = [chunk.content for chunk in loaded_slice.corpus.chunks]
    query_texts = [query.text for query in loaded_slice.queries]

    if sparse_spec.provider == "bm25s":
        t0 = time.perf_counter()
        encoder = BM25SSparseEncoder(sparse_spec)
        chunk_sparse = encoder.fit_transform_corpus(chunk_texts)
        encode_s = time.perf_counter() - t0
        query_sparse = encoder.encode_queries(query_texts)
        return chunk_sparse, query_sparse, encode_s, None

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    active_sparse = sparse_encoder or create_learned_sparse_encoder(
        sparse_spec,
        cache_dir=cache_dir / "fastembed",
    )
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_sparse = CachedSparseEncoder(active_sparse, cache)
        t0 = time.perf_counter()
        chunk_sparse, chunk_stats = cached_sparse.encode_texts(chunk_texts, "document")
        encode_s = time.perf_counter() - t0
        query_sparse, query_stats = cached_sparse.encode_texts(query_texts, "query")
    return chunk_sparse, query_sparse, encode_s, chunk_stats.combine(query_stats)


def _build_hybrid_candidate_pools(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
    sparse_spec: SparseEncoderSpec,
    primary_fusion: FusionConfig,
    first_stage_pool_size: int,
    *,
    storage_dir: Path | None,
    collection_name: str,
    sparse_encoder: LearnedSparseEncoder | None = None,
) -> _HybridCandidatePools:
    top_k = registry.defaults.top_k
    chunks = loaded_slice.corpus.chunks
    total_chunks = len(chunks)
    indexed_documents = len({chunk.doc_id for chunk in chunks})

    chunk_sparse, query_sparse, sparse_encode_s, sparse_stats = _encode_sparse_for_slice(
        registry,
        loaded_slice,
        sparse_spec,
        sparse_encoder=sparse_encoder,
    )

    with QdrantLocalIndex(storage_dir) as index:
        t_idx = time.perf_counter()
        index.recreate_collection(
            collection_name,
            dense_artifacts.embed_spec.dimensions,
            distance=registry.index.distance,
            enable_sparse=True,
            sparse_idf=sparse_spec.requires_idf,
        )
        index.index_chunks(
            collection_name,
            chunks,
            dense_artifacts.chunk_vectors,
            sparse_vectors=chunk_sparse,
            batch_size=registry.index.upsert_batch_size,
        )
        indexing_latency_s = time.perf_counter() - t_idx

        def _hybrid_search(q_idx: int, limit: int) -> list[RetrievedChunk]:
            dense_hits = index.search_dense(
                collection_name,
                dense_artifacts.query_vectors[q_idx],
                limit=limit,
            )
            sparse_hits = index.search_sparse(
                collection_name,
                query_sparse[q_idx],
                limit=limit,
            )
            return fuse_candidates(dense_hits, sparse_hits, primary_fusion)

        pools_per_query: list[list[RetrievedChunk]] = []
        baseline_hits_per_query: list[list[RetrievedChunk]] = []
        pool_latencies_ms: list[float] = []
        baseline_latencies_ms: list[float] = []
        base_limit = min(first_stage_pool_size, total_chunks)
        required_docs = min(top_k, indexed_documents)

        for q_idx in range(len(loaded_slice.queries)):
            t0 = time.perf_counter()
            base_hits = _hybrid_search(q_idx, base_limit) if total_chunks > 0 else []
            pool_ms = (time.perf_counter() - t0) * 1000.0
            pools_per_query.append(base_hits)
            pool_latencies_ms.append(pool_ms)

            # Expand baseline only if document-level MaxP dedup needs more unique parent docs.
            if (
                loaded_slice.relevance_unit == "document"
                and total_chunks > 0
                and len({h.doc_id for h in base_hits}) < required_docs
                and base_limit < total_chunks
            ):
                t_exp = time.perf_counter()
                baseline_hits = _search_candidates_with_expansion(
                    partial(_hybrid_search, q_idx),
                    relevance_unit="document",
                    top_k=top_k,
                    initial_limit=min(base_limit * 2, total_chunks),
                    total_chunks=total_chunks,
                    indexed_documents=indexed_documents,
                )
                baseline_ms = pool_ms + (time.perf_counter() - t_exp) * 1000.0
            else:
                baseline_hits = base_hits
                baseline_ms = pool_ms

            baseline_hits_per_query.append(baseline_hits)
            baseline_latencies_ms.append(baseline_ms)

    index_memory_mb = (
        measure_collection_memory_mb(storage_dir, collection_name)
        if storage_dir is not None
        else 0.0
    )
    return _HybridCandidatePools(
        pools_per_query=pools_per_query,
        baseline_hits_per_query=baseline_hits_per_query,
        pool_latencies_ms=pool_latencies_ms,
        baseline_latencies_ms=baseline_latencies_ms,
        sparse_encode_s=sparse_encode_s,
        sparse_stats=sparse_stats,
        index_memory_mb=index_memory_mb,
        indexing_latency_s=indexing_latency_s,
    )


def _resolve_v4a_first_stage_pool(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    cfg: _ResolvedV4aConfig,
) -> tuple[int, int]:
    default_pool = max(
        registry.initial_candidate_limit(
            loaded_slice.slice_id,
            loaded_slice.relevance_unit,
            stage_id="v4a",
        ),
        max(cfg.pool_depths),
    )
    resolved = cfg.candidate_pool_size if cfg.candidate_pool_size is not None else default_pool
    return resolved, default_pool


def _estimate_v0_uncached_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    overrides: _DenseOverrides,
    counter: TokenCounter,
) -> tuple[bool, float]:
    embed_spec, _ = _resolve_embed_spec(
        registry,
        "v0",
        model_name=overrides.model_name,
        embedder=overrides.embedder,
    )
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        _, doc_missing = inspect_embedding_cache(
            cache,
            embed_spec,
            [chunk.content for chunk in loaded_slice.corpus.chunks],
            "document",
        )
        _, query_missing = inspect_embedding_cache(
            cache,
            embed_spec,
            [query.text for query in loaded_slice.queries],
            "query",
        )
    if not doc_missing and not query_missing:
        return False, 0.0
    uncached_tokens = sum(counter(t) for t in doc_missing) + sum(counter(t) for t in query_missing)
    return True, tokens_to_usd(uncached_tokens, embed_spec.cost_per_million_tokens_usd)


def _estimate_resolved_v4a_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    cfg: _ResolvedV4aConfig,
    *,
    reranker_spec: RerankerSpec,
    sparse_spec: SparseEncoderSpec,
    overrides: _DenseOverrides,
    sparse_encoder: LearnedSparseEncoder | None = None,
) -> StageV4aCostEstimate:
    _validate_rerank_depths_limit(cfg.pool_depths, reranker_spec)
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    raw_counter = overrides.token_counter or make_tiktoken_counter(
        reranker_spec.tiktoken_encoding,
        cache_dir=cache_dir,
    )
    tok_memo: dict[str, int] = {}

    def counter(text: str) -> int:
        cached = tok_memo.get(text)
        if cached is None:
            cached = raw_counter(text)
            tok_memo[text] = cached
        return cached

    dense_est = _estimate_dense_stage_cost(registry, loaded_slice, cfg.dense_stage, overrides)
    if cfg.dense_stage == "v0":
        dense_has_paid, dense_cost = _estimate_v0_uncached_cost(
            registry, loaded_slice, overrides, counter
        )
    else:
        dense_cost = dense_est.projected_total_cost_usd if dense_est is not None else 0.0
        dense_has_paid = dense_est is not None and dense_est.has_paid_work

    query_count = len(loaded_slice.queries)
    depth_estimates: list[RerankDepthCostEstimate] = []

    if dense_has_paid:
        # First-stage dense embeddings are uncached; project rerank cost from average chunk length.
        chunks = loaded_slice.corpus.chunks
        avg_chunk_tok = round(
            sum(counter(chunk.content) for chunk in chunks) / len(chunks)
        ) if chunks else 0
        for depth in cfg.pool_depths:
            effective_n = min(depth, len(chunks))
            uncached_tokens = 0
            misses = 0
            for query in loaded_slice.queries:
                if effective_n == 0:
                    continue
                misses += 1
                pair_tok = capped_pair_tokens(counter(query.text), avg_chunk_tok, reranker_spec)
                req_tok = effective_n * pair_tok
                if req_tok > reranker_spec.max_tokens_per_request:
                    raise ValueError(
                        f"Projected rerank request ({req_tok:,} tokens) exceeds "
                        f"{reranker_spec.model_id} max_tokens_per_request "
                        f"({reranker_spec.max_tokens_per_request:,})"
                    )
                uncached_tokens += req_tok
            depth_cost = tokens_to_usd(uncached_tokens, reranker_spec.cost_per_million_tokens_usd)
            depth_estimates.append(
                RerankDepthCostEstimate(
                    candidate_pool_size=depth,
                    cache_hits=0,
                    cache_misses=misses,
                    uncached_tokens=uncached_tokens,
                    projected_cost_usd=depth_cost,
                    projected_per_query_cost_usd=depth_cost / query_count if query_count else 0.0,
                )
            )
        rerank_cost = sum(d.projected_cost_usd for d in depth_estimates)
        return StageV4aCostEstimate(
            slice_id=loaded_slice.slice_id,
            slice_name=loaded_slice.name,
            dense_stage=cfg.dense_stage,
            sparse_encoder=cfg.sparse_encoder_name,
            reranker_model=reranker_spec.model_id,
            query_count=query_count,
            depth_estimates=depth_estimates,
            dense_cost_estimate=dense_est,
            dense_has_paid_work=dense_has_paid,
            projected_dense_cost_usd=dense_cost,
            projected_rerank_cost_usd=rerank_cost,
            projected_total_cost_usd=dense_cost + rerank_cost,
            rerank_cache_checked=False,
        )

    # First-stage dense vectors are cached; build in-memory hybrid pools to inspect rerank cache.
    dense_artifacts, _ = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        cfg.dense_stage,
        overrides,
    )
    first_stage_pool, _ = _resolve_v4a_first_stage_pool(registry, loaded_slice, cfg)
    pools = _build_hybrid_candidate_pools(
        registry,
        loaded_slice,
        dense_artifacts,
        sparse_spec,
        cfg.primary_fusion,
        first_stage_pool,
        storage_dir=None,
        collection_name="v4a_dry_run_hybrid",
        sparse_encoder=sparse_encoder,
    )

    chunk_by_id = {chunk.chunk_id: chunk for chunk in loaded_slice.corpus.chunks}
    seen_miss_keys: set[str] = set()
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        for depth in cfg.pool_depths:
            requests: list[tuple[str, list[str]]] = []
            for q_idx, query in enumerate(loaded_slice.queries):
                pool_hits = pools.pools_per_query[q_idx][:depth]
                doc_texts = [chunk_by_id[h.chunk_id].content for h in pool_hits]
                requests.append((query.text, doc_texts))

            non_empty_reqs = [(q, docs) for q, docs in requests if docs]
            non_empty_entries = inspect_rerank_cache(cache, reranker_spec, non_empty_reqs)
            entry_iter = iter(non_empty_entries)

            hits = 0
            misses = 0
            uncached_tokens = 0
            full_tokens = 0
            for q_text, doc_texts in requests:
                if not doc_texts:
                    continue
                entry = next(entry_iter)
                if entry is not None:
                    hits += 1
                    full_tokens += entry.total_tokens
                    continue

                est_tok = estimate_rerank_tokens(q_text, doc_texts, reranker_spec, counter)
                if est_tok > reranker_spec.max_tokens_per_request:
                    raise ValueError(
                        f"Projected rerank request ({est_tok:,} tokens) exceeds "
                        f"{reranker_spec.model_id} max_tokens_per_request "
                        f"({reranker_spec.max_tokens_per_request:,})"
                    )
                full_tokens += est_tok
                key = cache.make_key(
                    RERANK_NAMESPACE,
                    rerank_cache_payload(reranker_spec, q_text, doc_texts),
                )
                if key in seen_miss_keys:
                    hits += 1
                else:
                    seen_miss_keys.add(key)
                    misses += 1
                    uncached_tokens += est_tok

            proj_cost = tokens_to_usd(uncached_tokens, reranker_spec.cost_per_million_tokens_usd)
            full_cost = tokens_to_usd(full_tokens, reranker_spec.cost_per_million_tokens_usd)
            depth_estimates.append(
                RerankDepthCostEstimate(
                    candidate_pool_size=depth,
                    cache_hits=hits,
                    cache_misses=misses,
                    uncached_tokens=uncached_tokens,
                    projected_cost_usd=proj_cost,
                    projected_per_query_cost_usd=full_cost / query_count if query_count else 0.0,
                )
            )

    rerank_cost = sum(d.projected_cost_usd for d in depth_estimates)
    return StageV4aCostEstimate(
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        dense_stage=cfg.dense_stage,
        sparse_encoder=cfg.sparse_encoder_name,
        reranker_model=reranker_spec.model_id,
        query_count=query_count,
        depth_estimates=depth_estimates,
        dense_cost_estimate=dense_est,
        dense_has_paid_work=False,
        projected_dense_cost_usd=dense_cost,
        projected_rerank_cost_usd=rerank_cost,
        projected_total_cost_usd=dense_cost + rerank_cost,
        rerank_cache_checked=True,
    )


def estimate_stage_v4a_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    reranker_name: str | None = None,
    rerank_pool_depths: Sequence[int] | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    sparse_encoder: LearnedSparseEncoder | None = None,
    reranker: Reranker | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV4aCostEstimate:
    cfg = validate_v4a_options(
        registry,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        context_model_name=context_model_name,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    active_reranker_spec = reranker.model_spec if reranker is not None else cfg.reranker_spec
    _validate_rerank_depths_limit(cfg.pool_depths, active_reranker_spec)
    active_sparse_spec = (
        sparse_encoder.encoder_spec if sparse_encoder is not None else cfg.sparse_spec
    )
    return _estimate_resolved_v4a_cost(
        registry,
        loaded_slice,
        cfg,
        reranker_spec=active_reranker_spec,
        sparse_spec=active_sparse_spec,
        overrides=_DenseOverrides(
            model_name=model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            contextualized_embedder=contextualized_embedder,
            context_generator=context_generator,
            token_counter=token_counter,
        ),
        sparse_encoder=sparse_encoder,
    )


def run_stage_v4a(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    reranker_name: str | None = None,
    rerank_pool_depths: Sequence[int] | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
    sparse_encoder: LearnedSparseEncoder | None = None,
    reranker: Reranker | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV4aCostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    cfg = validate_v4a_options(
        registry,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        context_model_name=context_model_name,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    overrides = _DenseOverrides(
        model_name=model_name,
        context_model_name=context_model_name,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        token_counter=token_counter,
    )
    active_reranker_spec = reranker.model_spec if reranker is not None else cfg.reranker_spec
    _validate_rerank_depths_limit(cfg.pool_depths, active_reranker_spec)
    active_sparse_spec = (
        sparse_encoder.encoder_spec if sparse_encoder is not None else cfg.sparse_spec
    )
    active_reranker_name = cfg.reranker_name
    suffix_parts = list(cfg.suffix_parts)
    if (
        reranker is not None
        and reranker_name is None
        and active_reranker_spec.model_id != cfg.reranker_spec.model_id
    ):
        active_reranker_name = active_reranker_spec.model_id
        suffix_parts.insert(0, active_reranker_name)

    if not auto_approve:
        estimate = _estimate_resolved_v4a_cost(
            registry,
            loaded_slice,
            cfg,
            reranker_spec=active_reranker_spec,
            sparse_spec=active_sparse_spec,
            overrides=overrides,
            sparse_encoder=sparse_encoder,
        )
        if estimate.has_paid_work and (confirm_fn is None or not confirm_fn(estimate)):
            raise IngestionAbortedError(
                f"Stage V4a paid run aborted for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )

    dense_artifacts, model_suffix = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        cfg.dense_stage,
        overrides,
    )
    first_stage_pool, default_first_stage_pool = _resolve_v4a_first_stage_pool(
        registry,
        loaded_slice,
        cfg,
    )
    if candidate_pool_size is not None and candidate_pool_size != default_first_stage_pool:
        suffix_parts.append(f"pool{candidate_pool_size}")
    suffix_parts.extend(model_suffix)

    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    hybrid_col = _hybrid_collection_name(
        "v4a",
        loaded_slice.slice_id,
        dense_artifacts,
        cfg.sparse_encoder_name,
    )
    pools = _build_hybrid_candidate_pools(
        registry,
        loaded_slice,
        dense_artifacts,
        active_sparse_spec,
        cfg.primary_fusion,
        first_stage_pool,
        storage_dir=qdrant_dir,
        collection_name=hybrid_col,
        sparse_encoder=sparse_encoder,
    )

    top_k = registry.defaults.top_k
    base_rankings = [
        QueryRanking(
            query_id=query.query_id,
            retrieved_relevance_units=_project_hits_for_slice(
                pools.baseline_hits_per_query[q_idx],
                loaded_slice.relevance_unit,
                top_k,
            ),
            golden_relevance_units=query.golden_relevance_units,
            latency_ms=pools.baseline_latencies_ms[q_idx],
        )
        for q_idx, query in enumerate(loaded_slice.queries)
    ]
    base_metrics, base_latency, base_per_query = evaluate_rankings(
        base_rankings,
        record_top_k=top_k,
    )
    baseline_eval = ModeEvaluation(
        mode="hybrid_baseline",
        label=f"{cfg.sparse_encoder_name} {cfg.primary_fusion.format_mode_label()}",
        candidate_pool_size=first_stage_pool,
        metrics=base_metrics,
        latency=base_latency,
        added_latency=LatencyMetrics(p50_ms=0.0, p95_ms=0.0, mean_ms=0.0),
        index_memory_mb=pools.index_memory_mb,
        indexing_latency_s=pools.indexing_latency_s,
        sparse_encoder=cfg.sparse_encoder_name,
        fusion_config=cfg.primary_fusion,
        per_query_cost_usd=0.0,
        per_query=base_per_query,
    )

    chunk_by_id = {chunk.chunk_id: chunk for chunk in loaded_slice.corpus.chunks}
    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    active_reranker = reranker or create_reranker(active_reranker_spec)

    depth_evals: list[ModeEvaluation] = []
    total_rerank_stats = RerankStats(model_id=active_reranker_spec.model_id)
    query_count = len(loaded_slice.queries)

    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_reranker = CachedReranker(active_reranker, cache)
        for depth in cfg.pool_depths:
            batch_requests = [
                (
                    query,
                    [chunk_by_id[hit.chunk_id] for hit in pools.pools_per_query[q_idx][:depth]],
                )
                for q_idx, query in enumerate(loaded_slice.queries)
            ]
            responses, depth_stats = cached_reranker.rerank_many_with_stats(batch_requests)

            depth_rankings: list[QueryRanking] = []
            added_latencies_ms: list[float] = []
            for q_idx, (query, response) in enumerate(
                zip(loaded_slice.queries, responses, strict=True)
            ):
                added_ms = response.latency_ms
                added_latencies_ms.append(added_ms)
                total_ms = pools.pool_latencies_ms[q_idx] + added_ms
                retrieved_units = _project_hits_for_slice(
                    response.hits,
                    loaded_slice.relevance_unit,
                    top_k,
                )
                depth_rankings.append(
                    QueryRanking(
                        query_id=query.query_id,
                        retrieved_relevance_units=retrieved_units,
                        golden_relevance_units=query.golden_relevance_units,
                        latency_ms=total_ms,
                    )
                )

            depth_metrics, depth_latency, depth_per_query = evaluate_rankings(
                depth_rankings,
                record_top_k=top_k,
            )
            added_latency = compute_latency_metrics(added_latencies_ms)
            per_query_cost = depth_stats.estimated_cost_usd / query_count if query_count else 0.0
            depth_evals.append(
                ModeEvaluation(
                    mode="rerank",
                    label=f"{active_reranker_name} (N={depth})",
                    candidate_pool_size=depth,
                    metrics=depth_metrics,
                    latency=depth_latency,
                    added_latency=added_latency,
                    index_memory_mb=pools.index_memory_mb,
                    indexing_latency_s=pools.indexing_latency_s,
                    sparse_encoder=cfg.sparse_encoder_name,
                    fusion_config=cfg.primary_fusion,
                    reranker_model=active_reranker_spec.model_id,
                    lift_vs_first_stage=_metric_lift(
                        "hybrid_baseline",
                        depth_metrics,
                        base_metrics,
                    ),
                    rerank_stats=depth_stats,
                    per_query_cost_usd=per_query_cost,
                    per_query=depth_per_query,
                )
            )
            total_rerank_stats = total_rerank_stats.combine(depth_stats)

    primary_mode = depth_evals[-1]
    ingestion, ctx_est_cost, ctx_act_cost = _build_stage_ingestion_stats(
        dense_artifacts,
        sparse_encode_s=pools.sparse_encode_s,
        indexing_latency_s=pools.indexing_latency_s,
    )
    lift_vs_baseline = _compute_baseline_lift(
        registry,
        loaded_slice.slice_id,
        dense_artifacts.embed_spec,
        primary_mode.metrics,
        require_same_embedding_model=False,
    )

    result = RunResult(
        stage="v4a",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense_artifacts.embed_spec.model_id,
        dimensions=dense_artifacts.embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=query_count,
        top_k=top_k,
        metrics=primary_mode.metrics,
        latency=primary_mode.latency,
        index_memory_mb=pools.index_memory_mb,
        embedding_stats=dense_artifacts.embedding_stats,
        estimated_api_cost_usd=(
            dense_artifacts.embedding_stats.estimated_cost_usd
            + ctx_est_cost
            + total_rerank_stats.estimated_cost_usd
        ),
        actual_run_cost_usd=(
            dense_artifacts.embedding_stats.actual_run_cost_usd
            + ctx_act_cost
            + total_rerank_stats.actual_run_cost_usd
        ),
        timestamp_utc=datetime.now(UTC).isoformat(),
        context_model=dense_artifacts.context_model,
        context_stats=dense_artifacts.context_stats,
        ingestion=ingestion,
        lift_vs_baseline=lift_vs_baseline,
        dense_stage=cfg.dense_stage,
        sparse_encoder=cfg.sparse_encoder_name,
        sparse_stats=pools.sparse_stats,
        retrieval_mode="rerank",
        fusion_config=cfg.primary_fusion,
        candidate_pool_size=primary_mode.candidate_pool_size,
        reranker_model=active_reranker_spec.model_id,
        rerank_stats=total_rerank_stats,
        added_latency=primary_mode.added_latency,
        per_query_cost_usd=primary_mode.per_query_cost_usd,
        rerank_pool_depths=list(cfg.pool_depths),
        lift_vs_first_stage=primary_mode.lift_vs_first_stage,
        mode_comparisons=[baseline_eval, *depth_evals],
        per_query=primary_mode.per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path
