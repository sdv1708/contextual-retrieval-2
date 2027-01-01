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
from contextual_retrieval.compression import CompressedDenseStore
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
    CompressionConfig,
    CompressionEvaluation,
    ContextStats,
    DenseStage,
    EmbeddingStats,
    FusionConfig,
    FusionStrategy,
    IngestionStats,
    LatencyMetrics,
    MetricLift,
    ModeEvaluation,
    PrecisionMode,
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
    StageV4CostEstimate,
    StorageFootprint,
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
from contextual_retrieval.index import (
    QdrantLocalIndex,
    measure_collection_memory_mb,
    measure_collection_storage,
    measure_directory_storage,
)
from contextual_retrieval.offload import attach_offload_info
from contextual_retrieval.registry import (
    LLMModelSpec,
    ModelSpec,
    RegistryConfig,
    RerankerProvider,
    RerankerSpec,
    SparseEncoderSpec,
)
from contextual_retrieval.reranker import (
    RERANK_NAMESPACE,
    CachedReranker,
    Reranker,
    create_reranker,
    estimate_cold_rerank_request_tokens,
    estimate_rerank_request_tokens,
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
    target_dimensions: int | None = None,
) -> MetricLift | None:
    results_dir = registry.resolve_path(registry.paths.results_dir)
    v0_default_model = registry.stages["v0"].embedding_model if "v0" in registry.stages else None
    expected_dims = target_dimensions if target_dimensions is not None else embed_spec.dimensions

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
        if baseline.dimensions != expected_dims:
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
    compression: CompressionConfig | None = None,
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
                compression=compression,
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
    compression: CompressionConfig | None = None,
) -> _SparseSuiteResult:
    """Index a hybrid collection and evaluate sparse + fused modes via shared Qdrant search."""
    top_k = registry.defaults.top_k
    chunks = loaded_slice.corpus.chunks
    embed_spec = dense_artifacts.embed_spec
    dense_dims = compression.dimensions if compression is not None else embed_spec.dimensions

    with QdrantLocalIndex(storage_dir) as index:
        t_hybrid_idx = time.perf_counter()
        index.recreate_collection(
            collection_name,
            dense_dims,
            distance=registry.index.distance,
            enable_sparse=True,
            sparse_idf=sparse_idf,
            compression=compression,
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
            if compression is not None:
                dense_mem_mb, dense_idx_s = _measure_ephemeral_collection_mb(
                    registry,
                    loaded_slice,
                    collection_name="standalone_compressed_dense",
                    dimensions=compression.dimensions,
                    dense_vectors=dense_artifacts.chunk_vectors,
                    compression=compression,
                )
            else:
                dense_mem_mb, dense_idx_s = _measure_dense_baseline_storage(
                    registry,
                    loaded_slice,
                    dense_artifacts,
                )
            dense_label = (
                f"Compressed Dense ({compression.format_label()})"
                if compression is not None
                else f"Pure Dense ({dense_artifacts.dense_stage})"
            )
            dense_eval = ModeEvaluation(
                mode="dense",
                label=dense_label,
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
    compression: CompressionConfig | None = None,
) -> tuple[RunResult, Path]:
    primary_mode = next(
        entry for entry in mode_evaluations if entry.mode == cfg.primary_fusion.strategy
    )
    ingestion, ctx_est_cost, ctx_act_cost = _build_stage_ingestion_stats(
        dense_artifacts,
        sparse_encode_s=sparse_encode_s,
        indexing_latency_s=primary_mode.indexing_latency_s,
    )
    lift_vs_baseline = (
        _compute_baseline_lift(
            registry,
            loaded_slice.slice_id,
            dense_artifacts.embed_spec,
            primary_mode.metrics,
            require_same_embedding_model=False,
        )
        if compression is None
        else None
    )

    result = RunResult(
        stage=cfg.stage_id,
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense_artifacts.embed_spec.model_id,
        dimensions=(
            compression.dimensions
            if compression is not None
            else dense_artifacts.embed_spec.dimensions
        ),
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
        compression_config=compression,
        per_query=primary_mode.per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path


def _guard_and_load_dense_stage(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    stage_id: str,
    dense_stage: DenseStage,
    overrides: _DenseOverrides,
    *,
    auto_approve: bool,
    confirm_fn: Callable[[StageV1CostEstimate | StageV2CostEstimate], bool] | None,
) -> tuple[_DenseStageArtifacts, list[str]]:
    if not auto_approve:
        estimate = _estimate_dense_stage_cost(registry, loaded_slice, dense_stage, overrides)
        if (
            estimate is not None
            and estimate.has_paid_work
            and (confirm_fn is None or not confirm_fn(estimate))
        ):
            raise IngestionAbortedError(
                f"Stage {stage_id.upper()} paid dense ingestion ({dense_stage}) aborted "
                f"for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )
    return _load_dense_stage_artifacts(registry, loaded_slice, dense_stage, overrides)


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
    compression: CompressionConfig | None,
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
    dense_artifacts, model_suffix = _guard_and_load_dense_stage(
        registry,
        loaded_slice,
        cfg.stage_id,
        cfg.dense_stage,
        overrides,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
    )
    if (
        compression is not None
        and compression.dimensions > dense_artifacts.embed_spec.dimensions
    ):
        raise ValueError(
            f"compression.dimensions ({compression.dimensions}) exceeds source "
            f"embedding dimensions ({dense_artifacts.embed_spec.dimensions})"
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
    compression: CompressionConfig | None = None,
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
        compression=compression,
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
    suffix_parts = list(prep.suffix_parts)
    if compression is not None:
        hybrid_col = f"{hybrid_col}_{compression.config_id()}"
        suffix_parts.append(compression.config_id())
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
        compression=compression,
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
        suffix_parts=suffix_parts,
        output_path=output_path,
        compression=compression,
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
    compression: CompressionConfig | None = None,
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
        compression=compression,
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
    if compression is not None:
        suffix_parts.append(compression.config_id())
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
    if compression is not None:
        learned_col = f"{learned_col}_{compression.config_id()}"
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
        compression=compression,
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
            compression=compression,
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
        compression=compression,
    )


@dataclass(frozen=True)
class _ResolvedV3cConfig:
    dense_stage: DenseStage
    model_name: str | None
    embed_spec: ModelSpec
    configs: tuple[CompressionConfig, ...]
    sparse_encoder_name: str | None
    sparse_spec: SparseEncoderSpec | None
    fusion_config: FusionConfig | None
    suffix_parts: list[str]


def build_compression_sweep_configs(
    *,
    max_dimensions: int,
    dimensions: Sequence[int],
    precisions: Sequence[PrecisionMode],
    rescore_modes: Sequence[bool],
    oversampling: float = 3.0,
    scalar_quantile: float = 0.99,
) -> tuple[CompressionConfig, ...]:
    unique_dims = sorted({int(d) for d in dimensions}, reverse=True)
    if not unique_dims:
        raise ValueError("Compression sweep requires at least one Matryoshka dimension")
    for dim in unique_dims:
        if dim <= 0 or dim > max_dimensions:
            raise ValueError(
                f"Requested Matryoshka dimension {dim} is outside valid range 1..{max_dimensions}"
            )

    unique_precisions = list(dict.fromkeys(precisions))
    if not unique_precisions:
        raise ValueError("Compression sweep requires at least one precision mode")

    unique_rescores = list(dict.fromkeys(bool(r) for r in rescore_modes))
    if not unique_rescores:
        raise ValueError("Compression sweep requires at least one rescore mode")

    configs: list[CompressionConfig] = []
    for dim in unique_dims:
        for precision in unique_precisions:
            if precision == "float32":
                configs.append(
                    CompressionConfig(
                        dimensions=dim,
                        precision="float32",
                        rescore=False,
                        oversampling=oversampling,
                        scalar_quantile=scalar_quantile,
                    )
                )
            else:
                for rescore in unique_rescores:
                    configs.append(
                        CompressionConfig(
                            dimensions=dim,
                            precision=precision,
                            rescore=rescore,
                            oversampling=oversampling,
                            scalar_quantile=scalar_quantile,
                        )
                    )
    return tuple(configs)


@dataclass(frozen=True)
class _RawCompressionResult:
    config: CompressionConfig
    metrics: RetrievalMetrics
    latency: LatencyMetrics
    per_query: list[QueryEvaluation]
    storage: StorageFootprint
    indexing_latency_s: float


def validate_v3c_options(
    registry: RegistryConfig,
    *,
    dense_stage: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    dimensions: Sequence[int] | None = None,
    precisions: Sequence[PrecisionMode] | None = None,
    rescore_modes: Sequence[bool] | None = None,
    oversampling: float | None = None,
    scalar_quantile: float | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    embedder: DenseEmbedder | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    context_generator: ContextGenerator | None = None,
) -> _ResolvedV3cConfig:
    stage_spec = registry.get_stage("v3c")
    default_dense = stage_spec.dense_stage or "v2"
    resolved_dense_stage = _parse_dense_stage(dense_stage or default_dense)
    if context_model_name is not None and resolved_dense_stage != "v1":
        raise ValueError("--context-model is only supported when dense_stage is 'v1'.")

    # Use V3c's configured 2048d model by default when on its default dense_stage.
    effective_model_name = model_name
    if effective_model_name is None and resolved_dense_stage == default_dense:
        effective_model_name = stage_spec.embedding_model

    if resolved_dense_stage == "v2":
        embed_spec, _ = _resolve_v2_spec(
            registry,
            model_name=effective_model_name,
            embedder=contextualized_embedder,
        )
    elif resolved_dense_stage == "v1":
        embed_spec, _, _ = _resolve_v1_specs(
            registry,
            model_name=effective_model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            context_generator=context_generator,
        )
    else:
        embed_spec, _ = _resolve_embed_spec(
            registry,
            "v0",
            model_name=effective_model_name,
            embedder=embedder,
        )

    default_dims = [d for d in stage_spec.matryoshka_dimensions if d <= embed_spec.dimensions]
    if not default_dims:
        default_dims = [embed_spec.dimensions]
    elif embed_spec.dimensions not in default_dims:
        default_dims.insert(0, embed_spec.dimensions)
    default_dims = sorted(set(default_dims), reverse=True)

    resolved_dims = list(dimensions) if dimensions is not None else default_dims
    default_precisions: tuple[PrecisionMode, ...] = (
        stage_spec.precisions or ("float32", "int8", "binary")
    )
    resolved_precisions: Sequence[PrecisionMode] = (
        precisions if precisions is not None else default_precisions
    )
    default_rescores: tuple[bool, ...] = stage_spec.rescore_modes or (False, True)
    resolved_rescores: Sequence[bool] = (
        rescore_modes if rescore_modes is not None else default_rescores
    )
    resolved_oversampling = oversampling if oversampling is not None else stage_spec.oversampling
    resolved_quantile = (
        scalar_quantile if scalar_quantile is not None else stage_spec.scalar_quantile
    )

    configs = build_compression_sweep_configs(
        max_dimensions=embed_spec.dimensions,
        dimensions=resolved_dims,
        precisions=resolved_precisions,
        rescore_modes=resolved_rescores,
        oversampling=resolved_oversampling,
        scalar_quantile=resolved_quantile,
    )

    sparse_spec: SparseEncoderSpec | None = None
    fusion_config: FusionConfig | None = None
    if sparse_encoder_name is not None:
        sparse_spec = registry.get_sparse_encoder(sparse_encoder_name)
        resolved_fusion = fusion_strategy or stage_spec.fusion_strategy or "rrf"
        resolved_rrf_k = rrf_k if rrf_k is not None else stage_spec.rrf_k
        resolved_dense_w = dense_weight if dense_weight is not None else stage_spec.dense_weight
        resolved_sparse_w = sparse_weight if sparse_weight is not None else stage_spec.sparse_weight
        fusion_config = (
            FusionConfig(strategy="rrf", rrf_k=resolved_rrf_k)
            if resolved_fusion == "rrf"
            else FusionConfig(
                strategy="linear",
                dense_weight=resolved_dense_w,
                sparse_weight=resolved_sparse_w,
            )
        )
    elif any(opt is not None for opt in (fusion_strategy, rrf_k, dense_weight, sparse_weight)):
        raise ValueError(
            "Fusion options (--fusion, --rrf-k, --dense-weight, --sparse-weight) on Stage V3c "
            "require --sparse-encoder to enable hybrid mode."
        )

    top_k = registry.defaults.top_k
    if candidate_pool_size is not None and candidate_pool_size < top_k:
        raise ValueError(
            f"candidate_pool_size ({candidate_pool_size}) must be at least top_k ({top_k})"
        )

    suffix_parts: list[str] = []
    if resolved_dense_stage != default_dense:
        suffix_parts.append(resolved_dense_stage)
    if effective_model_name and effective_model_name != stage_spec.embedding_model:
        suffix_parts.append(effective_model_name)
    if context_model_name is not None:
        v1_default_ctx = registry.stages["v1"].context_model if "v1" in registry.stages else None
        if context_model_name != v1_default_ctx:
            suffix_parts.append(context_model_name)
    if sparse_encoder_name is not None:
        suffix_parts.append(f"hybrid_{sparse_encoder_name}")
        assert fusion_config is not None
        if fusion_config.strategy != (stage_spec.fusion_strategy or "rrf"):
            suffix_parts.append(fusion_config.strategy)
        if rrf_k is not None and rrf_k != stage_spec.rrf_k:
            suffix_parts.append(f"k{rrf_k}")
        if (
            (dense_weight is not None and dense_weight != stage_spec.dense_weight)
            or (sparse_weight is not None and sparse_weight != stage_spec.sparse_weight)
        ):
            suffix_parts.append(f"w{fusion_config.dense_weight:g}_{fusion_config.sparse_weight:g}")
    sorted_dims = sorted(set(resolved_dims), reverse=True)
    if dimensions is not None and sorted_dims != default_dims:
        suffix_parts.append("d" + "_".join(str(d) for d in sorted_dims))
    if precisions is not None and tuple(dict.fromkeys(resolved_precisions)) != default_precisions:
        suffix_parts.append("_".join(dict.fromkeys(resolved_precisions)))
    if rescore_modes is not None and tuple(dict.fromkeys(resolved_rescores)) != default_rescores:
        res_tag = "rescore_on" if resolved_rescores == (True,) else "rescore_off"
        suffix_parts.append(res_tag)
    if oversampling is not None and oversampling != stage_spec.oversampling:
        suffix_parts.append(f"ov{oversampling:g}")
    if scalar_quantile is not None and scalar_quantile != stage_spec.scalar_quantile:
        suffix_parts.append(f"q{scalar_quantile:g}")

    return _ResolvedV3cConfig(
        dense_stage=resolved_dense_stage,
        model_name=effective_model_name,
        embed_spec=embed_spec,
        configs=configs,
        sparse_encoder_name=sparse_encoder_name,
        sparse_spec=sparse_spec,
        fusion_config=fusion_config,
        suffix_parts=suffix_parts,
    )


def estimate_stage_v3c_cost(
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
    cfg = validate_v3c_options(
        registry,
        dense_stage=dense_stage,
        model_name=model_name,
        context_model_name=context_model_name,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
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
            model_name=cfg.model_name,
            context_model_name=context_model_name,
            embedder=embedder,
            contextualized_embedder=contextualized_embedder,
            context_generator=context_generator,
            token_counter=token_counter,
        ),
    )


def _encode_sparse_for_v3c(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    sparse_spec: SparseEncoderSpec,
    sparse_encoder: LearnedSparseEncoder | None,
) -> tuple[
    list[SparseVectorData],
    list[SparseVectorData],
    bool,
    SparseEmbeddingStats | None,
    float,
]:
    chunk_texts = [chunk.content for chunk in loaded_slice.corpus.chunks]
    query_texts = [query.text for query in loaded_slice.queries]
    if sparse_spec.provider == "bm25s":
        t0 = time.perf_counter()
        bm25 = BM25SSparseEncoder(sparse_spec)
        chunk_sparse = bm25.fit_transform_corpus(chunk_texts)
        encode_s = time.perf_counter() - t0
        query_sparse = bm25.encode_queries(query_texts)
        return chunk_sparse, query_sparse, False, None, encode_s

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    active = sparse_encoder or create_learned_sparse_encoder(
        sparse_spec,
        cache_dir=cache_dir / "fastembed",
    )
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_sparse = CachedSparseEncoder(active, cache)
        t0 = time.perf_counter()
        chunk_sparse, chunk_stats = cached_sparse.encode_texts(chunk_texts, "document")
        encode_s = time.perf_counter() - t0
        query_sparse, query_stats = cached_sparse.encode_texts(query_texts, "query")
    return (
        chunk_sparse,
        query_sparse,
        active.encoder_spec.requires_idf,
        chunk_stats.combine(query_stats),
        encode_s,
    )


def _run_v3c_sweep(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
    cfg: _ResolvedV3cConfig,
    *,
    baseline_idx: int,
    pool_size: int,
    chunk_sparse: Sequence[SparseVectorData] | None,
    query_sparse: Sequence[SparseVectorData] | None,
    sparse_idf: bool,
) -> list[_RawCompressionResult]:
    top_k = registry.defaults.top_k
    chunks = loaded_slice.corpus.chunks
    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    base_cfg = cfg.configs[baseline_idx]
    baseline_col = _sanitize_identifier(
        f"v3c_{loaded_slice.slice_id}_{cfg.dense_stage}_"
        f"{dense_artifacts.embed_spec.model_id}_{base_cfg.config_id()}"
        + (f"_{cfg.sparse_encoder_name}" if cfg.sparse_encoder_name else "")
    )
    is_hybrid = (
        chunk_sparse is not None and query_sparse is not None and cfg.fusion_config is not None
    )
    raw_results: list[_RawCompressionResult] = []

    if not is_hybrid:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, comp_cfg in enumerate(cfg.configs):
                store_dir = (
                    qdrant_dir / "collection" / baseline_col
                    if idx == baseline_idx
                    else tmp_dir / f"cfg_{idx}"
                )
                t_idx = time.perf_counter()
                with CompressedDenseStore.build(
                    store_dir,
                    chunks,
                    dense_artifacts.chunk_vectors,
                    comp_cfg,
                ) as store:
                    idx_s = time.perf_counter() - t_idx

                    def _dense_search(
                        q_idx: int,
                        limit: int,
                        s: CompressedDenseStore = store,
                    ) -> list[RetrievedChunk]:
                        return s.search(dense_artifacts.query_vectors[q_idx], limit=limit)

                    metrics, latency, per_query = _evaluate_query_loop(
                        loaded_slice,
                        top_k,
                        pool_size,
                        _dense_search,
                    )
                storage = measure_directory_storage(store_dir)
                raw_results.append(
                    _RawCompressionResult(comp_cfg, metrics, latency, per_query, storage, idx_s)
                )
        return raw_results

    assert query_sparse is not None
    assert cfg.fusion_config is not None
    fusion_cfg = cfg.fusion_config

    # Index sparse vectors into Qdrant ONCE, measure their physical SQLite size, then reuse
    # the live sparse collection across all dense compression configs to avoid O(K^2) reloads.
    with QdrantLocalIndex(qdrant_dir) as sparse_init:
        t_sp = time.perf_counter()
        sparse_init.recreate_collection(
            baseline_col,
            enable_sparse=True,
            sparse_idf=sparse_idf,
        )
        sparse_init.index_chunks(
            baseline_col,
            chunks,
            sparse_vectors=chunk_sparse,
            batch_size=registry.index.upsert_batch_size,
        )
        sparse_idx_s = time.perf_counter() - t_sp
    sparse_bytes = measure_collection_storage(qdrant_dir, baseline_col).index_bytes

    with tempfile.TemporaryDirectory() as tmp, QdrantLocalIndex(qdrant_dir) as sparse_index:
        tmp_dir = Path(tmp)
        for idx, comp_cfg in enumerate(cfg.configs):
            store_dir = (
                qdrant_dir / "collection" / baseline_col
                if idx == baseline_idx
                else tmp_dir / f"cfg_{idx}"
            )
            t_idx = time.perf_counter()
            with CompressedDenseStore.build(
                store_dir,
                chunks,
                dense_artifacts.chunk_vectors,
                comp_cfg,
            ) as store:
                dense_idx_s = time.perf_counter() - t_idx

                def _hybrid_search(
                    q_idx: int,
                    limit: int,
                    s: CompressedDenseStore = store,
                ) -> list[RetrievedChunk]:
                    dense_hits = s.search(dense_artifacts.query_vectors[q_idx], limit=limit)
                    sparse_hits = sparse_index.search_sparse(
                        baseline_col,
                        query_sparse[q_idx],
                        limit=limit,
                    )
                    return fuse_candidates(dense_hits, sparse_hits, fusion_cfg)

                metrics, latency, per_query = _evaluate_query_loop(
                    loaded_slice,
                    top_k,
                    pool_size,
                    _hybrid_search,
                )
            if idx == baseline_idx:
                storage = measure_collection_storage(qdrant_dir, baseline_col)
            else:
                dense_storage = measure_directory_storage(store_dir)
                combined_index = dense_storage.index_bytes + sparse_bytes
                storage = StorageFootprint(
                    vector_bytes=dense_storage.vector_bytes,
                    index_bytes=combined_index,
                    rescore_bytes=dense_storage.rescore_bytes,
                    total_bytes=combined_index + dense_storage.rescore_bytes,
                )
            raw_results.append(
                _RawCompressionResult(
                    comp_cfg,
                    metrics,
                    latency,
                    per_query,
                    storage,
                    dense_idx_s + (sparse_idx_s if idx == baseline_idx else 0.0),
                )
            )
    return raw_results


def run_stage_v3c(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    dense_stage: str | None = None,
    model_name: str | None = None,
    context_model_name: str | None = None,
    dimensions: Sequence[int] | None = None,
    precisions: Sequence[PrecisionMode] | None = None,
    rescore_modes: Sequence[bool] | None = None,
    oversampling: float | None = None,
    scalar_quantile: float | None = None,
    sparse_encoder_name: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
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
    cfg = validate_v3c_options(
        registry,
        dense_stage=dense_stage,
        model_name=model_name,
        context_model_name=context_model_name,
        dimensions=dimensions,
        precisions=precisions,
        rescore_modes=rescore_modes,
        oversampling=oversampling,
        scalar_quantile=scalar_quantile,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    overrides = _DenseOverrides(
        model_name=cfg.model_name,
        context_model_name=context_model_name,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        token_counter=token_counter,
    )
    dense_artifacts, _ = _guard_and_load_dense_stage(
        registry,
        loaded_slice,
        "v3c",
        cfg.dense_stage,
        overrides,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
    )

    chunk_sparse: list[SparseVectorData] | None = None
    query_sparse: list[SparseVectorData] | None = None
    sparse_idf = False
    sparse_stats: SparseEmbeddingStats | None = None
    sparse_encode_s = 0.0
    if cfg.sparse_spec is not None:
        (
            chunk_sparse,
            query_sparse,
            sparse_idf,
            sparse_stats,
            sparse_encode_s,
        ) = _encode_sparse_for_v3c(registry, loaded_slice, cfg.sparse_spec, sparse_encoder)

    # Match V2 candidate limit in standalone mode and V3a/V3b pool=50 in hybrid mode.
    default_pool = registry.initial_candidate_limit(
        loaded_slice.slice_id,
        loaded_slice.relevance_unit,
        stage_id="v3c" if cfg.sparse_encoder_name is not None else None,
    )
    pool_size = candidate_pool_size if candidate_pool_size is not None else default_pool
    suffix_parts = list(cfg.suffix_parts)
    if candidate_pool_size is not None and candidate_pool_size != default_pool:
        suffix_parts.append(f"pool{candidate_pool_size}")

    retrieval_mode: RetrievalMode = (
        cfg.fusion_config.strategy if cfg.fusion_config is not None else "dense"
    )
    baseline_idx = next(
        (i for i, c in enumerate(cfg.configs) if c.precision == "float32"),
        0,
    )
    raw_results = _run_v3c_sweep(
        registry,
        loaded_slice,
        dense_artifacts,
        cfg,
        baseline_idx=baseline_idx,
        pool_size=pool_size,
        chunk_sparse=chunk_sparse,
        query_sparse=query_sparse,
        sparse_idf=sparse_idf,
    )

    base = raw_results[baseline_idx]
    sweep_evals: list[CompressionEvaluation] = []
    for idx, row in enumerate(raw_results):
        savings = (
            base.storage.index_bytes / row.storage.index_bytes
            if row.storage.index_bytes > 0
            else 1.0
        )
        ndcg_ret = (
            (100.0 * row.metrics.ndcg_at_10 / base.metrics.ndcg_at_10)
            if base.metrics.ndcg_at_10 > 0.0
            else 0.0
        )
        r10_ret = (
            (100.0 * row.metrics.recall_at_10 / base.metrics.recall_at_10)
            if base.metrics.recall_at_10 > 0.0
            else 0.0
        )
        label = row.config.format_label()
        if cfg.sparse_encoder_name is not None and cfg.fusion_config is not None:
            label = f"{label} + {cfg.sparse_encoder_name} ({cfg.fusion_config.strategy})"
        sweep_evals.append(
            CompressionEvaluation(
                config=row.config,
                label=label,
                retrieval_mode=retrieval_mode,
                candidate_pool_size=pool_size,
                metrics=row.metrics,
                latency=row.latency,
                storage=row.storage,
                index_memory_mb=row.storage.index_memory_mb,
                memory_savings_ratio=savings,
                ndcg_retention_pct=ndcg_ret,
                recall_10_retention_pct=r10_ret,
                indexing_latency_s=row.indexing_latency_s,
                sparse_encoder=cfg.sparse_encoder_name,
                fusion_config=cfg.fusion_config,
                lift_vs_baseline=(
                    None
                    if idx == baseline_idx
                    else _metric_lift(base.config.config_id(), row.metrics, base.metrics)
                ),
                per_query=row.per_query,
            )
        )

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
    total_idx_s = sum(entry.indexing_latency_s for entry in sweep_evals)
    ingestion = IngestionStats(
        context_latency_s=dense_artifacts.context_latency_s,
        embedding_latency_s=dense_artifacts.embedding_latency_s + sparse_encode_s,
        indexing_latency_s=total_idx_s,
        total_latency_s=(
            dense_artifacts.context_latency_s
            + dense_artifacts.embedding_latency_s
            + sparse_encode_s
            + total_idx_s
        ),
        estimated_cost_usd=ctx_est_cost + dense_artifacts.chunk_embed_estimated_cost_usd,
        actual_run_cost_usd=ctx_act_cost + dense_artifacts.chunk_embed_actual_cost_usd,
    )
    lift_vs_v0 = (
        _compute_baseline_lift(
            registry,
            loaded_slice.slice_id,
            dense_artifacts.embed_spec,
            base.metrics,
            require_same_embedding_model=False,
            target_dimensions=base.config.dimensions,
        )
        if base.config.precision == "float32"
        else None
    )

    result = RunResult(
        stage="v3c",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense_artifacts.embed_spec.model_id,
        dimensions=base.config.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=len(loaded_slice.queries),
        top_k=registry.defaults.top_k,
        metrics=base.metrics,
        latency=base.latency,
        index_memory_mb=base.storage.index_memory_mb,
        embedding_stats=dense_artifacts.embedding_stats,
        estimated_api_cost_usd=dense_artifacts.embedding_stats.estimated_cost_usd + ctx_est_cost,
        actual_run_cost_usd=dense_artifacts.embedding_stats.actual_run_cost_usd + ctx_act_cost,
        timestamp_utc=datetime.now(UTC).isoformat(),
        context_model=dense_artifacts.context_model,
        context_stats=dense_artifacts.context_stats,
        ingestion=ingestion,
        lift_vs_baseline=lift_vs_v0,
        dense_stage=cfg.dense_stage,
        sparse_encoder=cfg.sparse_encoder_name,
        sparse_stats=sparse_stats,
        retrieval_mode=retrieval_mode,
        fusion_config=cfg.fusion_config,
        candidate_pool_size=pool_size,
        compression_config=base.config,
        compression_sweeps=sweep_evals,
        per_query=base.per_query,
    )
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path

RerankStageId = Literal["v4a", "v4b", "v4c"]


@dataclass(frozen=True)
class _RerankStageRule:
    default_reranker: str
    expected_provider: RerankerProvider
    default_depths: tuple[int, ...]


_RERANK_STAGE_RULES: dict[RerankStageId, _RerankStageRule] = {
    "v4a": _RerankStageRule(
        default_reranker="rerank-3",
        expected_provider="voyage",
        default_depths=(20, 50),
    ),
    "v4b": _RerankStageRule(
        default_reranker="gpt-6-luna",
        expected_provider="openai",
        default_depths=(20, 50),
    ),
    "v4c": _RerankStageRule(
        default_reranker="qwen3-reranker-0.6b",
        expected_provider="open_weight",
        default_depths=(20, 50, 100),
    ),
}


@dataclass(frozen=True)
class _ResolvedRerankConfig:
    stage_id: RerankStageId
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


def validate_rerank_stage_options(
    registry: RegistryConfig,
    stage_id: RerankStageId,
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
) -> _ResolvedRerankConfig:
    rule = _RERANK_STAGE_RULES[stage_id]
    stage_spec = registry.get_stage(stage_id)
    common = _resolve_common_hybrid_fields(
        registry,
        stage_id,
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

    default_reranker = stage_spec.reranker_model or rule.default_reranker
    resolved_reranker_name = reranker_name or default_reranker
    reranker_spec = registry.get_reranker(resolved_reranker_name)
    if reranker_spec.provider != rule.expected_provider:
        raise ValueError(
            f"Stage {stage_id.upper()} requires a '{rule.expected_provider}' reranker, "
            f"got '{resolved_reranker_name}' (provider='{reranker_spec.provider}')."
        )

    top_k = registry.defaults.top_k
    default_depths = tuple(sorted(stage_spec.rerank_pool_depths or rule.default_depths))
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

    return _ResolvedRerankConfig(
        stage_id=stage_id,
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
) -> _ResolvedRerankConfig:
    return validate_rerank_stage_options(
        registry,
        "v4a",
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


def validate_v4b_options(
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
) -> _ResolvedRerankConfig:
    return validate_rerank_stage_options(
        registry,
        "v4b",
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


def _validate_rerank_depths_limit(depths: Sequence[int], reranker_spec: RerankerSpec) -> None:
    if depths and max(depths) > reranker_spec.max_documents:
        raise ValueError(
            f"Max rerank pool depth ({max(depths)}) exceeds "
            f"{reranker_spec.model_id} max_documents ({reranker_spec.max_documents})"
        )


def _validate_reranker_provider(stage_id: RerankStageId, reranker_spec: RerankerSpec) -> None:
    expected = _RERANK_STAGE_RULES[stage_id].expected_provider
    if reranker_spec.provider != expected:
        raise ValueError(
            f"Stage {stage_id.upper()} requires a '{expected}' reranker, "
            f"got '{reranker_spec.model_id}' (provider='{reranker_spec.provider}')."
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


def _resolve_rerank_first_stage_pool(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    cfg: _ResolvedRerankConfig,
) -> tuple[int, int]:
    default_pool = max(
        registry.initial_candidate_limit(
            loaded_slice.slice_id,
            loaded_slice.relevance_unit,
            stage_id=cfg.stage_id,
        ),
        max(cfg.pool_depths),
    )
    resolved = cfg.candidate_pool_size if cfg.candidate_pool_size is not None else default_pool
    return resolved, default_pool


def _resolve_stage_slice_id(
    registry: RegistryConfig,
    stage_id: str,
    slice_id: str | None,
) -> str:
    if slice_id is not None:
        return slice_id
    return registry.get_stage(stage_id).default_slice or registry.defaults.slice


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


def _estimate_resolved_rerank_cost(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    cfg: _ResolvedRerankConfig,
    *,
    reranker_spec: RerankerSpec,
    sparse_spec: SparseEncoderSpec,
    overrides: _DenseOverrides,
    sparse_encoder: LearnedSparseEncoder | None = None,
) -> StageV4CostEstimate:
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
        avg_chunk_tok = (
            round(sum(counter(chunk.content) for chunk in chunks) / len(chunks)) if chunks else 0
        )
        for depth in cfg.pool_depths:
            effective_n = min(depth, len(chunks))
            uncached_in = 0
            uncached_out = 0
            misses = 0
            for query in loaded_slice.queries:
                if effective_n == 0:
                    continue
                misses += 1
                req_in, req_out = estimate_cold_rerank_request_tokens(
                    query.text,
                    effective_n,
                    avg_chunk_tok,
                    reranker_spec,
                    counter,
                )
                if req_in > reranker_spec.max_tokens_per_request:
                    raise ValueError(
                        f"Projected rerank request ({req_in:,} tokens) exceeds "
                        f"{reranker_spec.model_id} max_tokens_per_request "
                        f"({reranker_spec.max_tokens_per_request:,})"
                    )
                uncached_in += req_in
                uncached_out += req_out
            depth_cost = reranker_spec.calculate_cost_usd(
                total_tokens=uncached_in + uncached_out,
                input_tokens=uncached_in,
                output_tokens=uncached_out,
            )
            depth_estimates.append(
                RerankDepthCostEstimate(
                    candidate_pool_size=depth,
                    cache_hits=0,
                    cache_misses=misses,
                    uncached_tokens=uncached_in + uncached_out,
                    uncached_input_tokens=uncached_in,
                    uncached_output_tokens=uncached_out,
                    projected_cost_usd=depth_cost,
                    projected_per_query_cost_usd=depth_cost / query_count if query_count else 0.0,
                )
            )
        rerank_cost = sum(d.projected_cost_usd for d in depth_estimates)
        return StageV4CostEstimate(
            stage=cfg.stage_id,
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
    first_stage_pool, _ = _resolve_rerank_first_stage_pool(registry, loaded_slice, cfg)
    pools = _build_hybrid_candidate_pools(
        registry,
        loaded_slice,
        dense_artifacts,
        sparse_spec,
        cfg.primary_fusion,
        first_stage_pool,
        storage_dir=None,
        collection_name=f"{cfg.stage_id}_dry_run_hybrid",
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
            uncached_in = 0
            uncached_out = 0
            full_cost = 0.0
            for q_text, doc_texts in requests:
                if not doc_texts:
                    continue
                entry = next(entry_iter)
                if entry is not None:
                    hits += 1
                    full_cost += reranker_spec.calculate_cost_usd(
                        total_tokens=entry.total_tokens,
                        input_tokens=entry.input_tokens,
                        cached_input_tokens=entry.cached_input_tokens,
                        output_tokens=entry.output_tokens,
                    )
                    continue

                est_in, est_out = estimate_rerank_request_tokens(
                    q_text,
                    doc_texts,
                    reranker_spec,
                    counter,
                )
                if est_in > reranker_spec.max_tokens_per_request:
                    raise ValueError(
                        f"Projected rerank request ({est_in:,} tokens) exceeds "
                        f"{reranker_spec.model_id} max_tokens_per_request "
                        f"({reranker_spec.max_tokens_per_request:,})"
                    )
                full_cost += reranker_spec.calculate_cost_usd(
                    total_tokens=est_in + est_out,
                    input_tokens=est_in,
                    output_tokens=est_out,
                )
                key = cache.make_key(
                    RERANK_NAMESPACE,
                    rerank_cache_payload(reranker_spec, q_text, doc_texts),
                )
                if key in seen_miss_keys:
                    hits += 1
                else:
                    seen_miss_keys.add(key)
                    misses += 1
                    uncached_in += est_in
                    uncached_out += est_out

            proj_cost = reranker_spec.calculate_cost_usd(
                total_tokens=uncached_in + uncached_out,
                input_tokens=uncached_in,
                output_tokens=uncached_out,
            )
            depth_estimates.append(
                RerankDepthCostEstimate(
                    candidate_pool_size=depth,
                    cache_hits=hits,
                    cache_misses=misses,
                    uncached_tokens=uncached_in + uncached_out,
                    uncached_input_tokens=uncached_in,
                    uncached_output_tokens=uncached_out,
                    projected_cost_usd=proj_cost,
                    projected_per_query_cost_usd=full_cost / query_count if query_count else 0.0,
                )
            )

    rerank_cost = sum(d.projected_cost_usd for d in depth_estimates)
    return StageV4CostEstimate(
        stage=cfg.stage_id,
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


def estimate_rerank_stage_cost(
    registry: RegistryConfig,
    stage_id: RerankStageId,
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
) -> StageV4CostEstimate:
    cfg = validate_rerank_stage_options(
        registry,
        stage_id,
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
    resolved_slice = _resolve_stage_slice_id(registry, stage_id, slice_id)
    loaded_slice = _load_slice(
        registry,
        slice_id=resolved_slice,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    active_reranker_spec = reranker.model_spec if reranker is not None else cfg.reranker_spec
    _validate_reranker_provider(stage_id, active_reranker_spec)
    _validate_rerank_depths_limit(cfg.pool_depths, active_reranker_spec)
    active_sparse_spec = (
        sparse_encoder.encoder_spec if sparse_encoder is not None else cfg.sparse_spec
    )
    return _estimate_resolved_rerank_cost(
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
) -> StageV4CostEstimate:
    return estimate_rerank_stage_cost(
        registry,
        "v4a",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        token_counter=token_counter,
        auto_download=auto_download,
    )


def estimate_stage_v4b_cost(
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
) -> StageV4CostEstimate:
    return estimate_rerank_stage_cost(
        registry,
        "v4b",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        token_counter=token_counter,
        auto_download=auto_download,
    )


def _run_rerank_stage(
    registry: RegistryConfig,
    stage_id: RerankStageId,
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
    confirm_fn: Callable[[StageV4CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    cfg = validate_rerank_stage_options(
        registry,
        stage_id,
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
    resolved_slice = _resolve_stage_slice_id(registry, stage_id, slice_id)
    loaded_slice = _load_slice(
        registry,
        slice_id=resolved_slice,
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
    _validate_reranker_provider(stage_id, active_reranker_spec)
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
        estimate = _estimate_resolved_rerank_cost(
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
                f"Stage {stage_id.upper()} paid run aborted for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )

    dense_artifacts, model_suffix = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        cfg.dense_stage,
        overrides,
    )
    first_stage_pool, default_first_stage_pool = _resolve_rerank_first_stage_pool(
        registry,
        loaded_slice,
        cfg,
    )
    if candidate_pool_size is not None and candidate_pool_size != default_first_stage_pool:
        suffix_parts.append(f"pool{candidate_pool_size}")
    suffix_parts.extend(model_suffix)

    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    hybrid_col = _hybrid_collection_name(
        stage_id,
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
            for q_eval, response in zip(depth_per_query, responses, strict=True):
                if response.reasoning_summary is not None:
                    q_eval.reasoning_summary = response.reasoning_summary
                if response.rationales:
                    q_eval.top_rationales = list(response.rationales[:top_k])
                q_eval.rerank_diagnostics = response.diagnostics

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
        stage=stage_id,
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
    if stage_id == "v4c":
        result = attach_offload_info(
            result,
            cache_dir / "artifact_cache.sqlite3",
            active_reranker_spec,
            {
                depth: [
                    (query.text, [chunk_by_id[hit.chunk_id].content for hit in pool[:depth]])
                    for query, pool in zip(
                        loaded_slice.queries, pools.pools_per_query, strict=True
                    )
                ]
                for depth in cfg.pool_depths
            },
        )
        if result.rerank_offload is not None and result.rerank_offload.score_device == "cuda":
            suffix_parts.append("gpu")
    target_path = _write_run_result(
        registry,
        result,
        output_path=output_path,
        suffix_parts=suffix_parts,
    )
    return result, target_path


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
    confirm_fn: Callable[[StageV4CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    return _run_rerank_stage(
        registry,
        "v4a",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        token_counter=token_counter,
        auto_download=auto_download,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
        output_path=output_path,
    )


def run_stage_v4b(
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
    confirm_fn: Callable[[StageV4CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    return _run_rerank_stage(
        registry,
        "v4b",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        token_counter=token_counter,
        auto_download=auto_download,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
        output_path=output_path,
    )


def run_stage_v4c(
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
    confirm_fn: Callable[[StageV4CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    return _run_rerank_stage(
        registry,
        "v4c",
        slice_id=slice_id,
        dense_stage=dense_stage,
        sparse_encoder_name=sparse_encoder_name,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
        reranker_name=reranker_name,
        rerank_pool_depths=rerank_pool_depths,
        model_name=model_name,
        context_model_name=context_model_name,
        benchmark_slice=benchmark_slice,
        embedder=embedder,
        contextualized_embedder=contextualized_embedder,
        context_generator=context_generator,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        token_counter=token_counter,
        auto_download=auto_download,
        auto_approve=auto_approve,
        confirm_fn=confirm_fn,
        output_path=output_path,
    )
