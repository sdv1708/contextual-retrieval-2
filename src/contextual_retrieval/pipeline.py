from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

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
    RetrievalMetrics,
    RetrievedChunk,
    RunResult,
    SparseVectorData,
    StageV1CostEstimate,
    StageV2CostEstimate,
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
from contextual_retrieval.evaluation import evaluate_rankings, project_to_relevance_units
from contextual_retrieval.fusion import fuse_candidates
from contextual_retrieval.index import QdrantLocalIndex, measure_collection_memory_mb
from contextual_retrieval.registry import (
    LLMModelSpec,
    ModelSpec,
    RegistryConfig,
    SparseEncoderSpec,
)
from contextual_retrieval.slices import load_benchmark_slice
from contextual_retrieval.sparse import BM25SSparseEncoder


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


@dataclass(frozen=True)
class _ResolvedV3aConfig:
    dense_stage: DenseStage
    sparse_encoder_name: str
    sparse_spec: SparseEncoderSpec
    rrf_config: FusionConfig
    linear_config: FusionConfig
    primary_fusion: FusionConfig
    suffix_parts: list[str]


def validate_stage_v3a_options(
    registry: RegistryConfig,
    *,
    dense_stage: str | None = None,
    fusion_strategy: FusionStrategy | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    candidate_pool_size: int | None = None,
    context_model_name: str | None = None,
) -> _ResolvedV3aConfig:
    stage_spec = registry.get_stage("v3a")
    resolved_dense_stage = _parse_dense_stage(dense_stage or stage_spec.dense_stage or "v2")
    if context_model_name is not None and resolved_dense_stage != "v1":
        raise ValueError("--context-model is only supported when dense_stage is 'v1'.")

    sparse_name = stage_spec.sparse_encoder or "bm25s"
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
    default_dense = stage_spec.dense_stage or "v2"
    if resolved_dense_stage != default_dense:
        suffix_parts.append(resolved_dense_stage)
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

    return _ResolvedV3aConfig(
        dense_stage=resolved_dense_stage,
        sparse_encoder_name=sparse_name,
        sparse_spec=sparse_spec,
        rrf_config=rrf_config,
        linear_config=linear_config,
        primary_fusion=primary_fusion,
        suffix_parts=suffix_parts,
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
    cfg = validate_stage_v3a_options(
        registry,
        dense_stage=dense_stage,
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


def _index_and_evaluate_v3a_modes(
    registry: RegistryConfig,
    loaded_slice: BenchmarkSlice,
    dense_artifacts: _DenseStageArtifacts,
    chunk_sparse: Sequence[SparseVectorData],
    query_sparse: Sequence[SparseVectorData],
    cfg: _ResolvedV3aConfig,
    pool_size: int,
) -> list[ModeEvaluation]:
    top_k = registry.defaults.top_k
    chunks = loaded_slice.corpus.chunks
    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    embed_spec = dense_artifacts.embed_spec

    dense_tag = _sanitize_identifier(
        f"{dense_artifacts.dense_stage}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    if dense_artifacts.context_model:
        dense_tag = _sanitize_identifier(f"{dense_tag}_{dense_artifacts.context_model}")
    slice_tag = _sanitize_identifier(loaded_slice.slice_id)
    sparse_tag = _sanitize_identifier(cfg.sparse_encoder_name)
    hybrid_col = f"v3a_{slice_tag}_{dense_tag}_{sparse_tag}_hybrid"

    with QdrantLocalIndex(qdrant_dir) as index:
        t_hybrid_idx = time.perf_counter()
        index.recreate_collection(
            hybrid_col,
            embed_spec.dimensions,
            distance=registry.index.distance,
            enable_sparse=True,
        )
        index.index_chunks(
            hybrid_col,
            chunks,
            dense_artifacts.chunk_vectors,
            sparse_vectors=chunk_sparse,
            batch_size=registry.index.upsert_batch_size,
        )
        hybrid_idx_s = time.perf_counter() - t_hybrid_idx

        dense_metrics, dense_latency, dense_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: index.search_dense(
                hybrid_col,
                dense_artifacts.query_vectors[q_idx],
                limit=limit,
            ),
        )
        sparse_metrics, sparse_latency, sparse_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: index.search_sparse(
                hybrid_col,
                query_sparse[q_idx],
                limit=limit,
            ),
        )

        def _hybrid_search(q_idx: int, limit: int, fusion: FusionConfig) -> list[RetrievedChunk]:
            dense_hits = index.search_dense(
                hybrid_col,
                dense_artifacts.query_vectors[q_idx],
                limit=limit,
            )
            sparse_hits = index.search_sparse(
                hybrid_col,
                query_sparse[q_idx],
                limit=limit,
            )
            # Keep the full fused union so document-level MaxP dedup doesn't lose tail docs.
            return fuse_candidates(dense_hits, sparse_hits, fusion)

        rrf_metrics, rrf_latency, rrf_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: _hybrid_search(q_idx, limit, cfg.rrf_config),
        )
        linear_metrics, linear_latency, linear_per_query = _evaluate_query_loop(
            loaded_slice,
            top_k,
            pool_size,
            lambda q_idx, limit: _hybrid_search(q_idx, limit, cfg.linear_config),
        )

    hybrid_mem_mb = measure_collection_memory_mb(qdrant_dir, hybrid_col)

    prior_dense_col = _prior_dense_collection_name(loaded_slice.slice_id, dense_artifacts)
    if (qdrant_dir / "collection" / prior_dense_col).exists():
        dense_mem_mb = measure_collection_memory_mb(qdrant_dir, prior_dense_col)
        dense_idx_s = 0.0
    else:
        dense_mem_mb, dense_idx_s = _measure_ephemeral_collection_mb(
            registry,
            loaded_slice,
            collection_name="standalone_dense",
            dimensions=embed_spec.dimensions,
            dense_vectors=dense_artifacts.chunk_vectors,
        )

    sparse_mem_mb, sparse_idx_s = _measure_ephemeral_collection_mb(
        registry,
        loaded_slice,
        collection_name="standalone_sparse",
        sparse_vectors=chunk_sparse,
    )

    return [
        ModeEvaluation(
            mode="dense",
            label=f"Pure Dense ({dense_artifacts.dense_stage})",
            candidate_pool_size=pool_size,
            metrics=dense_metrics,
            latency=dense_latency,
            index_memory_mb=dense_mem_mb,
            indexing_latency_s=dense_idx_s,
            per_query=dense_per_query,
        ),
        ModeEvaluation(
            mode="bm25s",
            label="Pure BM25S",
            candidate_pool_size=pool_size,
            metrics=sparse_metrics,
            latency=sparse_latency,
            index_memory_mb=sparse_mem_mb,
            indexing_latency_s=sparse_idx_s,
            lift_vs_dense=_metric_lift("dense", sparse_metrics, dense_metrics),
            per_query=sparse_per_query,
        ),
        ModeEvaluation(
            mode="rrf",
            label=cfg.rrf_config.format_mode_label(),
            candidate_pool_size=pool_size,
            metrics=rrf_metrics,
            latency=rrf_latency,
            index_memory_mb=hybrid_mem_mb,
            indexing_latency_s=hybrid_idx_s,
            fusion_config=cfg.rrf_config,
            lift_vs_dense=_metric_lift("dense", rrf_metrics, dense_metrics),
            per_query=rrf_per_query,
        ),
        ModeEvaluation(
            mode="linear",
            label=cfg.linear_config.format_mode_label(),
            candidate_pool_size=pool_size,
            metrics=linear_metrics,
            latency=linear_latency,
            index_memory_mb=hybrid_mem_mb,
            indexing_latency_s=hybrid_idx_s,
            fusion_config=cfg.linear_config,
            lift_vs_dense=_metric_lift("dense", linear_metrics, dense_metrics),
            per_query=linear_per_query,
        ),
    ]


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
    cfg = validate_stage_v3a_options(
        registry,
        dense_stage=dense_stage,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        candidate_pool_size=candidate_pool_size,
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

    if not auto_approve:
        estimate = _estimate_dense_stage_cost(registry, loaded_slice, cfg.dense_stage, overrides)
        if (
            estimate is not None
            and estimate.has_paid_work
            and (confirm_fn is None or not confirm_fn(estimate))
        ):
            raise IngestionAbortedError(
                f"Stage V3a paid dense ingestion ({cfg.dense_stage}) aborted for slice "
                f"'{loaded_slice.slice_id}' (projected ${estimate.projected_total_cost_usd:.6f})."
            )

    dense_artifacts, model_suffix = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        cfg.dense_stage,
        overrides,
    )

    chunks = loaded_slice.corpus.chunks
    queries = loaded_slice.queries
    top_k = registry.defaults.top_k
    default_pool_size = registry.initial_candidate_limit(
        loaded_slice.slice_id,
        loaded_slice.relevance_unit,
        stage_id="v3a",
    )
    pool_size = candidate_pool_size if candidate_pool_size is not None else default_pool_size
    suffix_parts = list(cfg.suffix_parts)
    if candidate_pool_size is not None and candidate_pool_size != default_pool_size:
        suffix_parts.append(f"pool{candidate_pool_size}")

    t_sparse_fit = time.perf_counter()
    sparse_encoder = BM25SSparseEncoder(cfg.sparse_spec)
    chunk_sparse = sparse_encoder.fit_transform_corpus([chunk.content for chunk in chunks])
    sparse_fit_s = time.perf_counter() - t_sparse_fit
    query_sparse = sparse_encoder.encode_queries([query.text for query in queries])

    mode_evaluations = _index_and_evaluate_v3a_modes(
        registry,
        loaded_slice,
        dense_artifacts,
        chunk_sparse,
        query_sparse,
        cfg,
        pool_size,
    )
    primary_mode = next(
        entry for entry in mode_evaluations if entry.mode == cfg.primary_fusion.strategy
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
    ingestion = IngestionStats(
        context_latency_s=dense_artifacts.context_latency_s,
        embedding_latency_s=dense_artifacts.embedding_latency_s + sparse_fit_s,
        indexing_latency_s=primary_mode.indexing_latency_s,
        total_latency_s=(
            dense_artifacts.context_latency_s
            + dense_artifacts.embedding_latency_s
            + sparse_fit_s
            + primary_mode.indexing_latency_s
        ),
        estimated_cost_usd=ctx_est_cost + dense_artifacts.chunk_embed_estimated_cost_usd,
        actual_run_cost_usd=ctx_act_cost + dense_artifacts.chunk_embed_actual_cost_usd,
    )
    lift_vs_baseline = _compute_baseline_lift(
        registry,
        loaded_slice.slice_id,
        dense_artifacts.embed_spec,
        primary_mode.metrics,
        require_same_embedding_model=False,
    )

    result = RunResult(
        stage="v3a",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense_artifacts.embed_spec.model_id,
        dimensions=dense_artifacts.embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(chunks),
        query_count=len(queries),
        top_k=top_k,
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
        suffix_parts=[*suffix_parts, *model_suffix],
    )
    return result, target_path
