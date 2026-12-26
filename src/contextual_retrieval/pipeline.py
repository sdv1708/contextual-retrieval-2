from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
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
    IngestionStats,
    LatencyMetrics,
    MetricLift,
    QueryEvaluation,
    QueryRanking,
    RelevanceUnitType,
    RetrievalMetrics,
    RetrievedChunk,
    RunResult,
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
from contextual_retrieval.index import QdrantLocalIndex, measure_collection_memory_mb
from contextual_retrieval.registry import LLMModelSpec, ModelSpec, RegistryConfig
from contextual_retrieval.slices import load_benchmark_slice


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


def _search_dense_candidates(
    index: QdrantLocalIndex,
    collection_name: str,
    query_vec: Sequence[float],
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
        return index.search_dense(collection_name, query_vec, limit=limit)

    # Expand pre-deduplication candidate fetch until at least top_k unique parent Documents appear.
    required_docs = min(top_k, indexed_documents)
    while True:
        hits = index.search_dense(collection_name, query_vec, limit=limit)
        distinct_docs = {hit.doc_id for hit in hits}
        if len(distinct_docs) >= required_docs or len(hits) < limit or limit >= total_chunks:
            return hits
        limit = min(limit * 2, total_chunks)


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
    queries = loaded_slice.queries
    indexed_documents = len({chunk.doc_id for chunk in chunks})
    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)

    rankings: list[QueryRanking] = []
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

        for query, query_vec in zip(queries, query_vectors, strict=True):
            t0 = time.perf_counter()
            hits = _search_dense_candidates(
                index,
                collection_name,
                query_vec,
                relevance_unit=loaded_slice.relevance_unit,
                top_k=top_k,
                initial_limit=initial_limit,
                total_chunks=len(chunks),
                indexed_documents=indexed_documents,
            )
            if loaded_slice.relevance_unit == "document":
                retrieved_units = project_to_relevance_units(hits, "document", top_k=top_k)
            else:
                retrieved_units = tuple(hit.chunk_id for hit in hits[:top_k])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rankings.append(
                QueryRanking(
                    query_id=query.query_id,
                    retrieved_relevance_units=retrieved_units,
                    golden_relevance_units=query.golden_relevance_units,
                    latency_ms=latency_ms,
                )
            )

    # Measure on-disk collection storage after closing local Qdrant so SQLite flushes cleanly.
    index_memory_mb = measure_collection_memory_mb(qdrant_dir, collection_name)
    metrics, latency, per_query = evaluate_rankings(rankings, record_top_k=top_k)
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
        return MetricLift(
            baseline_stage=baseline.stage,
            ndcg_at_10_delta=current_metrics.ndcg_at_10 - baseline.metrics.ndcg_at_10,
            recall_at_5_delta=current_metrics.recall_at_5 - baseline.metrics.recall_at_5,
            recall_at_10_delta=current_metrics.recall_at_10 - baseline.metrics.recall_at_10,
            mrr_at_10_delta=current_metrics.mrr_at_10 - baseline.metrics.mrr_at_10,
        )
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
    model_spec, suffix_parts = _resolve_embed_spec(
        registry,
        "v0",
        model_name=model_name,
        embedder=embedder,
    )
    loaded_slice = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    chunks = loaded_slice.corpus.chunks
    queries = loaded_slice.queries

    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    active_embedder = embedder or create_dense_embedder(model_spec)

    with ArtifactCache(cache_path) as cache:
        cached = CachedDenseEmbedder(active_embedder, cache)
        chunk_vectors, chunk_stats = cached.embed_texts(
            [chunk.content for chunk in chunks],
            input_type="document",
        )
        query_vectors, query_stats = cached.embed_texts(
            [query.text for query in queries],
            input_type="query",
        )

    embedding_stats = chunk_stats.combine(query_stats)
    collection_name = _sanitize_identifier(
        f"v0_{loaded_slice.slice_id}_{model_spec.model_id}_{model_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, _ = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        model_spec.dimensions,
        chunk_vectors,
        query_vectors,
    )

    result = RunResult(
        stage="v0",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=model_spec.model_id,
        dimensions=model_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(chunks),
        query_count=len(queries),
        top_k=registry.defaults.top_k,
        metrics=metrics,
        latency=latency,
        index_memory_mb=index_memory_mb,
        embedding_stats=embedding_stats,
        estimated_api_cost_usd=embedding_stats.estimated_cost_usd,
        actual_run_cost_usd=embedding_stats.actual_run_cost_usd,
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

    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    active_embedder = embedder or create_dense_embedder(embed_spec)
    active_ctx_gen = context_generator or create_context_generator(llm_spec)
    queries = loaded_slice.queries

    with ArtifactCache(cache_path) as cache:
        t_ctx = time.perf_counter()
        contextualized_texts, context_stats = CachedContextGenerator(
            active_ctx_gen,
            cache,
        ).contextualize_corpus(loaded_slice.corpus)
        context_latency_s = time.perf_counter() - t_ctx

        cached_embedder = CachedDenseEmbedder(active_embedder, cache)
        t_emb = time.perf_counter()
        chunk_vectors, chunk_stats = cached_embedder.embed_texts(
            contextualized_texts,
            input_type="document",
        )
        embedding_latency_s = time.perf_counter() - t_emb

        query_vectors, query_stats = cached_embedder.embed_texts(
            [query.text for query in queries],
            input_type="query",
        )

    embedding_stats = chunk_stats.combine(query_stats)
    collection_name = _sanitize_identifier(
        f"v1_{loaded_slice.slice_id}_{llm_spec.model_id}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, indexing_latency_s = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        embed_spec.dimensions,
        chunk_vectors,
        query_vectors,
    )

    ingestion = IngestionStats(
        context_latency_s=context_latency_s,
        embedding_latency_s=embedding_latency_s,
        indexing_latency_s=indexing_latency_s,
        total_latency_s=context_latency_s + embedding_latency_s + indexing_latency_s,
        estimated_cost_usd=context_stats.estimated_cost_usd + chunk_stats.estimated_cost_usd,
        actual_run_cost_usd=context_stats.actual_run_cost_usd + chunk_stats.actual_run_cost_usd,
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
        query_count=len(queries),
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

    active_embedder = embedder or create_contextualized_embedder(embed_spec)
    queries = loaded_slice.queries

    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_embedder = CachedContextualizedEmbedder(active_embedder, cache)
        t_emb = time.perf_counter()
        chunk_vectors, chunk_stats = cached_embedder.embed_corpus(loaded_slice.corpus, counter)
        embedding_latency_s = time.perf_counter() - t_emb

        query_vectors, query_stats = cached_embedder.embed_queries(
            [query.text for query in queries],
            token_counter=counter,
        )

    embedding_stats = chunk_stats.combine(query_stats)
    collection_name = _sanitize_identifier(
        f"v2_{loaded_slice.slice_id}_{embed_spec.model_id}_{embed_spec.dimensions}"
    )
    metrics, latency, per_query, index_memory_mb, indexing_latency_s = _index_and_evaluate_dense(
        registry,
        loaded_slice,
        collection_name,
        embed_spec.dimensions,
        chunk_vectors,
        query_vectors,
    )

    ingestion = IngestionStats(
        context_latency_s=0.0,
        embedding_latency_s=embedding_latency_s,
        indexing_latency_s=indexing_latency_s,
        total_latency_s=embedding_latency_s + indexing_latency_s,
        estimated_cost_usd=chunk_stats.estimated_cost_usd,
        actual_run_cost_usd=chunk_stats.actual_run_cost_usd,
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
        query_count=len(queries),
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
