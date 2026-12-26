from __future__ import annotations

import re
import time
from datetime import UTC, datetime
from pathlib import Path

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    BenchmarkSlice,
    QueryRanking,
    RelevanceUnitType,
    RetrievedChunk,
    RunResult,
)
from contextual_retrieval.embeddings import (
    CachedDenseEmbedder,
    DenseEmbedder,
    create_dense_embedder,
)
from contextual_retrieval.evaluation import evaluate_rankings, project_to_relevance_units
from contextual_retrieval.index import QdrantLocalIndex, measure_collection_memory_mb
from contextual_retrieval.registry import RegistryConfig
from contextual_retrieval.slices import load_benchmark_slice


def _sanitize_identifier(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")


def _initial_candidate_limit(
    registry: RegistryConfig,
    slice_id: str,
    relevance_unit: RelevanceUnitType,
    top_k: int,
) -> int:
    slice_spec = registry.slices.get(slice_id)
    if slice_spec is not None and slice_spec.candidate_pool_size is not None:
        return max(top_k, slice_spec.candidate_pool_size)
    if relevance_unit == "document":
        return max(top_k * 5, registry.defaults.candidate_pool_size)
    return max(top_k, registry.defaults.candidate_pool_size)


def _search_dense_candidates(
    index: QdrantLocalIndex,
    collection_name: str,
    query_vec: list[float],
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
    target_docs = min(top_k, indexed_documents)
    while True:
        hits = index.search_dense(collection_name, query_vec, limit=limit)
        distinct_docs = {hit.doc_id for hit in hits}
        if len(distinct_docs) >= target_docs or len(hits) < limit or limit >= total_chunks:
            return hits
        limit = min(limit * 2, total_chunks)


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
    resolved_slice_id = (
        benchmark_slice.slice_id if benchmark_slice else (slice_id or registry.defaults.slice)
    )
    stage_spec = registry.get_stage("v0")
    selected_model_key = model_name or stage_spec.embedding_model
    model_spec = (
        embedder.model_spec if embedder is not None else registry.get_model(selected_model_key)
    )
    top_k = registry.defaults.top_k

    loaded_slice = benchmark_slice or load_benchmark_slice(
        registry,
        resolved_slice_id,
        auto_download=auto_download,
    )
    initial_limit = _initial_candidate_limit(
        registry,
        loaded_slice.slice_id,
        loaded_slice.relevance_unit,
        top_k,
    )

    chunks = loaded_slice.corpus.chunks
    queries = loaded_slice.queries
    indexed_documents = len({chunk.doc_id for chunk in chunks})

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

    qdrant_dir = registry.resolve_path(registry.paths.qdrant_dir)
    collection_name = _sanitize_identifier(
        f"v0_{loaded_slice.slice_id}_{model_spec.model_id}_{model_spec.dimensions}"
    )

    rankings: list[QueryRanking] = []
    with QdrantLocalIndex(qdrant_dir) as index:
        index.recreate_collection(
            collection_name,
            model_spec.dimensions,
            distance=registry.index.distance,
        )
        index.index_chunks(
            collection_name,
            chunks,
            chunk_vectors,
            batch_size=registry.index.upsert_batch_size,
        )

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
            retrieved_units = project_to_relevance_units(
                hits,
                loaded_slice.relevance_unit,
                top_k=top_k,
            )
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
        top_k=top_k,
        metrics=metrics,
        latency=latency,
        index_memory_mb=index_memory_mb,
        embedding_stats=embedding_stats,
        estimated_api_cost_usd=embedding_stats.estimated_cost_usd,
        actual_run_cost_usd=embedding_stats.actual_run_cost_usd,
        timestamp_utc=datetime.now(UTC).isoformat(),
        per_query=per_query,
    )

    results_dir = registry.resolve_path(registry.paths.results_dir)
    if output_path is not None:
        target_path = output_path
    elif model_name and model_name != stage_spec.embedding_model:
        target_path = (
            results_dir / f"v0_{loaded_slice.slice_id}_{_sanitize_identifier(model_name)}.json"
        )
    else:
        target_path = results_dir / f"v0_{loaded_slice.slice_id}.json"

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result, target_path
