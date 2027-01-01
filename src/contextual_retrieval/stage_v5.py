"""Stage V5 orchestration: V4a first pass, Confidence Gate, one escalation hop, evaluation."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import TokenCounter, make_tiktoken_counter
from contextual_retrieval.domain import (
    ArmScore,
    BenchmarkSlice,
    Chunk,
    ConfidenceSignals,
    EscalationCallStats,
    EscalationReport,
    EscalationTrace,
    GateThresholds,
    ModeEvaluation,
    QueryEvaluation,
    QueryRanking,
    RerankResponse,
    RerankStats,
    RetrievalMode,
    RetrievedChunk,
    RunResult,
    StageV5CostEstimate,
    SubQueryPlan,
    ThresholdPoint,
)
from contextual_retrieval.embeddings import (
    CachedContextualizedEmbedder,
    ContextualizedDenseEmbedder,
    create_contextualized_embedder,
)
from contextual_retrieval.escalation import (
    ESCALATION_PROMPT_VERSION,
    RE_SEARCH_NAMESPACE,
    WEAK_HIT_COUNT,
    CachedSubQueryGenerator,
    SubQueryGenerator,
    build_escalation_messages,
    confidence_signals,
    create_sub_query_generator,
    inspect_sub_query_cache,
    is_confident,
    merge_candidates,
    plan_cost_usd,
)
from contextual_retrieval.escalation_eval import (
    ArmData,
    BoolArray,
    IntArray,
    Subset,
    arm_data,
    compare,
    escalation_mask,
    expected_random_gate,
    hub_check,
    hub_free_ndcg,
    random_gate_control,
    repeated_split_check,
    rescued_regressed,
    resolve_hub,
    route,
    score_arm,
    select_on_dev,
    split_indices,
    summarize_signals,
    sweep_thresholds,
)
from contextual_retrieval.evaluation import (
    compute_latency_metrics,
    evaluate_rankings,
    project_to_relevance_units,
)
from contextual_retrieval.fusion import fuse_candidates
from contextual_retrieval.index import QdrantLocalIndex
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    _build_hybrid_candidate_pools,
    _build_stage_ingestion_stats,
    _compute_baseline_lift,
    _DenseOverrides,
    _DenseStageArtifacts,
    _estimate_resolved_rerank_cost,
    _hybrid_collection_name,
    _HybridCandidatePools,
    _load_dense_stage_artifacts,
    _load_slice,
    _metric_lift,
    _project_hits_for_slice,
    _ResolvedRerankConfig,
    _write_run_result,
    validate_rerank_stage_options,
)
from contextual_retrieval.registry import LLMModelSpec, RegistryConfig, SparseEncoderSpec
from contextual_retrieval.reranker import (
    CachedReranker,
    Reranker,
    capped_pair_tokens,
    create_reranker,
)
from contextual_retrieval.sparse import (
    CachedSparseEncoder,
    LearnedSparseEncoder,
    create_learned_sparse_encoder,
)

GATED_ARM = "gated"
ESCALATE_ALL_ARM = "escalate-all"


@dataclass(frozen=True)
class _ResolvedV5Config:
    base: _ResolvedRerankConfig
    escalation_model_name: str
    llm_spec: LLMModelSpec
    first_stage_pool: int
    merged_pool_size: int
    sub_query_pool_size: int
    top1_grid: tuple[float, ...]
    margin_grid: tuple[float, ...]
    user_gate: GateThresholds | None
    suffix_parts: list[str]

    @property
    def initial_depth(self) -> int:
        return self.base.pool_depths[0]


class _ReSearchResult(BaseModel):
    """Cached outcome of searching the sub-queries of one escalated Query."""

    hits: list[list[tuple[str, str, float]]]
    embed_ms: float
    sparse_ms: float
    search_ms: float
    embed_cost_usd: float

    def to_hits(self) -> list[list[RetrievedChunk]]:
        return [
            [RetrievedChunk(chunk_id=c, doc_id=d, score=s) for c, d, s in hits]
            for hits in self.hits
        ]


@dataclass(frozen=True)
class _EscalatedOutcome:
    plan: SubQueryPlan
    re_search: _ReSearchResult | None
    merged_ids: list[str]
    new_candidates: int
    response: RerankResponse
    final_rerank_ms: float
    cost_usd: float

    @property
    def added_ms(self) -> float:
        search = self.re_search
        search_ms = search.embed_ms + search.sparse_ms + search.search_ms if search else 0.0
        return self.plan.latency_ms + search_ms + self.final_rerank_ms


def validate_v5_options(
    registry: RegistryConfig,
    *,
    escalation_model_name: str | None = None,
    gate_top1: float | None = None,
    gate_margin: float | None = None,
) -> _ResolvedV5Config:
    stage = registry.get_stage("v5")
    if (stage.dense_stage or "v2") != "v2":
        raise ValueError("Stage V5 supports dense_stage 'v2' only")
    depths = stage.rerank_pool_depths or (50, 100)
    first_stage_pool = stage.candidate_pool_size or 100
    merged_pool_size = stage.merged_pool_size or 100
    if merged_pool_size < depths[0]:
        raise ValueError(
            f"merged_pool_size ({merged_pool_size}) must be at least the initial rerank depth "
            f"({depths[0]})"
        )
    base = validate_rerank_stage_options(
        registry,
        "v4a",
        dense_stage="v2",
        sparse_encoder_name=stage.sparse_encoder,
        fusion_strategy=stage.fusion_strategy,
        rrf_k=stage.rrf_k,
        reranker_name=stage.reranker_model,
        rerank_pool_depths=depths,
    )
    if base.sparse_spec.provider != "fastembed":
        raise ValueError("Stage V5 requires a FastEmbed learned sparse encoder")
    if merged_pool_size > base.reranker_spec.max_documents:
        raise ValueError(f"merged_pool_size ({merged_pool_size}) exceeds reranker max_documents")
    # Depths beyond the per-leg limit read further down the same fused list: RRF over two legs
    # returns up to twice the leg limit.
    base = replace(base, candidate_pool_size=first_stage_pool)

    default_model = stage.escalation_model or "gpt-5.2-escalation"
    model_name = escalation_model_name or default_model
    user_gate = (
        GateThresholds(top1=gate_top1 or 0.0, margin=gate_margin or 0.0)
        if gate_top1 is not None or gate_margin is not None
        else None
    )
    suffix = [model_name] if model_name != default_model else []
    if user_gate is not None:
        suffix.append(f"gate_top1_{user_gate.top1:g}_margin_{user_gate.margin:g}")
    elif not stage.gate_top1_grid or not stage.gate_margin_grid:
        raise ValueError("Stage V5 sweep needs gate_top1_grid and gate_margin_grid in the registry")
    return _ResolvedV5Config(
        base=base,
        escalation_model_name=model_name,
        llm_spec=registry.get_llm_model(model_name),
        first_stage_pool=first_stage_pool,
        merged_pool_size=merged_pool_size,
        sub_query_pool_size=stage.sub_query_pool_size or depths[0],
        top1_grid=stage.gate_top1_grid,
        margin_grid=stage.gate_margin_grid,
        user_gate=user_gate,
        suffix_parts=suffix,
    )


def _corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8") + b"\0")
        digest.update(chunk.content.encode("utf-8") + b"\0")
    return digest.hexdigest()


def _re_search(
    registry: RegistryConfig,
    cfg: _ResolvedV5Config,
    loaded_slice: BenchmarkSlice,
    dense: _DenseStageArtifacts,
    plans: dict[int, SubQueryPlan],
    *,
    cache: ArtifactCache,
    collection_name: str,
    sparse_spec: SparseEncoderSpec,
    contextualized_embedder: ContextualizedDenseEmbedder | None,
    sparse_encoder: LearnedSparseEncoder | None,
    token_counter: TokenCounter | None,
    calls: EscalationCallStats,
) -> dict[int, _ReSearchResult]:
    """Hybrid search for every sub-query, with per-Query results and timings cached."""
    fingerprint = _corpus_fingerprint(loaded_slice.corpus.chunks)
    payloads = {
        idx: {
            "sub_queries": list(plan.sub_queries),
            "embedding_model": dense.embed_spec.model_id,
            "dimensions": dense.embed_spec.dimensions,
            "sparse": sparse_spec.model_dump(),
            "fusion": cfg.base.primary_fusion.model_dump(),
            "limit": cfg.sub_query_pool_size,
            "corpus": fingerprint,
        }
        for idx, plan in plans.items()
    }
    indices = list(payloads)
    entries = cache.get_many(RE_SEARCH_NAMESPACE, [payloads[i] for i in indices])
    results = {
        i: _ReSearchResult.model_validate(entry)
        for i, entry in zip(indices, entries, strict=True)
        if entry is not None
    }
    calls.search_cache_hits = len(results)
    missing = [i for i in indices if i not in results]
    if not missing:
        return results

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    counter = token_counter or make_tiktoken_counter(
        dense.embed_spec.tiktoken_encoding, cache_dir=cache_dir
    )
    embedder = CachedContextualizedEmbedder(
        contextualized_embedder or create_contextualized_embedder(dense.embed_spec), cache
    )
    raw_sparse = sparse_encoder or create_learned_sparse_encoder(
        sparse_spec, cache_dir=cache_dir / "fastembed"
    )
    raw_sparse.encode(["warm up"], "query")  # keep the one-off model load out of query latency
    sparse = CachedSparseEncoder(raw_sparse, cache)
    limit = min(cfg.sub_query_pool_size, len(loaded_slice.corpus.chunks))

    with QdrantLocalIndex(registry.resolve_path(registry.paths.qdrant_dir)) as index:
        for i in missing:
            sub_queries = plans[i].sub_queries
            t0 = time.perf_counter()
            dense_vectors, embed_stats = embedder.embed_queries(sub_queries, token_counter=counter)
            t1 = time.perf_counter()
            sparse_vectors, sparse_stats = sparse.encode_texts(sub_queries, "query")
            t2 = time.perf_counter()
            fused = [
                fuse_candidates(
                    index.search_dense(collection_name, dense_vec, limit=limit),
                    index.search_sparse(collection_name, sparse_vec, limit=limit),
                    cfg.base.primary_fusion,
                )
                for dense_vec, sparse_vec in zip(dense_vectors, sparse_vectors, strict=True)
            ]
            t3 = time.perf_counter()
            results[i] = _ReSearchResult(
                hits=[[(h.chunk_id, h.doc_id, h.score) for h in hits] for hits in fused],
                embed_ms=(t1 - t0) * 1000.0,
                sparse_ms=(t2 - t1) * 1000.0,
                search_ms=(t3 - t2) * 1000.0,
                embed_cost_usd=embed_stats.estimated_cost_usd,
            )
            cache.put(RE_SEARCH_NAMESPACE, payloads[i], results[i].model_dump())
            calls.search_executions += 1
            calls.embedding_external_calls += embed_stats.external_calls
            calls.embedding_actual_cost_usd += embed_stats.actual_run_cost_usd
            calls.sparse_inference_batches += sparse_stats.inference_batches
    return results


def run_escalation_hop(
    *,
    query_indices: Sequence[int],
    loaded_slice: BenchmarkSlice,
    initial: Sequence[RerankResponse],
    initial_pools: Sequence[Sequence[str]],
    generator: CachedSubQueryGenerator,
    llm_spec: LLMModelSpec,
    re_search: Callable[[dict[int, SubQueryPlan]], dict[int, _ReSearchResult]],
    reranker: CachedReranker,
    merged_pool_size: int,
    calls: EscalationCallStats,
) -> tuple[dict[int, _EscalatedOutcome], RerankStats]:
    """The single hop: diagnose, re-search, merge, rerank once. There is no loop to re-enter."""
    chunk_by_id = {chunk.chunk_id: chunk for chunk in loaded_slice.corpus.chunks}
    plans_list, fresh = generator.generate_many(
        [
            (
                loaded_slice.queries[i].text,
                [chunk.content for chunk in initial[i].chunks[:WEAK_HIT_COUNT]],
            )
            for i in query_indices
        ]
    )
    calls.llm_external_calls = len(fresh)
    calls.llm_cache_hits = len(query_indices) - len(fresh)
    calls.llm_actual_cost_usd = sum(plan_cost_usd(plan, llm_spec) for plan in fresh)
    plans = dict(zip(query_indices, plans_list, strict=True))
    usable = {i: plan for i, plan in plans.items() if not plan.fallback_used}
    calls.llm_fallbacks = len(plans) - len(usable)
    searched = re_search(usable)

    merged = {
        i: merge_candidates(
            initial_pools[i], searched[i].to_hits(), max_size=merged_pool_size
        )
        for i in usable
    }
    order = list(merged)
    responses, stats = reranker.rerank_many_with_stats(
        [(loaded_slice.queries[i], [chunk_by_id[cid] for cid in merged[i]]) for i in order]
    )
    final = dict(zip(order, responses, strict=True))

    outcomes: dict[int, _EscalatedOutcome] = {}
    for i, plan in plans.items():
        llm_cost = plan_cost_usd(plan, llm_spec)
        if i not in final:
            # Unusable LLM output: keep the first-pass ranking, still paying for the failed call.
            outcomes[i] = _EscalatedOutcome(
                plan, None, list(initial_pools[i]), 0, initial[i], 0.0, llm_cost
            )
            continue
        response = final[i]
        outcomes[i] = _EscalatedOutcome(
            plan=plan,
            re_search=searched[i],
            merged_ids=merged[i],
            new_candidates=len(merged[i]) - len(set(initial_pools[i])),
            response=response,
            final_rerank_ms=response.latency_ms,
            cost_usd=llm_cost
            + searched[i].embed_cost_usd
            + reranker.model_spec.calculate_cost_usd(total_tokens=response.total_tokens),
        )
    return outcomes, stats


@dataclass(frozen=True)
class _Evaluated:
    data: ArmData
    rows: list[QueryEvaluation]


def _evaluate(
    loaded_slice: BenchmarkSlice,
    hits: Sequence[Sequence[RetrievedChunk]],
    latencies: Sequence[float],
    added_cost: Sequence[float],
    top_k: int,
) -> _Evaluated:
    _, _, rows = evaluate_rankings(
        [
            QueryRanking(
                query_id=query.query_id,
                retrieved_relevance_units=_project_hits_for_slice(
                    query_hits, loaded_slice.relevance_unit, top_k
                ),
                golden_relevance_units=query.golden_relevance_units,
                latency_ms=latency,
            )
            for query, query_hits, latency in zip(
                loaded_slice.queries, hits, latencies, strict=True
            )
        ],
        record_top_k=top_k,
    )
    return _Evaluated(arm_data(rows, latencies, added_cost), rows)


def estimate_stage_v5_cost(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    escalation_model_name: str | None = None,
    gate_top1: float | None = None,
    gate_margin: float | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    sparse_encoder: LearnedSparseEncoder | None = None,
    reranker: Reranker | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
) -> StageV5CostEstimate:
    """Project spend. Until the first pass is cached, every Query is assumed to escalate."""
    cfg = validate_v5_options(
        registry,
        escalation_model_name=escalation_model_name,
        gate_top1=gate_top1,
        gate_margin=gate_margin,
    )
    loaded_slice = _load_slice(
        registry, slice_id=slice_id, benchmark_slice=benchmark_slice, auto_download=auto_download
    )
    overrides = _DenseOverrides(
        contextualized_embedder=contextualized_embedder, token_counter=token_counter
    )
    base_cfg = cfg.base
    if cfg.user_gate is not None:
        base_cfg = replace(base_cfg, pool_depths=(cfg.initial_depth,))
    rerank_spec = reranker.model_spec if reranker is not None else cfg.base.reranker_spec
    sparse_spec = sparse_encoder.encoder_spec if sparse_encoder else cfg.base.sparse_spec
    base = _estimate_resolved_rerank_cost(
        registry,
        loaded_slice,
        base_cfg,
        reranker_spec=rerank_spec,
        sparse_spec=sparse_spec,
        overrides=overrides,
        sparse_encoder=sparse_encoder,
    )

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    counter = token_counter or make_tiktoken_counter(
        cfg.llm_spec.tiktoken_encoding, cache_dir=cache_dir
    )
    chunks = loaded_slice.corpus.chunks
    avg_text = sorted(chunks, key=lambda c: len(c.content))[len(chunks) // 2].content
    avg_tok = round(sum(counter(c.content) for c in chunks) / max(1, len(chunks)))
    queries = loaded_slice.queries
    exact = not base.has_paid_work
    hits = 0
    missing: list[tuple[str, list[str]]] = []

    if exact:
        dense, _ = _load_dense_stage_artifacts(registry, loaded_slice, "v2", overrides)
        pools = _first_pools(registry, cfg, loaded_slice, dense, sparse_spec, sparse_encoder, None)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
            # Every entry is cached here, so the reranker client is never called.
            responses, _ = CachedReranker(
                reranker or create_reranker(rerank_spec), cache
            ).rerank_many_with_stats(
                [
                    (q, [by_id[h.chunk_id] for h in pool[: cfg.initial_depth]])
                    for q, pool in zip(queries, pools.pools_per_query, strict=True)
                ]
            )
            requests = [
                (q.text, [c.content for c in resp.chunks[:WEAK_HIT_COUNT]])
                for q, resp in zip(queries, responses, strict=True)
                if cfg.user_gate is None
                or not is_confident(confidence_signals(resp.hits), cfg.user_gate)
            ]
            plans = inspect_sub_query_cache(cache, cfg.llm_spec, requests)
        hits = sum(1 for plan in plans if plan is not None)
        missing = [req for req, plan in zip(requests, plans, strict=True) if plan is None]
        escalations = len(requests)
    else:
        missing = [(q.text, [avg_text] * WEAK_HIT_COUNT) for q in queries]
        escalations = len(queries)

    llm_in = sum(
        counter(str(message.get("content", "")))
        for query_text, texts in missing
        for message in build_escalation_messages(query_text, texts)
    )
    llm_out = len(missing) * cfg.llm_spec.expected_output_tokens
    llm_cost = plan_cost_usd(
        SubQueryPlan(diagnosis="", sub_queries=(), input_tokens=llm_in, output_tokens=llm_out),
        cfg.llm_spec,
    )
    rerank_tokens = sum(
        cfg.merged_pool_size * capped_pair_tokens(counter(query_text), avg_tok, rerank_spec)
        for query_text, _ in missing
    )
    rerank_cost = rerank_spec.calculate_cost_usd(total_tokens=rerank_tokens)
    return StageV5CostEstimate(
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        base=base,
        escalation_model=cfg.escalation_model_name,
        projected_escalations=escalations,
        exact=exact,
        llm_cache_hits=hits,
        llm_cache_misses=len(missing),
        llm_input_tokens=llm_in,
        llm_output_tokens=llm_out,
        projected_llm_cost_usd=llm_cost,
        projected_final_rerank_cost_usd=rerank_cost,
        projected_total_cost_usd=base.projected_total_cost_usd + llm_cost + rerank_cost,
        pending_final_reranks=len(missing),
    )


def _first_pools(
    registry: RegistryConfig,
    cfg: _ResolvedV5Config,
    loaded_slice: BenchmarkSlice,
    dense: _DenseStageArtifacts,
    sparse_spec: SparseEncoderSpec,
    sparse_encoder: LearnedSparseEncoder | None,
    storage: tuple[Path, str] | None,
) -> _HybridCandidatePools:
    return _build_hybrid_candidate_pools(
        registry,
        loaded_slice,
        dense,
        sparse_spec,
        cfg.base.primary_fusion,
        cfg.first_stage_pool,
        storage_dir=storage[0] if storage else None,
        collection_name=storage[1] if storage else "v5_dry_run_hybrid",
        sparse_encoder=sparse_encoder,
    )


def _build_report(
    cfg: _ResolvedV5Config,
    *,
    query_ids: Sequence[str],
    gold: Sequence[Sequence[str]],
    signals: Sequence[ConfidenceSignals],
    base: ArmData,
    escalated: ArmData,
    deep: dict[str, ArmData],
    full_rankings: dict[str, list[list[str]]],
    traces: list[EscalationTrace],
    calls: EscalationCallStats,
    llm_estimated_cost_usd: float,
    hub_unit: str | None,
) -> tuple[EscalationReport, BoolArray]:
    """Choose the operating point (dev half only) and score it against every control arm."""
    dev_idx, test_idx = split_indices(query_ids)
    all_idx: IntArray = np.arange(len(query_ids))
    subsets: list[tuple[Subset, IntArray]] = [("all", all_idx), ("dev", dev_idx)]
    if test_idx.size:
        subsets.append(("test", test_idx))
    base_name = f"v4a@{cfg.initial_depth}"

    points: list[ThresholdPoint] = []
    if cfg.user_gate is None:
        points, masks = sweep_thresholds(
            signals,
            base,
            escalated,
            top1_grid=cfg.top1_grid,
            margin_grid=cfg.margin_grid,
            dev_idx=dev_idx,
            test_idx=test_idx,
        )
        chosen = select_on_dev(base, escalated, masks, dev_idx)
        thresholds, mask = points[chosen].thresholds, masks[chosen]
    else:
        thresholds = cfg.user_gate
        mask = escalation_mask(signals, thresholds)

    gated = route(base, escalated, mask)
    rescued, regressed = rescued_regressed(base, escalated, mask)
    report = EscalationReport(
        escalation_model=cfg.llm_spec.model_id,
        prompt_version=ESCALATION_PROMPT_VERSION,
        initial_rerank_depth=cfg.initial_depth,
        merged_pool_size=cfg.merged_pool_size,
        sub_query_pool_size=cfg.sub_query_pool_size,
        first_stage_pool_size=cfg.first_stage_pool,
        thresholds=thresholds,
        threshold_source="user" if cfg.user_gate is not None else "dev_selected",
        escalation_rate=float(mask.mean()),
        rescued_queries=[query_ids[i] for i in np.flatnonzero(rescued).tolist()],
        regressed_queries=[query_ids[i] for i in np.flatnonzero(regressed).tolist()],
        incremental_cost_per_query_usd=float(gated.added_cost_usd.mean()),
        call_stats=calls,
        llm_estimated_cost_usd=llm_estimated_cost_usd,
        dev_query_ids=[query_ids[i] for i in dev_idx],
        test_query_ids=[query_ids[i] for i in test_idx],
        sweep=points,
        traces=traces,
    )

    hub, hub_queries = resolve_hub(gold, hub_unit)
    gated_rankings = [
        full_rankings[ESCALATE_ALL_ARM][i] if mask[i] else full_rankings[base_name][i]
        for i in range(len(query_ids))
    ]
    rankings = {**full_rankings, GATED_ARM: gated_rankings}
    if cfg.user_gate is not None:
        rankings.pop(ESCALATE_ALL_ARM)
    for arm, arm_rankings in rankings.items():
        for subset, idx in subsets:
            report.hub_checks.append(
                hub_check(arm, arm_rankings, gold, hub, hub_queries, subset, idx)
            )

    gated_free, kept = hub_free_ndcg(gated_rankings, gold, hub)
    for arm, arm_rankings in rankings.items():
        if arm == GATED_ARM or not kept.size:
            continue
        arm_free, _ = hub_free_ndcg(arm_rankings, gold, hub)
        for subset, idx in subsets:
            subset_idx = np.intersect1d(idx, kept)
            if subset_idx.size:
                report.hub_free_comparisons.append(
                    compare(GATED_ARM, gated_free, arm, arm_free, subset, subset_idx)
                )

    for subset, idx in subsets:
        rate = float(mask[idx].mean())
        scored: list[ArmScore] = [
            score_arm(base_name, base, subset, idx),
            *(score_arm(name, data, subset, idx) for name, data in deep.items()),
            score_arm(GATED_ARM, gated, subset, idx, mask=mask),
        ]
        pairs = [(GATED_ARM, gated, base_name, base)]
        pairs += [(GATED_ARM, gated, name, data) for name, data in deep.items()]
        if cfg.user_gate is None:
            random_arm = expected_random_gate(base, escalated, rate)
            everything = np.ones(len(query_ids), dtype=np.bool_)
            helpful = escalated.ndcg > base.ndcg
            oracle = route(base, escalated, helpful)
            scored += [
                score_arm(ESCALATE_ALL_ARM, escalated, subset, idx, mask=everything),
                score_arm(
                    "random-gate (expected)", random_arm, subset, idx, with_latency=False
                ).model_copy(update={"escalation_rate": rate}),
                score_arm(
                    "oracle (uses labels)", oracle, subset, idx, mask=helpful, achievable=False
                ),
            ]
            pairs += [
                (GATED_ARM, gated, ESCALATE_ALL_ARM, escalated),
                (GATED_ARM, gated, "random-gate (expected)", random_arm),
                (ESCALATE_ALL_ARM, escalated, base_name, base),
                *((ESCALATE_ALL_ARM, escalated, name, data) for name, data in deep.items()),
            ]
            pairs += [(name, data, base_name, base) for name, data in deep.items()]
        report.arms.extend(scored)
        report.comparisons.extend(
            compare(a_name, a.ndcg, b_name, b.ndcg, subset, idx) for a_name, a, b_name, b in pairs
        )

    gain = escalated.ndcg - base.ndcg if cfg.user_gate is None else None
    report.signals = summarize_signals(signals, base.ndcg, gain)
    if cfg.user_gate is None and test_idx.size:
        report.random_gate = [
            random_gate_control(base, escalated, mask, "all", all_idx),
            random_gate_control(base, escalated, mask, "test", test_idx),
        ]
        report.repeated_split = repeated_split_check(base, escalated, masks)
    return report, mask


def run_stage_v5(
    registry: RegistryConfig,
    *,
    slice_id: str | None = None,
    escalation_model_name: str | None = None,
    gate_top1: float | None = None,
    gate_margin: float | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    contextualized_embedder: ContextualizedDenseEmbedder | None = None,
    sparse_encoder: LearnedSparseEncoder | None = None,
    reranker: Reranker | None = None,
    sub_query_generator: SubQueryGenerator | None = None,
    token_counter: TokenCounter | None = None,
    auto_download: bool = False,
    auto_approve: bool = False,
    confirm_fn: Callable[[StageV5CostEstimate], bool] | None = None,
    output_path: Path | None = None,
) -> tuple[RunResult, Path]:
    """Run Stage V5.

    With a gate given, only uncertain Queries escalate. Without one, every Query is escalated once
    (cached) so that the threshold grid and the control arms can be scored by re-routing.
    """
    cfg = validate_v5_options(
        registry,
        escalation_model_name=escalation_model_name,
        gate_top1=gate_top1,
        gate_margin=gate_margin,
    )
    loaded_slice = _load_slice(
        registry, slice_id=slice_id, benchmark_slice=benchmark_slice, auto_download=auto_download
    )
    if not auto_approve:
        estimate = estimate_stage_v5_cost(
            registry,
            escalation_model_name=escalation_model_name,
            gate_top1=gate_top1,
            gate_margin=gate_margin,
            benchmark_slice=loaded_slice,
            contextualized_embedder=contextualized_embedder,
            sparse_encoder=sparse_encoder,
            reranker=reranker,
            token_counter=token_counter,
        )
        if estimate.has_paid_work and (confirm_fn is None or not confirm_fn(estimate)):
            raise IngestionAbortedError(
                f"Stage V5 paid run aborted for slice '{loaded_slice.slice_id}' "
                f"(projected ${estimate.projected_total_cost_usd:.6f})."
            )

    top_k = registry.defaults.top_k
    queries = loaded_slice.queries
    n = len(queries)
    gold = [query.golden_relevance_units for query in queries]
    rerank_spec = reranker.model_spec if reranker is not None else cfg.base.reranker_spec
    sparse_spec = sparse_encoder.encoder_spec if sparse_encoder else cfg.base.sparse_spec
    llm_spec = sub_query_generator.model_spec if sub_query_generator else cfg.llm_spec
    dense, _ = _load_dense_stage_artifacts(
        registry,
        loaded_slice,
        "v2",
        _DenseOverrides(
            contextualized_embedder=contextualized_embedder, token_counter=token_counter
        ),
    )
    collection = _hybrid_collection_name(
        "v5", loaded_slice.slice_id, dense, cfg.base.sparse_encoder_name
    )
    pools = _first_pools(
        registry,
        cfg,
        loaded_slice,
        dense,
        sparse_spec,
        sparse_encoder,
        (registry.resolve_path(registry.paths.qdrant_dir), collection),
    )
    by_id = {chunk.chunk_id: chunk for chunk in loaded_slice.corpus.chunks}
    calls = EscalationCallStats()
    base_name = f"v4a@{cfg.initial_depth}"
    depths = cfg.base.pool_depths if cfg.user_gate is None else (cfg.initial_depth,)

    cache_dir = registry.resolve_path(registry.paths.cache_dir)
    with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
        cached_reranker = CachedReranker(reranker or create_reranker(rerank_spec), cache)
        by_depth: dict[int, tuple[list[RerankResponse], RerankStats]] = {
            depth: cached_reranker.rerank_many_with_stats(
                [
                    (query, [by_id[hit.chunk_id] for hit in pool[:depth]])
                    for query, pool in zip(queries, pools.pools_per_query, strict=True)
                ]
            )
            for depth in depths
        }
        initial = by_depth[cfg.initial_depth][0]
        signals = [confidence_signals(response.hits) for response in initial]
        to_escalate = [
            i
            for i in range(n)
            if cfg.user_gate is None or not is_confident(signals[i], cfg.user_gate)
        ]
        outcomes, final_stats = run_escalation_hop(
            query_indices=to_escalate,
            loaded_slice=loaded_slice,
            initial=initial,
            initial_pools=[
                [hit.chunk_id for hit in pool[: cfg.initial_depth]]
                for pool in pools.pools_per_query
            ],
            generator=CachedSubQueryGenerator(
                sub_query_generator or create_sub_query_generator(llm_spec), cache
            ),
            llm_spec=llm_spec,
            re_search=lambda plans: _re_search(
                registry,
                cfg,
                loaded_slice,
                dense,
                plans,
                cache=cache,
                collection_name=collection,
                sparse_spec=sparse_spec,
                contextualized_embedder=contextualized_embedder,
                sparse_encoder=sparse_encoder,
                token_counter=token_counter,
                calls=calls,
            ),
            reranker=cached_reranker,
            merged_pool_size=cfg.merged_pool_size,
            calls=calls,
        )

    rerank_total = final_stats
    for _, stats in by_depth.values():
        rerank_total = rerank_total.combine(stats)
    calls.rerank_external_calls = rerank_total.external_calls
    calls.rerank_cache_hits = rerank_total.cache_hits

    def _rerank_cost(responses: Sequence[RerankResponse], i: int) -> float:
        return rerank_spec.calculate_cost_usd(total_tokens=responses[i].total_tokens)

    evaluated: dict[str, _Evaluated] = {
        f"v4a@{depth}": _evaluate(
            loaded_slice,
            [response.hits for response in responses],
            [pools.pool_latencies_ms[i] + responses[i].latency_ms for i in range(n)],
            [_rerank_cost(responses, i) - _rerank_cost(initial, i) for i in range(n)],
            top_k,
        )
        for depth, (responses, _) in by_depth.items()
    }
    base = evaluated[base_name]
    escalated = _evaluate(
        loaded_slice,
        [outcomes[i].response.hits if i in outcomes else initial[i].hits for i in range(n)],
        [
            float(base.data.latency_ms[i]) + (outcomes[i].added_ms if i in outcomes else 0.0)
            for i in range(n)
        ],
        [outcomes[i].cost_usd if i in outcomes else 0.0 for i in range(n)],
        top_k,
    )

    def _units(hits: Sequence[RetrievedChunk]) -> list[str]:
        return list(project_to_relevance_units(hits, loaded_slice.relevance_unit))

    full_rankings = {
        f"v4a@{depth}": [_units(response.hits) for response in responses]
        for depth, (responses, _) in by_depth.items()
    }
    full_rankings[ESCALATE_ALL_ARM] = [
        _units(outcomes[i].response.hits if i in outcomes else initial[i].hits) for i in range(n)
    ]
    query_ids = [query.query_id for query in queries]
    dev_ids = {query_ids[i] for i in split_indices(query_ids)[0]}
    traces: list[EscalationTrace] = []
    for i, query_id in enumerate(query_ids):
        trace = EscalationTrace(
            query_id=query_id,
            split="dev" if query_id in dev_ids else "test",
            signals=signals[i],
            escalated=i in outcomes,
            base_ndcg_at_10=base.rows[i].ndcg_at_10,
            base_latency_ms=float(base.data.latency_ms[i]),
        )
        if i in outcomes:
            outcome = outcomes[i]
            trace.escalated_ndcg_at_10 = escalated.rows[i].ndcg_at_10
            trace.diagnosis = outcome.plan.diagnosis
            trace.sub_queries = list(outcome.plan.sub_queries)
            trace.llm_fallback = outcome.plan.fallback_used
            trace.new_candidates = outcome.new_candidates
            trace.merged_pool_size = len(outcome.merged_ids)
            trace.llm_ms = outcome.plan.latency_ms
            if outcome.re_search is not None:
                trace.sub_query_embed_ms = outcome.re_search.embed_ms
                trace.sub_query_sparse_ms = outcome.re_search.sparse_ms
                trace.re_search_ms = outcome.re_search.search_ms
            trace.final_rerank_ms = outcome.final_rerank_ms
            trace.incremental_cost_usd = outcome.cost_usd
        traces.append(trace)

    llm_estimated = sum(plan_cost_usd(o.plan, llm_spec) for o in outcomes.values())
    embed_estimated = sum(
        o.re_search.embed_cost_usd for o in outcomes.values() if o.re_search is not None
    )

    slice_spec = registry.slices.get(loaded_slice.slice_id)
    report, mask = _build_report(
        cfg,
        query_ids=query_ids,
        gold=gold,
        signals=signals,
        base=base.data,
        escalated=escalated.data,
        deep={name: item.data for name, item in evaluated.items() if name != base_name},
        full_rankings=full_rankings,
        traces=traces,
        calls=calls,
        llm_estimated_cost_usd=llm_estimated,
        hub_unit=slice_spec.diagnostic_hub_unit if slice_spec is not None else None,
    )
    report = report.model_copy(update={"escalation_model": llm_spec.model_id})

    def _mode(
        mode: RetrievalMode,
        label: str,
        pool: int,
        item: _Evaluated,
        added: Sequence[float],
        cost: float,
        rerank_stats: RerankStats | None = None,
    ) -> ModeEvaluation:
        metrics, latency, _ = evaluate_rankings(
            [
                QueryRanking(
                    query_id=row.query_id,
                    retrieved_relevance_units=tuple(row.retrieved_relevance_units),
                    golden_relevance_units=tuple(row.golden_relevance_units),
                    latency_ms=row.latency_ms,
                )
                for row in item.rows
            ]
        )
        return ModeEvaluation(
            mode=mode,
            label=label,
            candidate_pool_size=pool,
            metrics=metrics,
            latency=latency,
            added_latency=compute_latency_metrics(added),
            index_memory_mb=pools.index_memory_mb,
            indexing_latency_s=pools.indexing_latency_s,
            sparse_encoder=cfg.base.sparse_encoder_name,
            fusion_config=cfg.base.primary_fusion,
            reranker_model=rerank_spec.model_id if mode != "hybrid_baseline" else None,
            rerank_stats=rerank_stats,
            per_query_cost_usd=cost,
            per_query=item.rows,
        )

    first_stage = _evaluate(
        loaded_slice, pools.pools_per_query, pools.pool_latencies_ms, [0.0] * n, top_k
    )
    modes = [
        _mode(
            "hybrid_baseline",
            f"{cfg.base.sparse_encoder_name} {cfg.base.primary_fusion.format_mode_label()}",
            cfg.first_stage_pool,
            first_stage,
            [0.0] * n,
            0.0,
        )
    ]
    for depth, (responses, stats) in by_depth.items():
        modes.append(
            _mode(
                "rerank",
                f"{cfg.base.reranker_name} (N={depth})",
                depth,
                evaluated[f"v4a@{depth}"],
                [response.latency_ms for response in responses],
                stats.estimated_cost_usd / n if n else 0.0,
                stats,
            )
        )
    base_cost = by_depth[cfg.initial_depth][1].estimated_cost_usd / n if n else 0.0
    pool_ms = np.array(pools.pool_latencies_ms)
    if cfg.user_gate is None:
        modes.append(
            _mode(
                "escalation",
                ESCALATE_ALL_ARM,
                cfg.merged_pool_size,
                escalated,
                (escalated.data.latency_ms - pool_ms).tolist(),
                base_cost + float(escalated.data.added_cost_usd.mean()),
                final_stats,
            )
        )
    gated = _Evaluated(
        route(base.data, escalated.data, mask),
        [escalated.rows[i] if mask[i] else base.rows[i] for i in range(n)],
    )
    primary = _mode(
        "escalation",
        GATED_ARM,
        cfg.merged_pool_size,
        gated,
        (gated.data.latency_ms - pool_ms).tolist(),
        base_cost + report.incremental_cost_per_query_usd,
    )
    modes.append(primary)
    for mode in modes[1:]:
        mode.lift_vs_first_stage = _metric_lift("hybrid_baseline", mode.metrics, modes[0].metrics)

    ingestion, _, _ = _build_stage_ingestion_stats(
        dense, sparse_encode_s=pools.sparse_encode_s, indexing_latency_s=pools.indexing_latency_s
    )
    result = RunResult(
        stage="v5",
        slice_id=loaded_slice.slice_id,
        slice_name=loaded_slice.name,
        relevance_unit=loaded_slice.relevance_unit,
        embedding_model=dense.embed_spec.model_id,
        dimensions=dense.embed_spec.dimensions,
        corpus_documents=len(loaded_slice.corpus.documents),
        corpus_chunks=len(loaded_slice.corpus.chunks),
        query_count=n,
        top_k=top_k,
        metrics=primary.metrics,
        latency=primary.latency,
        index_memory_mb=pools.index_memory_mb,
        embedding_stats=dense.embedding_stats,
        estimated_api_cost_usd=(
            dense.embedding_stats.estimated_cost_usd
            + rerank_total.estimated_cost_usd
            + llm_estimated
            + embed_estimated
        ),
        actual_run_cost_usd=(
            dense.embedding_stats.actual_run_cost_usd
            + rerank_total.actual_run_cost_usd
            + calls.llm_actual_cost_usd
            + calls.embedding_actual_cost_usd
        ),
        timestamp_utc=datetime.now(UTC).isoformat(),
        ingestion=ingestion,
        lift_vs_baseline=_compute_baseline_lift(
            registry,
            loaded_slice.slice_id,
            dense.embed_spec,
            primary.metrics,
            require_same_embedding_model=False,
        ),
        dense_stage="v2",
        sparse_encoder=cfg.base.sparse_encoder_name,
        sparse_stats=pools.sparse_stats,
        retrieval_mode="escalation",
        fusion_config=cfg.base.primary_fusion,
        candidate_pool_size=cfg.merged_pool_size,
        reranker_model=rerank_spec.model_id,
        rerank_stats=rerank_total,
        added_latency=primary.added_latency,
        per_query_cost_usd=primary.per_query_cost_usd,
        rerank_pool_depths=list(depths),
        lift_vs_first_stage=primary.lift_vs_first_stage,
        mode_comparisons=modes,
        escalation=report,
        per_query=primary.per_query,
    )
    target = _write_run_result(
        registry, result, output_path=output_path, suffix_parts=cfg.suffix_parts
    )
    return result, target
