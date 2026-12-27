from __future__ import annotations

import math
from collections.abc import Sequence

from contextual_retrieval.domain import (
    LatencyMetrics,
    QueryEvaluation,
    QueryRanking,
    RelevanceUnitType,
    RetrievalMetrics,
    RetrievedChunk,
)


def project_to_relevance_units(
    hits: Sequence[RetrievedChunk],
    relevance_unit: RelevanceUnitType,
    *,
    top_k: int | None = None,
) -> tuple[str, ...]:
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    best_scores: dict[str, float] = {}
    for hit in hits:
        unit_id = hit.doc_id if relevance_unit == "document" else hit.chunk_id
        prev = best_scores.get(unit_id)
        if prev is None or hit.score > prev:
            best_scores[unit_id] = hit.score
    # Break score ties lexicographically on unit_id so ranking is independent of input order.
    ranked = sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))
    units = tuple(unit_id for unit_id, _ in ranked)
    return units[:top_k] if top_k is not None else units


def _deduplicate_preserving_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _recall_at_k(retrieved: Sequence[str], golden: set[str], k: int) -> float:
    if not golden:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in golden)
    return hits / len(golden)


def _hit_at_k(retrieved: Sequence[str], golden: set[str], k: int) -> float:
    if not golden:
        return 0.0
    return 1.0 if any(item in golden for item in retrieved[:k]) else 0.0


def _mrr_at_k(retrieved: Sequence[str], golden: set[str], k: int) -> float:
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in golden:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(retrieved: Sequence[str], golden: set[str], k: int) -> float:
    if not golden:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in golden:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(golden), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def compute_latency_metrics(latencies_ms: Sequence[float]) -> LatencyMetrics:
    if not latencies_ms:
        return LatencyMetrics(p50_ms=0.0, p95_ms=0.0, mean_ms=0.0)
    sorted_latencies = sorted(latencies_ms)
    return LatencyMetrics(
        p50_ms=_percentile(sorted_latencies, 50.0),
        p95_ms=_percentile(sorted_latencies, 95.0),
        mean_ms=sum(sorted_latencies) / len(sorted_latencies),
    )


def evaluate_rankings(
    rankings: Sequence[QueryRanking],
    *,
    record_top_k: int = 10,
) -> tuple[RetrievalMetrics, LatencyMetrics, list[QueryEvaluation]]:
    if not rankings:
        raise ValueError("Cannot evaluate empty rankings")

    per_query: list[QueryEvaluation] = []
    latencies: list[float] = []

    for ranking in rankings:
        golden = set(ranking.golden_relevance_units)
        deduped = _deduplicate_preserving_order(ranking.retrieved_relevance_units)
        ndcg_10 = _ndcg_at_k(deduped, golden, 10)
        recall_1 = _recall_at_k(deduped, golden, 1)
        hit_1 = _hit_at_k(deduped, golden, 1)
        recall_5 = _recall_at_k(deduped, golden, 5)
        recall_10 = _recall_at_k(deduped, golden, 10)
        mrr_10 = _mrr_at_k(deduped, golden, 10)

        latencies.append(ranking.latency_ms)
        per_query.append(
            QueryEvaluation(
                query_id=ranking.query_id,
                golden_relevance_units=list(ranking.golden_relevance_units),
                retrieved_relevance_units=deduped[:record_top_k],
                ndcg_at_10=ndcg_10,
                recall_at_1=recall_1,
                hit_at_1=hit_1,
                recall_at_5=recall_5,
                recall_at_10=recall_10,
                mrr_at_10=mrr_10,
                latency_ms=ranking.latency_ms,
            )
        )

    n = len(per_query)
    metrics = RetrievalMetrics(
        ndcg_at_10=sum(q.ndcg_at_10 for q in per_query) / n,
        recall_at_1=sum(q.recall_at_1 or 0.0 for q in per_query) / n,
        hit_at_1=sum(q.hit_at_1 or 0.0 for q in per_query) / n,
        recall_at_5=sum(q.recall_at_5 for q in per_query) / n,
        recall_at_10=sum(q.recall_at_10 for q in per_query) / n,
        mrr_at_10=sum(q.mrr_at_10 for q in per_query) / n,
    )

    latency = compute_latency_metrics(latencies)
    return metrics, latency, per_query
