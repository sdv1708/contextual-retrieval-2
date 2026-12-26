import pytest

from contextual_retrieval.domain import QueryRanking
from contextual_retrieval.evaluation import evaluate_rankings


def test_single_gold_hit_at_rank_one() -> None:
    rankings = [
        QueryRanking(
            query_id="q0",
            retrieved_relevance_units=("c1", "c2", "c3"),
            golden_relevance_units=("c1",),
            latency_ms=12.5,
        )
    ]

    metrics, latency, per_query = evaluate_rankings(rankings)

    assert metrics.ndcg_at_10 == pytest.approx(1.0)
    assert metrics.recall_at_5 == pytest.approx(1.0)
    assert metrics.recall_at_10 == pytest.approx(1.0)
    assert metrics.mrr_at_10 == pytest.approx(1.0)
    assert latency.p50_ms == pytest.approx(12.5)
    assert latency.p95_ms == pytest.approx(12.5)
    assert latency.mean_ms == pytest.approx(12.5)
    assert len(per_query) == 1


def test_single_gold_hit_at_rank_six_misses_recall_at_5() -> None:
    rankings = [
        QueryRanking(
            query_id="q1",
            retrieved_relevance_units=("x1", "x2", "x3", "x4", "x5", "gold", "x7"),
            golden_relevance_units=("gold",),
            latency_ms=20.0,
        )
    ]

    metrics, _, _ = evaluate_rankings(rankings)

    assert metrics.recall_at_5 == pytest.approx(0.0)
    assert metrics.recall_at_10 == pytest.approx(1.0)
    assert metrics.mrr_at_10 == pytest.approx(1.0 / 6.0)
    # 1 / log2(6 + 1) = 1 / log2(7)
    assert metrics.ndcg_at_10 == pytest.approx(0.3562071871080222)


def test_gold_beyond_rank_ten_scores_zero() -> None:
    retrieved = tuple(f"d{i}" for i in range(1, 11)) + ("gold",)
    rankings = [
        QueryRanking(
            query_id="q2",
            retrieved_relevance_units=retrieved,
            golden_relevance_units=("gold",),
            latency_ms=5.0,
        )
    ]

    metrics, _, _ = evaluate_rankings(rankings)

    assert metrics.ndcg_at_10 == pytest.approx(0.0)
    assert metrics.recall_at_5 == pytest.approx(0.0)
    assert metrics.recall_at_10 == pytest.approx(0.0)
    assert metrics.mrr_at_10 == pytest.approx(0.0)


def test_multi_gold_ndcg_recall_and_mrr() -> None:
    rankings = [
        QueryRanking(
            query_id="q3",
            retrieved_relevance_units=("x1", "g1", "x2", "g2", "x3"),
            golden_relevance_units=("g1", "g2"),
            latency_ms=8.0,
        )
    ]

    metrics, _, _ = evaluate_rankings(rankings)

    assert metrics.recall_at_5 == pytest.approx(1.0)
    assert metrics.recall_at_10 == pytest.approx(1.0)
    assert metrics.mrr_at_10 == pytest.approx(0.5)
    # DCG = 1/log2(3) + 1/log2(5), IDCG = 1/log2(2) + 1/log2(3)
    assert metrics.ndcg_at_10 == pytest.approx(0.6509209298071325)


def test_duplicate_retrieved_ids_are_not_double_counted() -> None:
    rankings = [
        QueryRanking(
            query_id="q4",
            retrieved_relevance_units=("g1", "g1", "x1"),
            golden_relevance_units=("g1", "g2"),
            latency_ms=3.0,
        )
    ]

    metrics, _, _ = evaluate_rankings(rankings)

    assert metrics.recall_at_5 == pytest.approx(0.5)
    assert metrics.recall_at_10 == pytest.approx(0.5)
    assert metrics.mrr_at_10 == pytest.approx(1.0)
    # DCG = 1.0, IDCG = 1 + 1/log2(3)
    assert metrics.ndcg_at_10 == pytest.approx(0.6131471927654584)


def test_macro_averaging_and_latency_percentiles() -> None:
    rankings = [
        QueryRanking(
            query_id="q0",
            retrieved_relevance_units=("g0",),
            golden_relevance_units=("g0",),
            latency_ms=10.0,
        ),
        QueryRanking(
            query_id="q1",
            retrieved_relevance_units=("x0",),
            golden_relevance_units=("g1",),
            latency_ms=20.0,
        ),
        QueryRanking(
            query_id="q2",
            retrieved_relevance_units=("g2",),
            golden_relevance_units=("g2",),
            latency_ms=30.0,
        ),
        QueryRanking(
            query_id="q3",
            retrieved_relevance_units=("x1", "g3"),
            golden_relevance_units=("g3",),
            latency_ms=40.0,
        ),
        QueryRanking(
            query_id="q4",
            retrieved_relevance_units=("x2",),
            golden_relevance_units=("g4",),
            latency_ms=100.0,
        ),
    ]

    metrics, latency, per_query = evaluate_rankings(rankings)

    assert len(per_query) == 5
    assert metrics.recall_at_5 == pytest.approx((1.0 + 0.0 + 1.0 + 1.0 + 0.0) / 5.0)
    assert metrics.mrr_at_10 == pytest.approx((1.0 + 0.0 + 1.0 + 0.5 + 0.0) / 5.0)
    assert latency.p50_ms == pytest.approx(30.0)
    assert latency.p95_ms == pytest.approx(88.0)
    assert latency.mean_ms == pytest.approx(40.0)
