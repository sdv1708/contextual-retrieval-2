from typing import Any

import pytest

from contextual_retrieval.domain import QueryRanking, RetrievedChunk
from contextual_retrieval.evaluation import evaluate_rankings, project_to_relevance_units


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


def test_project_document_collapses_multiple_chunks_by_max_score() -> None:
    # Unsorted hits ensure ranking uses each document's maximum chunk score, not first seen.
    hits = [
        RetrievedChunk(chunk_id="doc_a::0", doc_id="doc_a", score=0.30),
        RetrievedChunk(chunk_id="doc_b::0", doc_id="doc_b", score=0.80),
        RetrievedChunk(chunk_id="doc_a::1", doc_id="doc_a", score=0.95),
        RetrievedChunk(chunk_id="doc_a::2", doc_id="doc_a", score=0.60),
        RetrievedChunk(chunk_id="doc_c::0", doc_id="doc_c", score=0.70),
    ]

    projected = project_to_relevance_units(hits, "document", top_k=2)

    assert projected == ("doc_a", "doc_b")


def test_project_document_breaks_equal_max_score_ties_deterministically() -> None:
    hits_order_1 = [
        RetrievedChunk(chunk_id="doc_c::0", doc_id="doc_c", score=0.85),
        RetrievedChunk(chunk_id="doc_b::0", doc_id="doc_b", score=0.85),
        RetrievedChunk(chunk_id="doc_a::0", doc_id="doc_a", score=0.20),
        RetrievedChunk(chunk_id="doc_a::1", doc_id="doc_a", score=0.85),
    ]
    hits_order_2 = list(reversed(hits_order_1))

    assert project_to_relevance_units(hits_order_1, "document") == ("doc_a", "doc_b", "doc_c")
    assert project_to_relevance_units(hits_order_2, "document") == ("doc_a", "doc_b", "doc_c")


def test_project_chunk_keeps_distinct_chunks_from_same_document() -> None:
    hits = [
        RetrievedChunk(chunk_id="doc_a::0", doc_id="doc_a", score=0.90),
        RetrievedChunk(chunk_id="doc_a::1", doc_id="doc_a", score=0.75),
        RetrievedChunk(chunk_id="doc_b::0", doc_id="doc_b", score=0.80),
    ]

    assert project_to_relevance_units(hits, "chunk", top_k=2) == ("doc_a::0", "doc_b::0")
    assert project_to_relevance_units([], "document") == ()


def test_project_handles_negative_scores_without_zero_floor() -> None:
    hits = [
        RetrievedChunk(chunk_id="doc_b::0", doc_id="doc_b", score=-0.50),
        RetrievedChunk(chunk_id="doc_a::0", doc_id="doc_a", score=-0.10),
        RetrievedChunk(chunk_id="doc_b::1", doc_id="doc_b", score=-0.20),
    ]

    assert project_to_relevance_units(hits, "document") == ("doc_a", "doc_b")


def test_parent_dedup_multi_gold_query_scoring() -> None:
    hits = [
        RetrievedChunk(chunk_id="doc_x::0", doc_id="doc_x", score=0.92),
        RetrievedChunk(chunk_id="doc_x::1", doc_id="doc_x", score=0.91),
        RetrievedChunk(chunk_id="doc_x::2", doc_id="doc_x", score=0.90),
        RetrievedChunk(chunk_id="doc_g1::0", doc_id="doc_g1", score=0.85),
        RetrievedChunk(chunk_id="doc_g1::1", doc_id="doc_g1", score=0.70),
        RetrievedChunk(chunk_id="doc_g2::0", doc_id="doc_g2", score=0.40),
        RetrievedChunk(chunk_id="doc_g2::1", doc_id="doc_g2", score=0.80),
        RetrievedChunk(chunk_id="doc_g3::0", doc_id="doc_g3", score=0.50),
    ]

    units = project_to_relevance_units(hits, "document", top_k=10)
    assert units == ("doc_x", "doc_g1", "doc_g2", "doc_g3")

    metrics, _, _ = evaluate_rankings(
        [
            QueryRanking(
                query_id="q_multi",
                retrieved_relevance_units=units,
                golden_relevance_units=("doc_g1", "doc_g2", "doc_g3"),
                latency_ms=4.0,
            )
        ]
    )

    assert metrics.recall_at_5 == pytest.approx(1.0)
    assert metrics.recall_at_10 == pytest.approx(1.0)
    assert metrics.mrr_at_10 == pytest.approx(0.5)
    # Ranks 2, 3, 4 for 3 gold docs:
    # DCG = 1/log2(3) + 1/log2(4) + 1/log2(5), IDCG = 1 + 1/log2(3) + 1/log2(4)
    assert metrics.ndcg_at_10 == pytest.approx(0.7328286204777911)


def test_recall_at_1_and_hit_at_1_diverge_on_multi_gold_queries() -> None:
    rankings = [
        # Rank-1 hit on a 4-gold query: Recall@1 = 0.25, Hit@1 = 1.0
        QueryRanking(
            query_id="q_hit",
            retrieved_relevance_units=("g1", "x1", "g2"),
            golden_relevance_units=("g1", "g2", "g3", "g4"),
            latency_ms=5.0,
        ),
        # Rank-1 miss on a 2-gold query: Recall@1 = 0.0, Hit@1 = 0.0
        QueryRanking(
            query_id="q_miss",
            retrieved_relevance_units=("x1", "g1", "g2"),
            golden_relevance_units=("g1", "g2"),
            latency_ms=5.0,
        ),
        # Rank-1 hit on a 1-gold query: Recall@1 = 1.0, Hit@1 = 1.0
        QueryRanking(
            query_id="q_single",
            retrieved_relevance_units=("g1", "x1"),
            golden_relevance_units=("g1",),
            latency_ms=5.0,
        ),
    ]

    metrics, _, per_query = evaluate_rankings(rankings)

    assert per_query[0].recall_at_1 == pytest.approx(0.25)
    assert per_query[0].hit_at_1 == pytest.approx(1.0)
    assert per_query[1].recall_at_1 == pytest.approx(0.0)
    assert per_query[1].hit_at_1 == pytest.approx(0.0)
    assert per_query[2].recall_at_1 == pytest.approx(1.0)
    assert per_query[2].hit_at_1 == pytest.approx(1.0)

    assert metrics.recall_at_1 == pytest.approx((0.25 + 0.0 + 1.0) / 3.0)
    assert metrics.hit_at_1 == pytest.approx(2.0 / 3.0)


def test_evaluate_rankings_matches_official_pytrec_eval() -> None:
    import json
    from pathlib import Path

    import pytrec_eval

    rankings = [
        QueryRanking(
            query_id="q0",
            retrieved_relevance_units=("g1", "x1", "g2", "x2", "g3"),
            golden_relevance_units=("g1", "g2", "g3", "g4"),
            latency_ms=4.0,
        ),
        QueryRanking(
            query_id="q1",
            retrieved_relevance_units=("x1", "x2", "g5", "x3", "x4", "g6"),
            golden_relevance_units=("g5", "g6"),
            latency_ms=6.0,
        ),
        QueryRanking(
            query_id="q2",
            retrieved_relevance_units=("x1", "x2", "x3"),
            golden_relevance_units=("g7",),
            latency_ms=5.0,
        ),
    ]
    metrics, _, _ = evaluate_rankings(rankings)

    qrels = {
        r.query_id: {doc_id: 1 for doc_id in r.golden_relevance_units}
        for r in rankings
    }
    run = {
        r.query_id: {
            doc_id: float(len(r.retrieved_relevance_units) - idx)
            for idx, doc_id in enumerate(r.retrieved_relevance_units)
        }
        for r in rankings
    }
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        {"ndcg_cut.10", "recall.1,5,10", "P.1", "success.1", "recip_rank"},
    )
    scores = evaluator.evaluate(run)
    n = len(scores)
    assert metrics.ndcg_at_10 == pytest.approx(sum(s["ndcg_cut_10"] for s in scores.values()) / n)
    assert metrics.recall_at_1 == pytest.approx(sum(s["recall_1"] for s in scores.values()) / n)
    assert metrics.hit_at_1 == pytest.approx(sum(s["P_1"] for s in scores.values()) / n)
    assert metrics.hit_at_1 == pytest.approx(sum(s["success_1"] for s in scores.values()) / n)
    assert metrics.recall_at_5 == pytest.approx(sum(s["recall_5"] for s in scores.values()) / n)
    assert metrics.recall_at_10 == pytest.approx(sum(s["recall_10"] for s in scores.values()) / n)
    assert metrics.mrr_at_10 == pytest.approx(sum(s["recip_rank"] for s in scores.values()) / n)

    # Verify recorded Stage V2 and V3a BRIGHT/pony runs match official pytrec_eval when present.
    def _assert_recorded_matches_pytrec(
        metrics_dict: dict[str, Any],
        per_query_rows: list[dict[str, Any]],
    ) -> None:
        rec_qrels = {
            row["query_id"]: {gid: 1 for gid in row["golden_relevance_units"]}
            for row in per_query_rows
        }
        rec_run = {
            row["query_id"]: {
                doc_id: float(10 - idx)
                for idx, doc_id in enumerate(row["retrieved_relevance_units"][:10])
            }
            for row in per_query_rows
        }
        rec_scores = pytrec_eval.RelevanceEvaluator(
            rec_qrels,
            {"ndcg_cut.10", "recall.1,5,10", "P.1", "success.1", "recip_rank"},
        ).evaluate(rec_run)
        k = len(rec_scores)
        assert metrics_dict["ndcg_at_10"] == pytest.approx(
            sum(s["ndcg_cut_10"] for s in rec_scores.values()) / k
        )
        assert metrics_dict["recall_at_1"] == pytest.approx(
            sum(s["recall_1"] for s in rec_scores.values()) / k
        )
        assert metrics_dict["hit_at_1"] == pytest.approx(
            sum(s["P_1"] for s in rec_scores.values()) / k
        )
        assert metrics_dict["recall_at_5"] == pytest.approx(
            sum(s["recall_5"] for s in rec_scores.values()) / k
        )
        assert metrics_dict["recall_at_10"] == pytest.approx(
            sum(s["recall_10"] for s in rec_scores.values()) / k
        )
        assert metrics_dict["mrr_at_10"] == pytest.approx(
            sum(s["recip_rank"] for s in rec_scores.values()) / k
        )

    for recorded_path in (
        Path("results/v2_reasoning.json"),
        Path("results/v3a_reasoning.json"),
        Path("results/v3b_reasoning.json"),
        Path("results/v3b_reasoning_minicoil-v1.json"),
        Path("results/v3c_reasoning.json"),
        Path("results/v3c_reasoning_voyage-context-4.json"),
        Path("results/v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json"),
        Path("results/v4a_reasoning.json"),
        Path("results/v4a_reasoning_rerank-3-lite.json"),
        Path("results/v4b_reasoning.json"),
    ):
        if not recorded_path.exists():
            continue
        recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
        _assert_recorded_matches_pytrec(recorded["metrics"], recorded["per_query"])
        for mode_entry in recorded.get("mode_comparisons") or []:
            _assert_recorded_matches_pytrec(mode_entry["metrics"], mode_entry["per_query"])
        for sweep_entry in recorded.get("compression_sweeps") or []:
            _assert_recorded_matches_pytrec(sweep_entry["metrics"], sweep_entry["per_query"])


