from __future__ import annotations

from pathlib import Path

import pytest
import pytrec_eval

from contextual_retrieval.domain import Chunk, ModeEvaluation, Query, QueryRanking, RunResult
from contextual_retrieval.evaluation import evaluate_rankings
from contextual_retrieval.registry import RerankerSpec
from contextual_retrieval.rerank_report import (
    _CacheOnlyReranker,
    load_report_systems,
    paired_diff,
    remove_unit,
    truncate_and_backfill,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
V4B_RECORDS = [*sorted(RESULTS.glob("v4b_*.json")), *sorted(RESULTS.glob("probes/v4b_*.json"))]


def _ranking(query_id: str, retrieved: list[str], gold: list[str]) -> QueryRanking:
    return QueryRanking(
        query_id=query_id,
        retrieved_relevance_units=tuple(retrieved),
        golden_relevance_units=tuple(gold),
        latency_ms=0.0,
    )


def test_remove_unit_promotes_the_rest_and_drops_queries_without_gold() -> None:
    out = remove_unit(
        [
            _ranking("a", ["hub", "x", "y"], ["hub", "y"]),
            _ranking("b", ["hub", "x"], ["hub"]),
            _ranking("c", ["x", "z"], ["z"]),
        ],
        "hub",
    )
    assert [r.query_id for r in out] == ["a", "c"]
    assert out[0].retrieved_relevance_units == ("x", "y")
    assert out[0].golden_relevance_units == ("y",)


def test_paired_diff_uses_shared_queries_only() -> None:
    def rows(rankings: list[QueryRanking]) -> dict[str, object]:
        return {r.query_id: r for r in evaluate_rankings(rankings)[2]}

    good = rows([_ranking(q, ["g"], ["g"]) for q in "abc"])
    bad = rows([_ranking(q, ["x"], ["g"]) for q in "bcd"])
    diff = paired_diff(good, bad, "abcd")  # type: ignore[arg-type]
    assert diff["n"] == 2
    assert diff["diff"] == diff["ci_low"] == diff["ci_high"] == 1.0


def test_truncate_and_backfill_matches_a_reranker_that_stops_after_k() -> None:
    first = _ranking("q", ["a", "b", "c", "d", "e"], ["d"])
    reranked = _ranking("q", ["d", "c", "b", "a"], ["d"])
    cut = truncate_and_backfill(reranked, first, keep=2, depth=4)
    assert cut.retrieved_relevance_units == ("d", "c", "a", "b")


def test_replay_backend_refuses_to_call_an_api() -> None:
    reranker = _CacheOnlyReranker(RerankerSpec(provider="openai", model_id="m"))
    query = Query(query_id="q", text="t", golden_relevance_units=("c",))
    chunk = Chunk(chunk_id="c", doc_id="d", original_index=0, content="x")
    with pytest.raises(RuntimeError, match="not cached"):
        reranker.rerank(query, [chunk])


def test_committed_systems_share_the_reference_first_stage() -> None:
    systems = load_report_systems(RESULTS, "reasoning-official", [20, 50])
    labels = [s.label for s in systems]
    assert labels[0] == "first stage"
    assert {"rerank-3 @20", "rerank-3 @50", "gpt-5.2 @20", "gpt-5.2 @50"} <= set(labels)
    # bm25s / miniCOIL / dense-v0 pools have a different first stage and must not be mixed in.
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize("path", V4B_RECORDS, ids=lambda p: p.name)
def test_committed_v4b_records_match_pytrec_eval(path: Path) -> None:
    record = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
    assert record.mode_comparisons
    measures = {"ndcg_cut.10", "recall.1,5,10", "success.1", "recip_rank"}
    names = {
        "ndcg_at_10": "ndcg_cut_10",
        "recall_at_1": "recall_1",
        "hit_at_1": "success_1",
        "recall_at_5": "recall_5",
        "recall_at_10": "recall_10",
        "mrr_at_10": "recip_rank",
    }
    for mode in record.mode_comparisons:
        scores = _pytrec(mode, measures)
        assert len(scores) == record.query_count
        for ours, theirs in names.items():
            expected = sum(s[theirs] for s in scores.values()) / len(scores)
            assert getattr(mode.metrics, ours) == pytest.approx(expected, abs=1e-9)


def _pytrec(mode: ModeEvaluation, measures: set[str]) -> dict[str, dict[str, float]]:
    qrels = {r.query_id: {u: 1 for u in r.golden_relevance_units} for r in mode.per_query}
    run = {
        r.query_id: {u: float(100 - i) for i, u in enumerate(r.retrieved_relevance_units[:10])}
        for r in mode.per_query
    }
    result: dict[str, dict[str, float]] = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(
        run
    )
    return result
