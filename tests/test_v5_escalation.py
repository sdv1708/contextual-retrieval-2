from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import numpy as np
import openai
import pytest
import pytrec_eval
from test_v4a_reranker import (
    _CountingFakeReranker,
    _FakeContextualizedEmbedder,
    _FakeLearnedSparseEncoder,
    _word_counter,
    _write_test_registry,
)
from typer.testing import CliRunner

from contextual_retrieval.analysis import load_slice, split_dev_test
from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.cli import app
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    ConfidenceSignals,
    Corpus,
    Document,
    GateThresholds,
    Query,
    RetrievedChunk,
    RunResult,
    SparseVectorData,
    SubQueryPlan,
)
from contextual_retrieval.escalation import (
    CachedSubQueryGenerator,
    OpenAISubQueryGenerator,
    SubQueryOutput,
    build_escalation_messages,
    clean_sub_queries,
    confidence_signals,
    is_confident,
    merge_candidates,
)
from contextual_retrieval.escalation_compare import compare_with_rerank_only
from contextual_retrieval.escalation_eval import (
    ArmData,
    escalation_mask,
    hub_check,
    hub_free_ndcg,
    random_gate_control,
    rescued_regressed,
    resolve_hub,
    route,
    select_on_dev,
    summarize_signals,
    sweep_thresholds,
)
from contextual_retrieval.pipeline import IngestionAbortedError
from contextual_retrieval.registry import LLMModelSpec, RegistryConfig, load_registry
from contextual_retrieval.stage_v5 import estimate_stage_v5_cost, run_stage_v5

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

_V5_TOML = """

[stages.v5]
description = "V5"
dense_stage = "v2"
sparse_encoder = "splade-pp"
candidate_pool_size = 12
reranker_model = "rerank-3"
rerank_pool_depths = [10, 14]
escalation_model = "fake-llm"
merged_pool_size = 17
sub_query_pool_size = 5
gate_top1_grid = [0.0, 0.5, 0.9, 1.01]
gate_margin_grid = [0.0, 0.5]

[llm_models."fake-llm"]
provider = "openai"
model_id = "fake-llm"
input_cost_per_million_tokens_usd = 1.0
cached_input_cost_per_million_tokens_usd = 0.1
output_cost_per_million_tokens_usd = 10.0
max_concurrency = 2
max_retries = 1
"""


def _hit(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id=chunk_id, score=score)


def _arm(ndcg: Sequence[float], latency: float = 10.0, cost: float = 0.0) -> ArmData:
    column = np.array(ndcg, dtype=np.float64)
    return ArmData(
        metrics=np.repeat(column[:, None], 6, axis=1),
        latency_ms=np.full(column.size, latency),
        added_cost_usd=np.full(column.size, cost),
    )


# ---------------------------------------------------------------- Confidence Gate


def test_confidence_signals_use_top1_and_fifth_score() -> None:
    hits = [_hit(str(i), s) for i, s in enumerate([0.5, 0.9, 0.8, 0.7, 0.6, 0.1])]
    signals = confidence_signals(hits)
    assert signals.top1_score == 0.9
    assert signals.score_margin == pytest.approx(0.4)
    assert confidence_signals(hits[:2]).score_margin == pytest.approx(0.4)
    assert confidence_signals([]) == ConfidenceSignals(top1_score=0.0, score_margin=0.0)


@pytest.mark.parametrize(
    ("top1", "margin", "expected"),
    [(0.6, 0.2, True), (0.61, 0.2, False), (0.6, 0.21, False), (0.0, 0.0, True), (1.01, 0, False)],
)
def test_gate_requires_both_thresholds_inclusive(
    top1: float, margin: float, expected: bool
) -> None:
    signals = ConfidenceSignals(top1_score=0.6, score_margin=0.2)
    assert is_confident(signals, GateThresholds(top1=top1, margin=margin)) is expected


# ---------------------------------------------------------------- Merge


def test_merge_deduplicates_keeps_initial_order_and_caps() -> None:
    initial = ["a", "b", "a", "c"]
    sub_hits = [[_hit("b", 9), _hit("x", 8), _hit("y", 7)], [_hit("y", 5), _hit("z", 4)]]
    # y appears in both lists, so RRF puts it ahead of x.
    assert merge_candidates(initial, sub_hits, max_size=10) == ["a", "b", "c", "y", "x", "z"]
    assert merge_candidates(initial, sub_hits, max_size=4) == ["a", "b", "c", "y"]
    assert merge_candidates(initial, sub_hits, max_size=2) == ["a", "b", "c"]
    assert merge_candidates(initial, [], max_size=10) == ["a", "b", "c"]


# ---------------------------------------------------------------- LLM call


def test_prompt_contains_only_query_and_top3_texts() -> None:
    messages = build_escalation_messages("QUERY", ["p1", "p2", "p3", "p4"])
    user = str(messages[1].get("content"))
    assert "QUERY" in user and "p3" in user and "p4" not in user
    assert "pony" not in str(messages[0].get("content")).lower()


def test_clean_sub_queries_drops_duplicates_restatements_and_caps() -> None:
    raw = ["  one   thing ", "ONE thing", "", "The Query", "two", "three", "four"]
    assert clean_sub_queries(raw, "the query") == ("one thing", "two", "three")


def _llm_spec() -> LLMModelSpec:
    return LLMModelSpec(
        provider="openai",
        model_id="fake-llm",
        input_cost_per_million_tokens_usd=1.0,
        cached_input_cost_per_million_tokens_usd=0.1,
        output_cost_per_million_tokens_usd=10.0,
    )


class _FakeOpenAI:
    def __init__(self, output: SubQueryOutput | None) -> None:
        self.kwargs: list[dict[str, Any]] = []
        message = SimpleNamespace(parsed=output)
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
        )
        self._response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs: Any) -> Any:
        self.kwargs.append(kwargs)
        return self._response


def test_openai_generator_parses_and_flags_unusable_output(tmp_path: Path) -> None:
    good = _FakeOpenAI(SubQueryOutput(diagnosis=" d ", sub_queries=["a", "b"]))
    plan = OpenAISubQueryGenerator(_llm_spec(), client=good).generate("q", ["p"])
    assert (plan.diagnosis, plan.sub_queries, plan.fallback_used) == ("d", ("a", "b"), False)
    assert (plan.input_tokens, plan.cached_input_tokens, plan.output_tokens) == (100, 40, 20)

    bad = _FakeOpenAI(SubQueryOutput(diagnosis="d", sub_queries=["same", "SAME"]))
    generator = OpenAISubQueryGenerator(_llm_spec(), client=bad)
    with ArtifactCache(tmp_path / "c.sqlite3") as cache:
        cached = CachedSubQueryGenerator(generator, cache)
        for expected_calls in (1, 0):  # an unusable output is not resampled on replay
            plans, fresh = cached.generate_many([("q", ["p"])])
            assert plans[0].fallback_used and len(fresh) == expected_calls


@pytest.mark.parametrize(("code", "expected_calls"), [("credit_balance_exhausted", 1), (None, 2)])
def test_out_of_credit_fails_fast_but_rate_limit_retries(
    code: str | None, expected_calls: int
) -> None:
    client = _FakeOpenAI(None)
    calls: list[int] = []

    def _raise(**_: Any) -> Any:
        calls.append(1)
        response = httpx2.Response(429, request=httpx2.Request("POST", "https://example.com"))
        raise openai.RateLimitError("429", response=response, body={"code": code})

    client.chat.completions.parse = _raise
    spec = _llm_spec().model_copy(update={"max_retries": 1})
    generator = OpenAISubQueryGenerator(spec, client=client, sleep_fn=lambda _: None)
    with pytest.raises(openai.RateLimitError):
        generator.generate("q", ["p"])
    assert len(calls) == expected_calls


# ---------------------------------------------------------------- Accounting


def test_rescue_regression_counts_only_escalated_strict_changes() -> None:
    base, escalated = _arm([0.5, 0.5, 0.5, 0.5]), _arm([0.6, 0.4, 0.5, 0.9])
    mask = np.array([True, True, True, False])
    rescued, regressed = rescued_regressed(base, escalated, mask)
    assert rescued.tolist() == [True, False, False, False]
    assert regressed.tolist() == [False, True, False, False]
    assert route(base, escalated, mask).ndcg.tolist() == [0.6, 0.4, 0.5, 0.5]


def test_sweep_endpoints_pareto_and_dev_only_selection() -> None:
    signals = [ConfidenceSignals(top1_score=s, score_margin=0.1) for s in (0.1, 0.3, 0.5, 0.7)]
    base = _arm([0.0, 0.5, 0.5, 0.5], latency=10)
    escalated = _arm([1.0, 0.0, 0.0, 1.0], latency=100, cost=0.01)
    dev, test = np.array([0, 1]), np.array([2, 3])
    points, masks = sweep_thresholds(
        signals, base, escalated,
        top1_grid=[0.0, 0.2, 0.4, 1.01], margin_grid=[0.0], dev_idx=dev, test_idx=test,
    )
    assert [p.escalated_queries for p in points] == [0, 1, 2, 4]
    assert points[0].latency.p95_ms == 10 and points[0].incremental_cost_per_query_usd == 0.0
    assert (points[3].rescued_queries, points[3].regressed_queries) == (2, 2)
    assert points[1].random_gate_expected_ndcg == pytest.approx(0.375 + 0.25 * 0.125)
    assert [p.pareto_optimal for p in points] == [True, True, False, False]
    assert select_on_dev(base, escalated, masks, dev) == 1
    # Changing test-half outcomes must not change the choice.
    shuffled = _arm([1.0, 0.0, 9.0, 9.0])
    assert select_on_dev(base, shuffled, masks, dev) == 1
    assert escalation_mask(signals, GateThresholds(top1=0.4)).tolist() == [True, True, False, False]


def test_random_gate_escalates_same_count_and_is_deterministic() -> None:
    base, escalated = _arm([0.0] * 10), _arm([1.0] * 10)
    mask = np.array([True] * 3 + [False] * 7)
    idx = np.arange(10)
    control = random_gate_control(base, escalated, mask, "all", idx, seeds=20)
    assert control.escalated_queries == 3
    assert control.mean_ndcg_at_10 == pytest.approx(0.3)
    assert control == random_gate_control(base, escalated, mask, "all", idx, seeds=20)


def test_signal_summary_splits_at_maximum_when_median_is_saturated() -> None:
    signals = [ConfidenceSignals(top1_score=s, score_margin=0.1) for s in (0.1, 0.8, 0.9)]
    top1 = summarize_signals(signals, np.array([0.2, 1.0, 1.0]), None)[0]
    assert top1.at_median_counts_as_above and top1.n_above_median == 2
    assert top1.auc_above_median == 1.0


def test_hub_resolution_prefers_configured_unit() -> None:
    gold = [["a", "b"], ["b"]]
    assert resolve_hub(gold, None) == ("b", 2)
    assert resolve_hub(gold, "a") == ("a", 1)


def test_hub_check_removes_hub_from_rankings_and_gold() -> None:
    check = hub_check(
        "x", [["hub", "a"], ["hub", "b"]], [["hub", "a"], ["hub"]], "hub", 2, "all", np.arange(2)
    )
    assert check.rank1_is_hub_rate == 1.0
    assert check.ndcg_at_10_without_hub == 1.0
    assert check.n_queries_without_hub == 1
    values, kept = hub_free_ndcg([["hub", "a"], ["hub", "b"]], [["hub", "a"], ["hub"]], "hub")
    assert values.tolist() == [1.0, 0.0] and kept.tolist() == [0]


# ---------------------------------------------------------------- End to end with fakes


class _SubQuerySparseEncoder(_FakeLearnedSparseEncoder):
    """Only an 'evidence' sub-query can lexically reach the deep gold Chunk."""

    def encode(self, texts: Sequence[str], input_type: Any) -> list[SparseVectorData]:
        vectors = super().encode(texts, input_type)
        return [
            SparseVectorData(indices=(2,), values=(5.0,))
            if input_type == "query" and "evidence" in text
            else vector
            for text, vector in zip(texts, vectors, strict=True)
        ]


class _CountingGenerator:
    def __init__(self, spec: LLMModelSpec) -> None:
        self.model_spec = spec
        self.calls: list[str] = []

    def generate(self, query_text: str, weak_hit_texts: Sequence[str]) -> SubQueryPlan:
        assert len(weak_hit_texts) == 3
        self.calls.append(query_text)
        return SubQueryPlan(
            diagnosis="missing evidence",
            sub_queries=(f"evidence for {query_text}", "filler"),
            input_tokens=1000,
            output_tokens=100,
            latency_ms=50.0,
        )


def _slice() -> BenchmarkSlice:
    texts = {f"d{i:02d}": f"HIGH_FIRST_STAGE distractor {i}" for i in range(14)}
    texts["easy"] = "HIGH_FIRST_STAGE GOLDEN_EVIDENCE easy"
    texts["near"] = "HIGH_FIRST_STAGE NEAR_MISS"
    texts["zdeep"] = "DEEP_GOLDEN GOLDEN_EVIDENCE"
    documents = tuple(
        Document(
            doc_id=key,
            content=text,
            chunks=(Chunk(chunk_id=key, doc_id=key, original_index=0, content=text),),
        )
        for key, text in texts.items()
    )
    queries = tuple(
        Query(query_id=f"q{i}", text=f"question {i}", golden_relevance_units=("zdeep",))
        for i in range(4)
    )
    return BenchmarkSlice(
        slice_id="direct-codebase",
        name="Fake",
        relevance_unit="chunk",
        corpus=Corpus(slice_id="direct-codebase", documents=documents),
        queries=queries,
    )


def _registry(tmp_path: Path) -> RegistryConfig:
    path = _write_test_registry(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + _V5_TOML, encoding="utf-8")
    return load_registry(path)


def _run(registry: RegistryConfig, **kwargs: Any) -> tuple[RunResult, dict[str, Any], Path]:
    fakes = {
        "contextualized_embedder": _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4")),
        "sparse_encoder": _SubQuerySparseEncoder(registry.get_sparse_encoder("splade-pp")),
        "reranker": _CountingFakeReranker(registry.get_reranker("rerank-3")),
        "sub_query_generator": _CountingGenerator(registry.get_llm_model("fake-llm")),
    }
    result, path = run_stage_v5(
        registry,
        benchmark_slice=_slice(),
        token_counter=_word_counter,
        auto_approve=True,
        **fakes,
        **kwargs,
    )
    return result, fakes, path


def test_sweep_escalates_each_query_once_and_replays_without_calls(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    result, fakes, path = _run(registry)
    report = result.escalation
    assert report is not None
    # One LLM call per Query even though no Query can become "confident" at top1 >= 1.01.
    assert sorted(fakes["sub_query_generator"].calls) == [f"question {i}" for i in range(4)]
    assert report.max_hops == 1
    assert report.call_stats.llm_external_calls == 4
    # Two V4a depths plus exactly one final rerank per Query.
    assert len(fakes["reranker"].calls) == 4 * 3
    assert all(t.merged_pool_size <= 17 and t.new_candidates > 0 for t in report.traces)
    everything = next(p for p in report.sweep if p.thresholds.top1 == 1.01)
    nothing = report.sweep[0]
    assert (nothing.escalation_rate, everything.escalation_rate) == (0.0, 1.0)
    assert everything.latency.p50_ms > nothing.latency.p50_ms + 50
    assert report.llm_estimated_cost_usd == pytest.approx(4 * (0.001 + 0.001))

    replay, fakes2, _ = _run(registry)
    assert replay.escalation is not None
    stats = replay.escalation.call_stats
    assert stats.llm_external_calls == stats.rerank_external_calls == 0
    assert stats.embedding_external_calls == stats.search_executions == 0
    assert replay.actual_run_cost_usd == 0.0
    assert fakes2["sub_query_generator"].calls == [] and fakes2["reranker"].calls == []
    assert replay.metrics == result.metrics

    # The record loads in the analysis module; the label-using oracle must not be a system there.
    loaded = load_slice(path.parent, "direct-codebase")
    keys = [system.mode_key for system in loaded.systems]
    assert keys == ["hybrid_baseline", "rerank@10", "rerank@14", "escalate-all", "gated"]


def test_compare_with_rerank_only_uses_default_v4a_records_only(tmp_path: Path) -> None:
    result, _, path = _run(_registry(tmp_path))
    assert result.mode_comparisons is not None
    rerank_modes = [m for m in result.mode_comparisons if m.mode == "rerank"]
    v4a = result.model_copy(
        update={"stage": "v4a", "escalation": None, "mode_comparisons": rerank_modes}
    )
    for name in ("v4a_direct-codebase_depths10_14", "v4a_direct-codebase_rerank-3-lite"):
        (path.parent / f"{name}.json").write_text(v4a.model_dump_json(), encoding="utf-8")
    payload = compare_with_rerank_only(path.parent, "direct-codebase")
    rows = payload["comparisons"]
    assert isinstance(rows, list)
    assert {row["b_file"] for row in rows} == {"v4a_direct-codebase_depths10_14.json"}
    assert len(rows) == 2 * 2 * 2  # two arms, two depths, all/test
    assert all(row["a_cost_per_query_usd"] > 0 for row in rows)
    # The only gold unit is the hub here, so nothing is left to score without it.
    assert all(row["without_hub_ndcg_at_9"] is None for row in rows)


def test_rescued_query_is_counted(tmp_path: Path) -> None:
    result, _, _ = _run(_registry(tmp_path), gate_top1=1.01)
    assert result.escalation is not None
    trace = result.escalation.traces[0]
    assert trace.base_ndcg_at_10 == 0.0 and (trace.escalated_ndcg_at_10 or 0) > 0
    assert result.escalation.rescued_queries == ["q0", "q1", "q2", "q3"]
    assert result.escalation.regressed_queries == []


def test_confident_queries_make_no_extra_calls(tmp_path: Path) -> None:
    result, fakes, _ = _run(_registry(tmp_path), gate_top1=0.0, gate_margin=0.0)
    assert result.escalation is not None
    assert fakes["sub_query_generator"].calls == []
    assert len(fakes["reranker"].calls) == 4  # the first pass only
    assert result.escalation.escalation_rate == 0.0
    assert result.escalation.incremental_cost_per_query_usd == 0.0
    for trace, row in zip(result.escalation.traces, result.per_query, strict=True):
        assert row.latency_ms == trace.base_latency_ms


def test_cost_guard_and_estimate(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    with pytest.raises(IngestionAbortedError):
        run_stage_v5(
            registry,
            benchmark_slice=_slice(),
            contextualized_embedder=_FakeContextualizedEmbedder(registry.get_model("fake-ctx-4")),
            sparse_encoder=_SubQuerySparseEncoder(registry.get_sparse_encoder("splade-pp")),
            reranker=_CountingFakeReranker(registry.get_reranker("rerank-3")),
            token_counter=_word_counter,
        )
    _, fakes, _ = _run(registry)
    estimate = estimate_stage_v5_cost(
        registry,
        benchmark_slice=_slice(),
        token_counter=_word_counter,
        contextualized_embedder=fakes["contextualized_embedder"],
        sparse_encoder=fakes["sparse_encoder"],
        reranker=fakes["reranker"],
    )
    assert estimate.exact and not estimate.has_paid_work
    assert estimate.llm_cache_hits == 4


def test_cli_rejects_gate_options_outside_v5() -> None:
    result = CliRunner().invoke(app, ["run", "--stage", "v4a", "--gate-top1", "0.5"])
    assert result.exit_code != 0


# ---------------------------------------------------------------- Committed records


@pytest.mark.parametrize("path", sorted(RESULTS_DIR.rglob("v5_*.json")), ids=lambda p: p.stem)
def test_recorded_v5_runs_match_official_pytrec_eval(path: Path) -> None:
    record = RunResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert record.escalation is not None and record.mode_comparisons is not None
    ids = [row.query_id for row in record.per_query]
    dev, test = split_dev_test(ids)
    assert record.escalation.dev_query_ids and set(record.escalation.dev_query_ids) == set(dev)
    assert set(record.escalation.test_query_ids) == set(test)
    for mode in record.mode_comparisons:
        qrel = {r.query_id: dict.fromkeys(r.golden_relevance_units, 1) for r in mode.per_query}
        run = {
            r.query_id: {u: 100.0 - i for i, u in enumerate(r.retrieved_relevance_units)}
            for r in mode.per_query
        }
        scores = pytrec_eval.RelevanceEvaluator(
            qrel, {"ndcg_cut.10", "recall.1,5,10", "recip_rank", "success.1"}
        ).evaluate(run)
        for field, measure in {
            "ndcg_at_10": "ndcg_cut_10",
            "recall_at_1": "recall_1",
            "hit_at_1": "success_1",
            "recall_at_5": "recall_5",
            "recall_at_10": "recall_10",
            "mrr_at_10": "recip_rank",
        }.items():
            official = sum(row[measure] for row in scores.values()) / len(scores)
            assert getattr(mode.metrics, field) == pytest.approx(official, abs=1e-9), field
