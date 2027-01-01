from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from contextual_retrieval.analysis import split_dev_test
from contextual_retrieval.answer_quality import (
    ARMS,
    DEFAULT_PLANS,
    AnswerQualityResult,
    ArmAnswer,
    ArmName,
    PreferenceRecord,
    PreferenceVerdict,
    QueryComparison,
    RecordArm,
    SlicePlan,
    StudyConfig,
    Verdict,
    blind_labels,
    judge_agreement,
    load_reference_answers,
    paired_summary,
    position_bias,
    quadratic_kappa,
    resolve_preference,
    result_json,
    run_study,
    sample_queries,
    seeded_order,
    sign_test_p,
    wins_needed,
)
from contextual_retrieval.answer_quality_cli import estimate_cost
from contextual_retrieval.answer_quality_llm import (
    CachedCompleter,
    LLMOutput,
    LLMRequest,
)
from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    Corpus,
    Document,
    Query,
    QueryEvaluation,
)
from contextual_retrieval.registry import RegistryConfig, load_registry

N_QUERIES = 24
QUERY_IDS = [f"q_{i:04d}" for i in range(N_QUERIES)]


@dataclass(frozen=True)
class FakeArm(RecordArm):
    ids: dict[str, list[str]] = field(default_factory=dict)
    ndcg: dict[str, float] = field(default_factory=dict)

    def rows(self, results_dir: Path) -> dict[str, QueryEvaluation]:
        return {
            q: QueryEvaluation(
                query_id=q,
                golden_relevance_units=[f"gold-{q}"],
                retrieved_relevance_units=ids,
                ndcg_at_10=self.ndcg.get(q, 0.0),
                recall_at_5=0.0,
                recall_at_10=0.0,
                mrr_at_10=0.0,
                latency_ms=0.0,
            )
            for q, ids in self.ids.items()
        }


def _slice() -> BenchmarkSlice:
    contents = {f"noise-{i}": f"noise passage {i}" for i in range(4)}
    contents |= {f"gold-{q}": f"gold passage for {q}" for q in QUERY_IDS}
    chunks = tuple(
        Chunk(chunk_id=c, doc_id="d", original_index=i, content=text)
        for i, (c, text) in enumerate(contents.items())
    )
    return BenchmarkSlice(
        slice_id="toy",
        name="toy",
        relevance_unit="chunk",
        corpus=Corpus(
            slice_id="toy", documents=(Document(doc_id="d", content="d", chunks=chunks),)
        ),
        queries=tuple(
            Query(query_id=q, text=f"question {q}", golden_relevance_units=(f"gold-{q}",))
            for q in QUERY_IDS
        ),
    )


class FakeLLM:
    """Answers from the gold passage when given it; the judge scores what the text shows."""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMOutput:
        with self._lock:
            self.requests.append(request)
        if request.schema is None:
            text = "right answer" if "gold passage" in request.user else "wrong answer"
        elif request.schema is PreferenceVerdict:
            first = request.user.split("<first_answer>")[1].split("</first_answer>")[0]
            second = request.user.split("<second_answer>")[1]
            choice = "first" if "right" in first else "second" if "right" in second else "tie"
            text = json.dumps({"justification": "j", "preferred": choice})
        else:
            answer = request.user.split("<answer>")[1]
            score = 5 if "right" in answer else 1
            text = json.dumps({"justification": "j", "score": score})
        return LLMOutput(text=text, finish_reason="stop", input_tokens=100, output_tokens=10)


@pytest.fixture
def registry(tmp_path: Path) -> RegistryConfig:
    base = load_registry()
    queries = tmp_path / "data/raw/toy/q.jsonl"
    queries.parent.mkdir(parents=True)
    queries.write_text(
        "\n".join(
            json.dumps({"query": q, "answer": f"ref {q}" if i % 2 else "N/A"})
            for i, q in enumerate(QUERY_IDS)
        )
    )
    spec = base.get_slice("direct-codebase").model_copy(update={"queries_file": "toy/q.jsonl"})
    return base.model_copy(
        update={"base_dir": tmp_path, "slices": {**base.slices, "toy": spec}}
    )


def _config(*, v5_finds_gold: bool = True) -> StudyConfig:
    noise = {q: ["noise-0", "noise-1"] for q in QUERY_IDS}
    good = {q: [f"gold-{q}", "noise-2"] for q in QUERY_IDS}
    plan = SlicePlan(
        slice_id="toy",
        sample_size=4,
        hardness=FakeArm("h", "toy", ids=noise, ndcg={q: i / 24 for i, q in enumerate(QUERY_IDS)}),
        v0=FakeArm("a", "toy v0", ids=noise),
        rerank=FakeArm("b", "toy rerank", ids=good),
        v5=FakeArm("c", "toy v5", ids=good if v5_finds_gold else noise),
    )
    return StudyConfig(plans=(plan,), top_k=2)


def _run(
    registry: RegistryConfig, llm: FakeLLM, cfg: StudyConfig, tmp_path: Path
) -> tuple[AnswerQualityResult, CachedCompleter]:
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        completer = CachedCompleter(llm, cache)
        return run_study(registry, completer, cfg, load_slice=lambda _: _slice()), completer


# --- sampler --------------------------------------------------------------------------


def test_sampler_is_deterministic_and_uses_only_the_hardness_signal() -> None:
    hardness = {q: i / N_QUERIES for i, q in enumerate(QUERY_IDS)}
    sample = sample_queries(hardness, slice_id="toy", size=4, seed=1)
    again = sample_queries(
        dict(reversed(list(hardness.items()))), slice_id="toy", size=4, seed=1
    )
    other = sample_queries(hardness, slice_id="toy", size=4, seed=2)
    held_out = set(split_dev_test(QUERY_IDS)[1])

    assert sample == again
    assert (sample.hard, sample.control) != (other.hard, other.control)
    assert all(hardness[q] <= sample.hardness_cutoff for q in sample.hard)
    assert set(sample.hard) | set(sample.control) <= held_out
    assert len(set(sample.hard)) == len(set(sample.control)) == 4


def test_sampler_rejects_a_pool_that_is_too_small() -> None:
    with pytest.raises(ValueError, match="hard queries"):
        sample_queries(dict.fromkeys(QUERY_IDS, 0.0), slice_id="toy", size=13, seed=1)


def test_default_hardness_signal_is_not_one_of_the_compared_arms() -> None:
    assert sum(plan.sample_size for plan in DEFAULT_PLANS) == 30
    for plan in DEFAULT_PLANS:
        assert plan.hardness.mode == "bm25s"
        assert "bm25s" not in {plan.v0.mode, plan.rerank.mode, plan.v5.mode}


def test_default_arms_resolve_in_the_committed_records() -> None:
    registry = load_registry()
    results_dir = registry.resolve_path(registry.paths.results_dir)
    for plan in DEFAULT_PLANS:
        ids = [set(a.rows(results_dir)) for a in (plan.hardness, plan.v0, plan.rerank, plan.v5)]
        assert ids[0] and all(other == ids[0] for other in ids)


def test_reference_answers_skip_not_available(registry: RegistryConfig) -> None:
    references = load_reference_answers(registry, "toy")
    assert references["q_0001"] == "ref q_0001"
    assert "q_0000" not in references


# --- blinding -------------------------------------------------------------------------


def test_blind_labels_are_seeded_and_vary_across_queries() -> None:
    labels = blind_labels("q1", 42)
    assert labels == blind_labels("q1", 42)
    assert sorted(labels.values()) == sorted(ARMS)
    assert len({tuple(blind_labels(f"q{i}", 42).values()) for i in range(20)}) > 5


def test_judge_requests_never_reveal_the_arm(registry: RegistryConfig, tmp_path: Path) -> None:
    llm = FakeLLM()
    _run(registry, llm, _config(), tmp_path)
    judged = [r for r in llm.requests if r.schema is not None]
    assert judged
    for request in judged:
        text = json.dumps(request.cache_payload()).lower()
        for leak in ("v0", "v5", "oracle", "rerank", "stage", "escalat", "closed book"):
            assert leak not in text
        assert "noise-" not in text and "gold-q" not in text  # chunk ids are not shown


def test_correctness_judge_does_not_see_the_arms_context(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    llm = FakeLLM()
    _run(registry, llm, _config(), tmp_path)
    for request in llm.requests:
        if "correctness" in request.prompt_version:
            assert "noise passage" not in request.user


def test_preferences_are_judged_in_both_orders(registry: RegistryConfig, tmp_path: Path) -> None:
    llm = FakeLLM()
    result, _ = _run(registry, llm, _config(), tmp_path)
    pairs = [
        r.user.split("<first_answer>")[1] for r in llm.requests if r.schema is PreferenceVerdict
    ]
    assert len(pairs) == 2 * 4
    assert sum("right" in p.split("</first_answer>")[0] for p in pairs) == 4
    summary = next(p for p in result.preferences if (p.a, p.b, p.subset) == ("v5", "v0", "all"))
    assert (summary.wins, summary.ties, summary.losses) == (4, 0, 0)
    same = next(p for p in result.preferences if (p.a, p.b, p.subset) == ("v5", "rerank", "all"))
    assert (same.ties, same.identical_answers) == (4, 4)


@pytest.mark.parametrize(
    ("a_first", "b_first", "outcome"),
    [
        ("first", "second", "a"),
        ("second", "first", "b"),
        ("first", "first", "tie"),
        ("first", "tie", "tie"),
        ("tie", "tie", "tie"),
    ],
)
def test_preference_needs_both_orders(a_first: str, b_first: str, outcome: str) -> None:
    verdicts = [
        PreferenceVerdict.model_validate({"justification": "", "preferred": p})
        for p in (a_first, b_first)
    ]
    assert resolve_preference(verdicts[0], verdicts[1]) == outcome


def test_position_bias_counts_slots_and_flips() -> None:
    def record(x: str, y: str) -> PreferenceRecord:
        return PreferenceRecord.model_validate(
            {
                "a": "v5",
                "b": "v0",
                "identical_answers": False,
                "a_shown_first": {"justification": "", "preferred": x},
                "b_shown_first": {"justification": "", "preferred": y},
                "outcome": "tie",
            }
        )

    choices = [("first", "first"), ("first", "second"), ("tie", "tie")]
    bias = position_bias([record(x, y) for x, y in choices])
    assert bias is not None
    assert (bias.first_slot_chosen, bias.second_slot_chosen, bias.tie_verdicts) == (3, 1, 2)
    assert (bias.order_flips, bias.pairs_judged) == (1, 3)
    assert position_bias([]) is None


# --- aggregation ----------------------------------------------------------------------


def _row(scores: dict[ArmName, int | None], query_id: str = "q") -> QueryComparison:
    return QueryComparison(
        slice_id="toy",
        query_id=query_id,
        samples=["hard"],
        question="",
        correctness_basis="reference",
        reference_answer="r",
        gold_ids=[],
        hardness_score=0.0,
        arms={
            arm: ArmAnswer(
                blind_label="",
                context_ids=[arm],
                ndcg_at_10=None,
                answer=arm,
                finish_reason="stop",
                correctness=[
                    Verdict(score=score, justification=""),
                    Verdict(score=3, justification=""),
                ],
                faithfulness=[],
            )
            for arm, score in scores.items()
        },
    )


def test_paired_summary_counts_and_drops_unusable_verdicts() -> None:
    pairs: list[tuple[int | None, int | None]] = [(5, 1), (4, 2), (3, 3), (1, 2), (None, 5)]
    rows = [_row({"v5": a, "v0": b}) for a, b in pairs]
    summary = paired_summary(
        rows, sample="hard", subset="all", metric="correctness", a="v5", b="v0"
    )
    assert summary is not None
    assert (summary.n, summary.wins, summary.ties, summary.losses) == (4, 2, 1, 1)
    assert summary.mean_diff == pytest.approx(5 / 4)
    assert summary.sign_test_p == pytest.approx(1.0)
    assert summary.primary
    assert (
        paired_summary(rows, sample="hard", subset="all", metric="faithfulness", a="v5", b="v0")
        is None
    )
    mean = paired_summary(
        rows, sample="hard", subset="all", metric="correctness", a="v5", b="v0", passes=(0, 1)
    )
    assert mean is not None and not mean.primary
    assert mean.mean_diff == pytest.approx(5 / 8)


def test_sign_test_is_exact() -> None:
    assert sign_test_p(6, 0) == pytest.approx(2 / 64)
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p(0, 0) == 1.0
    assert wins_needed(5) is None
    assert wins_needed(6) == 6
    assert wins_needed(30) == 21


def test_quadratic_kappa() -> None:
    assert quadratic_kappa([1, 3, 5], [1, 3, 5]) == pytest.approx(1.0)
    assert quadratic_kappa([1, 5], [5, 1]) == pytest.approx(-1.0)
    assert quadratic_kappa([5, 5], [5, 5]) is None


def test_judge_agreement_counts_shared_judgments_once() -> None:
    row = _row({"v5": 3, "rerank": 3, "v0": 1})
    row.arms["rerank"] = row.arms["v5"].model_copy()
    agreement = judge_agreement([row], subset="all", metric="correctness")
    assert agreement is not None
    assert (agreement.n, agreement.exact, agreement.mean_shift) == (2, 0.5, 1.0)


# --- study, cache and dry run ---------------------------------------------------------


def test_study_end_to_end_and_replay_is_identical(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    cfg = _config()
    first, cold = _run(registry, FakeLLM(), cfg, tmp_path)
    replay_llm = FakeLLM()
    second, warm = _run(registry, replay_llm, cfg, tmp_path)

    assert cold.stats.external_calls > 0 and cold.stats.actual_cost_usd > 0
    assert replay_llm.requests == [] and warm.stats.external_calls == 0
    assert result_json(first) == result_json(second)
    primary = [c for c in first.comparisons if c.primary]
    assert len(primary) == 1
    assert (primary[0].wins, primary[0].losses, primary[0].mean_diff) == (4, 0, 4.0)
    row = next(r for r in first.per_query if "hard" in r.samples)
    assert row.arms["none"].faithfulness == [] and row.arms["none"].context_ids == []
    assert row.arms["oracle"].context_ids == row.gold_ids
    assert len(row.arms["v5"].correctness) == 2


def test_equal_contexts_share_one_answer_and_tie(registry: RegistryConfig, tmp_path: Path) -> None:
    result, _ = _run(registry, FakeLLM(), _config(v5_finds_gold=False), tmp_path)
    primary = next(c for c in result.comparisons if c.primary)
    assert (primary.wins, primary.ties, primary.losses) == (0, 4, 0)
    assert primary.identical_contexts == primary.identical_answers == 4


def test_same_model_as_generator_and_judge_is_rejected(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="different models"):
        _run(registry, FakeLLM(), replace(_config(), judge="gpt-6-luna"), tmp_path)


def test_dry_run_calls_nothing_and_counts_uncached_work(
    registry: RegistryConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "contextual_retrieval.answer_quality.load_benchmark_slice", lambda *_: _slice()
    )
    monkeypatch.setattr(
        "contextual_retrieval.answer_quality_cli.make_tiktoken_counter",
        lambda **_: lambda text: len(text.split()),
    )
    cfg = _config()
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        before = estimate_cost(registry, cache, cfg)
        assert before.external_calls > 0 and before.actual_cost_usd > 0
        llm = FakeLLM()
        run_study(registry, CachedCompleter(llm, cache), cfg)
        after = estimate_cost(registry, cache, cfg)
    assert after.external_calls == 0 and after.actual_cost_usd == 0.0


def test_spend_cap_stops_the_run_but_keeps_paid_outputs(tmp_path: Path) -> None:
    spec = load_registry().get_llm_model("gpt-5.2-judge").model_copy(update={"max_concurrency": 1})
    requests = [LLMRequest(spec, "s", f"u{i}", "p") for i in range(5)]
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        with pytest.raises(RuntimeError, match="Spend cap"):
            CachedCompleter(FakeLLM(), cache, max_cost_usd=1e-9).complete_many(requests)
        llm = FakeLLM()
        CachedCompleter(llm, cache).complete_many(requests)
    assert len(llm.requests) < 5


def test_seeded_order_ignores_input_order() -> None:
    assert seeded_order(["a", "b", "c"], 1, "s") == seeded_order(["c", "a", "b"], 1, "s")
