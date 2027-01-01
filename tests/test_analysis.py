from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from contextual_retrieval.analysis import (
    PairSpec,
    System,
    analyze_slice,
    bootstrap_mean_ci,
    concentration_diagnostics,
    holm_adjust,
    load_slice,
    main,
    paired_comparison,
    popularity_ranking,
    run,
    select_family,
    sign_flip_p_value,
    split_dev_test,
)
from contextual_retrieval.domain import (
    EmbeddingStats,
    FusionConfig,
    LatencyMetrics,
    ModeEvaluation,
    QueryRanking,
    RetrievalMode,
    RunResult,
)
from contextual_retrieval.evaluation import evaluate_rankings

QUERY_IDS = [f"q{i}" for i in range(40)]
LATENCY = LatencyMetrics(p50_ms=1.0, p95_ms=1.0, mean_ms=1.0)
RRF = FusionConfig(strategy="rrf")


def _gold(query_id: str) -> tuple[str, ...]:
    # "common" is gold everywhere; each query also has one private gold unit.
    return ("common", f"own-{query_id}")


def _rankings(hit_ids: set[str], *, rank: int = 1) -> list[QueryRanking]:
    rankings = []
    for query_id in QUERY_IDS:
        filler = [f"junk-{query_id}-{i}" for i in range(10)]
        if query_id in hit_ids:
            filler[rank - 1] = f"own-{query_id}"
        rankings.append(
            QueryRanking(
                query_id=query_id,
                retrieved_relevance_units=tuple(filler),
                golden_relevance_units=_gold(query_id),
                latency_ms=1.0,
            )
        )
    return rankings


def _mode(
    mode: RetrievalMode,
    hit_ids: set[str],
    *,
    pool: int = 50,
    fusion: FusionConfig | None = None,
    reranker: str | None = None,
    with_per_query: bool = True,
) -> ModeEvaluation:
    metrics, _, per_query = evaluate_rankings(_rankings(hit_ids))
    return ModeEvaluation(
        mode=mode,
        label=mode,
        candidate_pool_size=pool,
        metrics=metrics,
        latency=LATENCY,
        index_memory_mb=1.0,
        fusion_config=fusion,
        reranker_model=reranker,
        per_query=per_query if with_per_query else [],
    )


def _write(
    directory: Path,
    name: str,
    stage: str,
    hit_ids: set[str],
    *,
    slice_id: str = "toy",
    modes: list[ModeEvaluation] | None = None,
    **extra: object,
) -> None:
    metrics, latency, per_query = evaluate_rankings(_rankings(hit_ids))
    record = RunResult(
        stage=stage,
        slice_id=slice_id,
        slice_name=slice_id,
        relevance_unit="chunk",
        embedding_model="toy-embed",
        dimensions=8,
        corpus_documents=1,
        corpus_chunks=1,
        query_count=len(per_query),
        top_k=10,
        metrics=metrics,
        latency=latency,
        index_memory_mb=1.0,
        embedding_stats=EmbeddingStats(),
        estimated_api_cost_usd=0.0,
        actual_run_cost_usd=0.0,
        timestamp_utc="2027-01-01T00:00:00Z",
        per_query=per_query,
        mode_comparisons=modes,
        **extra,  # type: ignore[arg-type]
    )
    (directory / name).write_text(record.model_dump_json(), encoding="utf-8")


def _hits(stop: int, start: int = 0) -> set[str]:
    return set(QUERY_IDS[start:stop])


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    _write(tmp_path, "v0_toy.json", "v0", _hits(4))
    _write(tmp_path, "v1_toy.json", "v1", _hits(10))
    _write(tmp_path, "v2_toy.json", "v2", _hits(12))
    _write(
        tmp_path,
        "v3a_toy.json",
        "v3a",
        _hits(20),
        modes=[
            _mode("dense", _hits(12)),
            _mode("bm25s", _hits(8)),
            _mode("rrf", _hits(20), fusion=RRF),
            _mode("linear", _hits(14), fusion=FusionConfig(strategy="linear")),
        ],
        retrieval_mode="rrf",
        sparse_encoder="bm25s",
        fusion_config=RRF,
        candidate_pool_size=50,
    )
    _write(
        tmp_path,
        "v4a_toy.json",
        "v4a",
        _hits(32),
        modes=[
            _mode("hybrid_baseline", _hits(20), fusion=RRF),
            _mode("rerank", _hits(26), pool=20, fusion=RRF, reranker="toy-rerank"),
            _mode("rerank", _hits(32), pool=50, fusion=RRF, reranker="toy-rerank"),
        ],
        retrieval_mode="rerank",
        sparse_encoder="bm25s",
        fusion_config=RRF,
        candidate_pool_size=50,
        reranker_model="toy-rerank",
    )
    # A record for another slice whose id shares the prefix must not leak in.
    _write(tmp_path, "v0_toy-official.json", "v0", _hits(2), slice_id="toy-official")
    (tmp_path / "v9_toy.json").write_text("{not json", encoding="utf-8")
    return tmp_path


def test_non_default_dense_stage_gets_its_own_label(results_dir: Path) -> None:
    _write(
        results_dir,
        "v3a_toy_dense-v0.json",
        "v3a",
        _hits(9),
        modes=[_mode("dense", _hits(4)), _mode("rrf", _hits(9), fusion=RRF)],
        retrieval_mode="rrf",
        dense_stage="v0",
    )
    labels = [s.label for s in load_slice(results_dir, "toy").systems]
    assert "v3a[dense-v0]/rrf" in labels and "v3a/rrf" in labels
    assert len(labels) == len(set(labels))


def _system(label: str, values: dict[str, float]) -> System:
    return System(
        label=label,
        stage="v3a",
        source_file="synthetic.json",
        mode="rrf",
        mode_key=label,
        is_hybrid=True,
        is_reranked=False,
        is_headline=False,
        sparse_encoder=None,
        fusion_strategy=None,
        reranker_model=None,
        candidate_pool_size=None,
        compression_config_id=None,
        aggregate={"ndcg_at_10": float(np.mean(list(values.values())))},
        per_query={
            qid: {"ndcg_at_10": v, "recall_at_10": v, "mrr_at_10": v, "recall_at_1": v}
            for qid, v in values.items()
        },
    )


def test_bootstrap_ci_brackets_mean_and_is_deterministic() -> None:
    values = np.random.default_rng(0).uniform(0.0, 1.0, size=200)
    mean, low, high = bootstrap_mean_ci(values, resamples=2000, seed=7)
    assert mean == pytest.approx(float(values.mean()))
    assert low < mean < high
    # Width should be near 2 * 1.96 * standard error for a well-behaved sample.
    expected = 2 * 1.96 * float(values.std(ddof=1)) / np.sqrt(values.size)
    assert high - low == pytest.approx(expected, rel=0.15)
    assert bootstrap_mean_ci(values, resamples=2000, seed=7) == (mean, low, high)


def test_bootstrap_ci_of_constant_sample_is_degenerate() -> None:
    assert bootstrap_mean_ci([0.25] * 30, resamples=500) == pytest.approx((0.25, 0.25, 0.25))
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])


def test_paired_comparison_of_identical_systems() -> None:
    values = {qid: i / 40.0 for i, qid in enumerate(QUERY_IDS)}
    result = paired_comparison(_system("a", values), _system("b", values), resamples=1000)
    assert result is not None
    assert result.diff == 0.0
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    assert result.p_value == 1.0
    assert not result.ci_excludes_zero


def test_paired_comparison_detects_consistent_gain_and_uses_shared_queries() -> None:
    base = {qid: 0.2 + 0.01 * (i % 5) for i, qid in enumerate(QUERY_IDS)}
    better = {qid: v + 0.1 + 0.01 * (i % 3) for i, (qid, v) in enumerate(base.items())}
    better.pop("q0")
    result = paired_comparison(_system("better", better), _system("base", base), resamples=2000)
    assert result is not None
    assert result.n_queries == len(QUERY_IDS) - 1
    assert result.diff == pytest.approx(result.mean_a - result.mean_b)
    assert result.ci_low > 0.0
    assert result.p_value < 0.01


def test_sign_flip_p_value_is_symmetric_and_large_for_noise() -> None:
    diffs = np.random.default_rng(3).normal(0.0, 1.0, size=60)
    p = sign_flip_p_value(diffs, resamples=2000)
    assert p == pytest.approx(sign_flip_p_value(-diffs, resamples=2000))
    assert p > 0.05


def test_holm_adjust_is_monotone_and_capped() -> None:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.6, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []


def test_split_is_deterministic_disjoint_balanced_and_order_independent() -> None:
    dev, test = split_dev_test(QUERY_IDS, seed=0)
    assert (dev, test) == split_dev_test(list(reversed(QUERY_IDS)), seed=0)
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(QUERY_IDS)
    assert len(dev) == len(test) == len(QUERY_IDS) // 2
    assert split_dev_test(QUERY_IDS, seed=1) != (dev, test)
    odd_dev, odd_test = split_dev_test(QUERY_IDS[:7])
    assert (len(odd_dev), len(odd_test)) == (4, 3)


def test_dev_selected_winner_differs_from_all_selected_winner() -> None:
    dev, test = split_dev_test(QUERY_IDS)
    # "lucky" shines on test only, so it wins on all queries but not on dev.
    steady = _system("steady", {qid: 0.5 for qid in QUERY_IDS})
    lucky = _system("lucky", {qid: (0.4 if qid in dev else 0.9) for qid in QUERY_IDS})
    weak = _system("weak", {qid: 0.1 for qid in QUERY_IDS})
    selection = select_family("toy", "toy", [weak, lucky, steady], dev, test, resamples=500)
    assert selection is not None
    assert selection.all_winner == "lucky"
    assert selection.all_winner_all_mean == pytest.approx(0.65)
    assert selection.dev_winner == "steady"
    assert selection.dev_winner_test_mean == pytest.approx(0.5)
    assert not selection.same_winner
    assert selection.optimism == pytest.approx(0.15)
    assert 0.0 <= selection.split_agreement <= 1.0
    assert select_family("solo", "toy", [steady], dev, test) is None


def test_popularity_prior_ranking_and_scores() -> None:
    gold = {qid: _gold(qid) for qid in QUERY_IDS}
    dev, test = split_dev_test(QUERY_IDS)
    ranking = popularity_ranking(gold, QUERY_IDS)
    assert ranking[0] == "common"
    assert len(ranking) == 10
    assert ranking[1:] == sorted(f"own-{qid}" for qid in QUERY_IDS)[:9]  # ties by unit id

    result = concentration_diagnostics(gold, dev, test, resamples=500)
    assert result is not None
    assert result.unique_gold_units == len(QUERY_IDS) + 1
    assert result.gold_per_query_mean == pytest.approx(2.0)
    assert (result.gold_per_query_min, result.gold_per_query_max) == (2, 2)
    # "common" at rank 1 with two gold units: DCG 1 / IDCG (1 + 1/log2(3)).
    floor = 1.0 / (1.0 + 1.0 / np.log2(3.0))
    honest = result.prior_honest
    assert honest is not None
    assert honest.ndcg_at_10 == pytest.approx(floor)
    assert honest.recall_at_10 == pytest.approx(0.5)
    assert honest.n_queries == len(test)
    assert set(honest.ranking[1:]) <= {f"own-{qid}" for qid in dev}
    # Fitting on the scored queries lets the prior memorise nine private units.
    assert result.prior_optimistic.ndcg_at_10 > honest.ndcg_at_10
    assert concentration_diagnostics({}, [], []) is None


def test_load_slice_flattens_modes_with_stable_labels(results_dir: Path) -> None:
    loaded = load_slice(results_dir, "toy")
    assert [s.label for s in loaded.systems] == [
        "v0",
        "v1",
        "v2",
        "v3a/dense",
        "v3a/bm25s",
        "v3a/rrf",
        "v3a/linear",
        "v4a[toy-rerank over bm25s]/hybrid_baseline",
        "v4a[toy-rerank over bm25s]/rerank@20",
        "v4a[toy-rerank over bm25s]/rerank@50",
    ]
    assert "v0_toy-official.json" not in loaded.files
    assert any("v9_toy.json" in item for item in loaded.skipped)
    by_label = loaded.by_label()
    assert by_label["v3a/rrf"].is_hybrid and by_label["v3a/rrf"].is_headline
    assert not by_label["v3a/bm25s"].is_hybrid
    assert by_label["v4a[toy-rerank over bm25s]/rerank@50"].is_headline
    assert not by_label["v4a[toy-rerank over bm25s]/rerank@20"].is_headline
    assert len(loaded.gold) == len(QUERY_IDS)


def test_analyze_slice_default_pairs_and_families(results_dir: Path) -> None:
    analysis, _ = analyze_slice(results_dir, "toy", resamples=500)
    assert analysis.baseline == "v0"
    assert analysis.stages_missing == ["v3b", "v3c", "v4b"]
    pairs = {(p.a, p.b): p for p in analysis.pairs}
    rerank50 = "v4a[toy-rerank over bm25s]/rerank@50"
    assert ("v2", "v1") in pairs
    assert ("v3a/rrf", "v3a/dense") in pairs
    assert ("v3a/bm25s", "v3a/dense") not in pairs
    assert (rerank50, "v4a[toy-rerank over bm25s]/hybrid_baseline") in pairs
    assert (rerank50, "v3a/rrf") in pairs  # best non-reranked system
    assert "vs V0" in pairs[(rerank50, "v0")].reason
    assert pairs[(rerank50, "v0")].ci_low > 0.0
    assert all(p.p_holm >= p.p_value for p in analysis.pairs)

    kinds = {s.kind: s for s in analysis.selections}
    assert {"rerank_depth", "fusion_mode", "best_first_stage", "best_overall"} <= set(kinds)
    assert kinds["rerank_depth"].all_winner == rerank50
    assert len(kinds["fusion_mode"].candidates) == 2
    for summary in analysis.systems:
        assert summary.ci_available
        assert summary.ndcg_at_10_ci_low is not None and summary.ndcg_at_10_ci_high is not None
        assert summary.ndcg_at_10_ci_low <= summary.ndcg_at_10 <= summary.ndcg_at_10_ci_high


def test_mode_without_per_query_is_listed_without_ci(tmp_path: Path) -> None:
    _write(tmp_path, "v0_toy.json", "v0", _hits(4))
    _write(
        tmp_path,
        "v3a_toy.json",
        "v3a",
        _hits(20),
        modes=[
            _mode("dense", _hits(12)),
            _mode("rrf", _hits(20), fusion=RRF, with_per_query=False),
        ],
        retrieval_mode="rrf",
    )
    analysis, _ = analyze_slice(tmp_path, "toy", resamples=200)
    summary = {s.label: s for s in analysis.systems}["v3a/rrf"]
    assert not summary.ci_available
    assert summary.ndcg_at_10_ci_low is None
    assert summary.ndcg_at_10 > 0.0
    assert all("v3a/rrf" not in (p.a, p.b) for p in analysis.pairs)
    assert any("v3a/rrf" in warning for warning in analysis.warnings)


def test_run_writes_reports_and_cross_slice_table(results_dir: Path, tmp_path: Path) -> None:
    _write(results_dir, "v2_toy-official.json", "v2", _hits(3), slice_id="toy-official")
    out = tmp_path / "out"
    analysis, md_path, json_path = run(
        results_dir,
        "toy-official",
        compare_slice="toy",
        output_dir=out,
        pairs=[PairSpec("v2", "nope", "requested")],
        resamples=300,
    )
    assert md_path == out / "analysis_toy-official.md"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["slice_id"] == "toy-official"
    assert [s["label"] for s in payload["systems"]] == ["v0", "v2"]
    rows = {r.key: r for r in analysis.cross_slice}
    assert rows["v2"].old_ndcg > rows["v2"].new_ndcg
    assert rows["v2"].old_rel_vs_v0 == pytest.approx(2.0)  # 12 hits vs 4 hits
    assert rows["v2"].new_rel_vs_v0 == pytest.approx(0.5)  # 3 hits vs 2 hits
    assert rows["v2"].verdict.startswith("does not survive")
    assert [r.kind for r in analysis.cross_slice] == ["same label", "same label"]
    assert [(r.a, r.b) for r in analysis.cross_slice_pairs] == [("v2", "v0")]
    assert analysis.cross_slice_pairs[0].old_diff > analysis.cross_slice_pairs[0].new_diff
    assert any("nope" in warning for warning in analysis.warnings)
    text = md_path.read_text(encoding="utf-8")
    assert "Label concentration" in text and "Old (`toy`) vs new (`toy-official`)" in text


def test_main_handles_missing_slice(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--slice", "absent", "--results-dir", str(tmp_path), "--resamples", "100"])
    assert code == 1
    assert "0 records" in capsys.readouterr().out
    assert (tmp_path / "analysis_absent.md").exists()


def test_v4b_is_paired_with_hosted_reranker_over_the_same_first_stage(results_dir: Path) -> None:
    def write_v4b(name: str, first_stage: set[str], model: str) -> None:
        _write(
            results_dir,
            name,
            "v4b",
            _hits(36),
            modes=[
                _mode("hybrid_baseline", first_stage, fusion=RRF),
                _mode("rerank", _hits(36), pool=50, fusion=RRF, reranker=model),
            ],
            retrieval_mode="rerank",
            sparse_encoder="bm25s",
            fusion_config=RRF,
            candidate_pool_size=50,
            reranker_model=model,
        )

    write_v4b("v4b_toy.json", _hits(20), "toy-llm")
    write_v4b("v4b_toy_other-pool.json", _hits(5), "other-llm")
    analysis, _ = analyze_slice(results_dir, "toy", resamples=200)
    matched = [(p.a, p.b) for p in analysis.pairs if "same pool and depth" in p.reason]
    # Depth 20 and the record with a different first stage are not comparable, so not paired.
    assert matched == [
        ("v4b[toy-llm over bm25s]/rerank@50", "v4a[toy-rerank over bm25s]/rerank@50")
    ]
    assert "v4b" in analysis.stages_found
