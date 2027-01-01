from __future__ import annotations

import copy
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import pytrec_eval
from test_v4a_reranker import (
    _CountingFakeReranker,
    _FakeContextualizedEmbedder,
    _FakeLearnedSparseEncoder,
    _make_depth_sweep_chunk_slice,
    _word_counter,
    _write_test_registry,
)
from typer.testing import CliRunner

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.cli import app
from contextual_retrieval.domain import Chunk, Query, RunResult
from contextual_retrieval.offload import (
    OffloadedReranker,
    OffloadScoresMissingError,
    build_bundle,
    import_scores,
    model_section,
    score_agreement,
)
from contextual_retrieval.offload_cli import export_candidate_pools
from contextual_retrieval.offload_scorer import (
    SCHEMA_VERSION,
    SCORES_KIND,
    BundleError,
    content_sha256,
    make_batches,
    probability,
    read_json,
    segment_bounds,
    text_sha256,
    validate_bundle,
    validate_scores,
    write_json,
)
from contextual_retrieval.pipeline import run_stage_v4a, run_stage_v4c
from contextual_retrieval.registry import RegistryConfig, RerankerSpec, load_registry
from contextual_retrieval.rerank_compare import build_comparison, render_comparison
from contextual_retrieval.reranker import CachedReranker, create_reranker

ROOT = Path(__file__).resolve().parents[1]
V4C_TOML = """

[stages.v4c]
description = "V4c offloaded reranker"
embedding_model = "fake-ctx-4"
dense_stage = "v2"
sparse_encoder = "splade-pp"
fusion_strategy = "rrf"
candidate_pool_size = 20
reranker_model = "open"
rerank_pool_depths = [10, 20]

[rerankers."open"]
provider = "open_weight"
model_id = "fake/open-reranker"
revision = "abc123"
scoring_recipe = "qwen3-yes-no"
instruction = "find relevant passages"
max_documents = 100
max_tokens_per_pair = 64
"""


@pytest.fixture
def registry(tmp_path: Path) -> RegistryConfig:
    path = _write_test_registry(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + V4C_TOML, encoding="utf-8")
    return load_registry(path)


def _stage_fakes(registry: RegistryConfig) -> dict[str, Any]:
    return {
        "benchmark_slice": _make_depth_sweep_chunk_slice(),
        "contextualized_embedder": _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4")),
        "sparse_encoder": _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp")),
        "token_counter": _word_counter,
    }


def _bundle(spec: RerankerSpec) -> dict[str, Any]:
    shared = "the same passage text"
    pools = [
        (
            Query(query_id=f"q{i}", text=f"question {i}", golden_relevance_units=("c0",)),
            [
                Chunk(chunk_id=f"c{j}", doc_id=f"d{j}", original_index=0, content=text)
                for j, text in enumerate([f"own text {i}", shared, shared, "tail"])
            ],
        )
        for i in range(2)
    ]
    return build_bundle(spec, "toy", [2, 4], {"dense_stage": "v2"}, pools)


def _score(
    bundle: dict[str, Any],
    margin: Callable[[str], float] = lambda text: float(len(text)) / 10.0 - 1.0,
    *,
    device: str = "cpu",
    latency: float = 5.0,
    depths: list[int] | None = None,
) -> dict[str, Any]:
    """Build the file the scorer would write, with a fake scoring function."""
    depths = depths or bundle["pool_depths"]
    rows = []
    for query in bundle["queries"]:
        pool = query["passage_ids"][: depths[-1]]
        rows.append(
            {
                "query_id": query["query_id"],
                "query_sha256": text_sha256(query["text"]),
                "passage_ids": pool,
                "margins": [margin(bundle["passages"][pid]) for pid in pool],
                "tokens": [7] * len(pool),
                "segments": [
                    {"start": start, "end": end, "latency_ms": latency}
                    for start, end in segment_bounds(len(pool), depths)
                ],
            }
        )
    return _sealed(
        {
            "schema_version": SCHEMA_VERSION,
            "kind": SCORES_KIND,
            "bundle_sha256": bundle["bundle_sha256"],
            "slice_id": bundle["slice_id"],
            "model": bundle["model"],
            "pool_depths": depths,
            "environment": {
                "device_type": device,
                "device_name": f"fake {device}",
                "dtype": "float32",
            },
            "queries": rows,
        }
    )


def _sealed(scores: dict[str, Any]) -> dict[str, Any]:
    scores["scores_sha256"] = content_sha256(scores, "scores_sha256")
    return scores


def test_bundle_round_trip_deduplicates_passages_and_omits_labels(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    bundle = _bundle(registry.get_reranker("open"))
    assert len(bundle["passages"]) == 4  # two own texts, one shared, one tail
    assert all(len(query["passage_ids"]) == 4 for query in bundle["queries"])
    assert "golden" not in json.dumps(bundle)

    path = tmp_path / "toy.pools.json.gz"
    write_json(path, bundle)
    first_bytes = path.read_bytes()
    assert read_json(path) == bundle
    write_json(path, bundle)
    assert path.read_bytes() == first_bytes  # reproducible export
    validate_scores(_score(bundle), bundle)


def _edit_passage(bundle: dict[str, Any]) -> None:
    pid = next(iter(bundle["passages"]))
    bundle["passages"][pid] += " edited"


@pytest.mark.parametrize(
    ("mutate", "reseal", "message"),
    [
        (lambda b: b.pop("passages"), False, "missing fields: passages"),
        (lambda b: b.update(kind="other"), True, "Not a Candidate Pool bundle"),
        (lambda b: b.update(schema_version=99), True, "schema_version 99"),
        (_edit_passage, False, "bundle_sha256"),
        (_edit_passage, True, "content hash"),
        (lambda b: b["queries"].append(b["queries"][0]), True, "Duplicate query_id"),
        (lambda b: b["model"].pop("revision"), True, "missing fields: revision"),
        (lambda b: b.update(pool_depths=[4, 2]), True, "pool_depths"),
    ],
)
def test_malformed_bundles_are_refused(
    registry: RegistryConfig,
    mutate: Callable[[dict[str, Any]], Any],
    reseal: bool,
    message: str,
) -> None:
    bundle = copy.deepcopy(_bundle(registry.get_reranker("open")))
    mutate(bundle)
    if reseal:
        bundle["bundle_sha256"] = content_sha256(bundle, "bundle_sha256")
    with pytest.raises(BundleError, match=message):
        validate_bundle(bundle)


def _drop_pair(scores: dict[str, Any]) -> None:
    for key in ("passage_ids", "margins", "tokens"):
        scores["queries"][0][key].pop()


def _duplicate_pair(scores: dict[str, Any]) -> None:
    scores["queries"][0]["passage_ids"][0] = scores["queries"][0]["passage_ids"][1]


@pytest.mark.parametrize(
    ("mutate", "reseal", "message"),
    [
        (lambda s: s["queries"][0]["margins"].__setitem__(0, 9.0), False, "scores_sha256"),
        (lambda s: s["model"].update(model_id="other/model"), True, "different model"),
        (lambda s: s.update(bundle_sha256="0" * 64), True, "computed for bundle"),
        (_drop_pair, True, "missing, duplicated or reordered"),
        (_duplicate_pair, True, "missing, duplicated or reordered"),
        (lambda s: s["queries"].pop(), True, "1 missing"),
        (lambda s: s["queries"].append(s["queries"][0]), True, "Duplicate scores"),
        (lambda s: s["queries"][0]["margins"].__setitem__(0, float("nan")), True, "non-finite"),
        (lambda s: s["queries"][0].update(query_sha256="x"), True, "text hash mismatch"),
        (lambda s: s["environment"].update(device_type="tpu"), True, "which device"),
        (lambda s: s["queries"][0]["segments"].pop(), True, "latency segments"),
        (lambda s: s.update(pool_depths=[4]), True, "not a prefix"),
    ],
)
def test_mismatched_scores_are_refused_and_nothing_is_written(
    registry: RegistryConfig,
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], Any],
    reseal: bool,
    message: str,
) -> None:
    spec = registry.get_reranker("open")
    bundle = _bundle(spec)
    scores = copy.deepcopy(_score(bundle))
    mutate(scores)
    if reseal:
        _sealed(scores)
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        with pytest.raises(BundleError, match=message):
            import_scores(cache, spec, bundle, scores)
        assert cache._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone() == (0,)


def test_import_refuses_a_bundle_for_another_registry_configuration(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    spec = registry.get_reranker("open")
    bundle = _bundle(spec)
    changed = spec.model_copy(update={"instruction": "a different instruction"})
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        with pytest.raises(BundleError, match="does not match the registry"):
            import_scores(cache, changed, bundle, _score(bundle))


def test_imported_scores_are_cache_hits_for_the_reranker_interface(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    spec = registry.get_reranker("open")
    bundle = _bundle(spec)
    query = Query(query_id="q0", text="question 0", golden_relevance_units=("c0",))
    texts = [bundle["passages"][pid] for pid in bundle["queries"][0]["passage_ids"]]
    chunks = [
        Chunk(chunk_id=f"c{i}", doc_id=f"d{i}", original_index=0, content=text)
        for i, text in enumerate(texts)
    ]
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        reranker = CachedReranker(create_reranker(spec), cache)
        assert isinstance(reranker._reranker, OffloadedReranker)
        with pytest.raises(OffloadScoresMissingError, match="rerank-export"):
            reranker.rerank(query, chunks)

        summary = import_scores(cache, spec, bundle, _score(bundle, latency=5.0))
        assert (summary.entries_written, summary.entries_replaced) == (4, 0)

        response, stats = reranker.rerank_with_stats(query, chunks)
        assert (stats.cache_hits, stats.cache_misses, stats.external_calls) == (1, 0, 0)
        assert stats.estimated_cost_usd == 0.0
        assert response.latency_ms == pytest.approx(10.0)  # both segments
        assert response.total_tokens == 28
        expected = {c.chunk_id: probability(len(c.content) / 10.0 - 1.0) for c in chunks}
        assert {h.chunk_id: h.score for h in response.hits} == pytest.approx(expected)

        # Every exported depth replays; an order or depth that was never scored does not.
        shallow, _ = reranker.rerank_with_stats(query, chunks[:2])
        assert shallow.latency_ms == pytest.approx(5.0)
        with pytest.raises(OffloadScoresMissingError):
            reranker.rerank(query, chunks[:3])

        # The instruction is part of the key, so a changed prompt can never replay old scores.
        changed = spec.model_copy(update={"instruction": "another instruction"})
        with pytest.raises(OffloadScoresMissingError):
            CachedReranker(OffloadedReranker(changed), cache).rerank(query, chunks)


def _run_v4c(registry: RegistryConfig, **kwargs: Any) -> tuple[RunResult, Path]:
    return run_stage_v4c(
        registry,
        slice_id="direct-codebase",
        auto_approve=True,
        **_stage_fakes(registry),
        **kwargs,
    )


def _prefer_gold(text: str) -> float:
    return 3.0 if "GOLDEN_EVIDENCE" in text else -3.0 - len(text) / 100.0


def test_export_score_import_evaluate_loop_matches_pytrec_eval(registry: RegistryConfig) -> None:
    fakes = _stage_fakes(registry)
    with pytest.raises(ValueError, match="paid first-stage embeddings"):
        export_candidate_pools(registry, "direct-codebase", **fakes)
    bundle = export_candidate_pools(
        registry, "direct-codebase", approve_paid_embeddings=True, **_stage_fakes(registry)
    )
    assert bundle["pool_depths"] == [10, 20]
    assert bundle["first_stage"]["candidate_pool_size"] == 20
    assert bundle["model"] == model_section(registry.get_reranker("open"))

    with pytest.raises(OffloadScoresMissingError):
        _run_v4c(registry)

    spec = registry.get_reranker("open")
    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    with ArtifactCache(cache_path) as cache:
        import_scores(cache, spec, bundle, _score(bundle, _prefer_gold, latency=40.0))
    result, path = _run_v4c(registry)

    queries = len(bundle["queries"])
    assert path.name == "v4c_direct-codebase.json"
    assert result.rerank_stats is not None
    assert result.rerank_stats.cache_hits == 2 * queries
    assert result.rerank_stats.cache_misses == 0
    assert result.rerank_stats.external_calls == 0
    assert result.metrics.hit_at_1 == pytest.approx(1.0)

    info = result.rerank_offload
    assert info is not None
    assert info.score_device == "cpu"
    assert info.gpu_latency_by_depth is None
    assert info.gpu_latency_status == "not measured"
    assert info.cpu_latency_by_depth is not None
    assert info.cpu_latency_by_depth[10].p50_ms == pytest.approx(40.0)
    assert info.cpu_latency_by_depth[20].p50_ms == pytest.approx(80.0)
    assert result.mode_comparisons is not None
    assert result.mode_comparisons[-1].label.endswith("[CPU latency]")
    for mode in result.mode_comparisons:
        _assert_matches_pytrec(mode.model_dump())


def test_gpu_import_keeps_the_cpu_measurements_and_record(registry: RegistryConfig) -> None:
    bundle = export_candidate_pools(
        registry, "direct-codebase", approve_paid_embeddings=True, **_stage_fakes(registry)
    )
    spec = registry.get_reranker("open")
    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    with ArtifactCache(cache_path) as cache:
        import_scores(cache, spec, bundle, _score(bundle, _prefer_gold, latency=40.0))
    _, cpu_path = _run_v4c(registry)
    cpu_record = cpu_path.read_bytes()

    gpu_scores = _score(bundle, _prefer_gold, device="cuda", latency=2.0)
    with ArtifactCache(cache_path) as cache:
        summary = import_scores(cache, spec, bundle, gpu_scores)
    assert summary.entries_replaced == summary.entries_written
    result, gpu_path = _run_v4c(registry)

    assert gpu_path.name == "v4c_direct-codebase_gpu.json"
    assert cpu_path.read_bytes() == cpu_record
    info = result.rerank_offload
    assert info is not None
    assert (info.score_device, info.gpu_latency_status) == ("cuda", "measured")
    assert info.cpu_latency_by_depth is not None and info.gpu_latency_by_depth is not None
    assert info.cpu_latency_by_depth[20].p50_ms == pytest.approx(80.0)
    assert info.gpu_latency_by_depth[20].p50_ms == pytest.approx(4.0)
    assert info.cpu_environment is not None and info.gpu_environment is not None
    assert info.gpu_environment["device_name"] == "fake cuda"


def test_score_agreement_accepts_noise_and_flags_a_different_ranking(
    registry: RegistryConfig,
) -> None:
    bundle = _bundle(registry.get_reranker("open"))
    base = _score(bundle)
    noisy = _score(bundle, lambda text: len(text) / 10.0 - 1.0 + 0.001, device="cuda")
    close = score_agreement(noisy, base)
    assert close.consistent and close.mean_spearman == pytest.approx(1.0)
    assert 0.0 < close.max_abs_diff < 0.001

    reversed_scores = _score(bundle, lambda text: 1.0 - len(text) / 10.0, device="cuda")
    assert not score_agreement(reversed_scores, base).consistent
    # A shallower reference is compared on the depth both files cover.
    assert score_agreement(noisy, _score(bundle, depths=[2])).depth == 2


def test_cli_import_checks_reference_and_reports_refusals(
    registry: RegistryConfig, tmp_path: Path
) -> None:
    bundle = _bundle(registry.get_reranker("open"))
    paths = {name: tmp_path / f"{name}.json.gz" for name in ("bundle", "cpu", "good", "bad")}
    write_json(paths["bundle"], bundle)
    write_json(paths["cpu"], _score(bundle))
    write_json(paths["good"], _score(bundle, device="cuda"))
    write_json(paths["bad"], _score(bundle, lambda t: -float(len(t)), device="cuda"))
    runner = CliRunner()

    def _import(scores: str, *extra: str) -> Any:
        arguments = ["rerank-import", "--bundle", str(paths["bundle"]), "--scores"]
        arguments += [str(paths[scores]), "--registry", str(tmp_path / "registry.toml"), *extra]
        return runner.invoke(app, arguments)

    accepted = _import("good", "--reference", str(paths["cpu"]))
    assert accepted.exit_code == 0, accepted.output
    assert "CONSISTENT" in accepted.output and "Imported 4 cache entries" in accepted.output
    refused = _import("bad", "--reference", str(paths["cpu"]))
    assert refused.exit_code == 1
    assert "INCONSISTENT" in refused.output and "Nothing was imported" in refused.output
    assert _import("bad", "--reference", str(paths["cpu"]), "--allow-disagreement").exit_code == 0

    record_path = tmp_path / "agreement.json"
    checked = runner.invoke(
        app,
        ["rerank-agreement", "--scores", str(paths["bad"]), "--reference", str(paths["cpu"])]
        + ["--output", str(record_path)],
    )
    assert checked.exit_code == 1
    assert json.loads(record_path.read_text(encoding="utf-8"))["consistent"] is False

    paths["good"].write_bytes(b"not json")
    broken = _import("good")
    assert broken.exit_code == 1 and "Import refused" in broken.output


def test_comparison_is_complete_without_v4b_and_flags_other_pools(
    registry: RegistryConfig,
) -> None:
    hosted = _CountingFakeReranker(registry.get_reranker("rerank-3"))
    run_stage_v4a(
        registry,
        slice_id="direct-codebase",
        reranker=hosted,
        auto_approve=True,
        **_stage_fakes(registry),
    )
    bundle = export_candidate_pools(registry, "direct-codebase", **_stage_fakes(registry))
    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    with ArtifactCache(cache_path) as cache:
        import_scores(
            cache, registry.get_reranker("open"), bundle, _score(bundle, lambda t: -len(t) / 9.0)
        )
    _, v4c_path = _run_v4c(registry)
    results_dir = v4c_path.parent

    comparison = build_comparison(results_dir, "direct-codebase", 20, resamples=200)
    by_family = {row.family: row for row in comparison.rows}
    assert set(by_family) == {"first stage", "hosted cross-encoder", "open-weight"}
    assert comparison.absent_families == ["v4b (reasoning LLM)"]
    assert all(row.same_pool for row in comparison.rows)
    open_row = by_family["open-weight"]
    assert open_row.latency_source == "local CPU" and open_row.gpu_latency is None
    assert open_row.vs_reference is not None
    hosted_ndcg = by_family["hosted cross-encoder"].ndcg_at_10
    assert open_row.vs_reference.diff == pytest.approx(open_row.ndcg_at_10 - hosted_ndcg)
    assert by_family["hosted cross-encoder"].vs_reference is None
    assert "not measured" in render_comparison(comparison)

    # The reasoning family joins as soon as its record exists; a different pool is flagged.
    raw = json.loads(v4c_path.read_text(encoding="utf-8"))
    raw.update(stage="v4b", reranker_model="some-llm", rerank_offload=None)
    raw["mode_comparisons"][0]["per_query"][0]["retrieved_relevance_units"].reverse()
    (results_dir / "v4b_direct-codebase.json").write_text(json.dumps(raw), encoding="utf-8")
    extended = build_comparison(results_dir, "direct-codebase", 20, resamples=200)
    assert extended.absent_families == []
    llm_row = next(row for row in extended.rows if row.family == "reasoning LLM")
    assert not llm_row.same_pool
    with pytest.raises(ValueError, match="No rerank-3 record"):
        build_comparison(results_dir, "direct-codebase", 77)


def test_hub_removal_matches_pytrec_eval(registry: RegistryConfig) -> None:
    from contextual_retrieval.domain import QueryEvaluation
    from contextual_retrieval.rerank_compare import _without_hub

    gold = [f"g{i}" for i in range(12)]
    retrieved = ["hub", "g3", "x1", "g1", "x2", "g7", "x3", "x4", "g9", "x5"]
    row = QueryEvaluation(
        query_id="q",
        golden_relevance_units=["hub", *gold],
        retrieved_relevance_units=retrieved,
        ndcg_at_10=0.0,
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        latency_ms=0.0,
    )
    only_hub = row.model_copy(update={"query_id": "q2", "golden_relevance_units": ["hub"]})
    run = {"q": {unit: float(-i) for i, unit in enumerate(retrieved) if unit != "hub"}}
    official = pytrec_eval.RelevanceEvaluator(
        {"q": {unit: 1 for unit in gold}}, {"ndcg_cut.9,10"}
    ).evaluate(run)["q"]
    assert _without_hub([row, only_hub], "hub", 9) == (pytest.approx(official["ndcg_cut_9"]), 1)
    assert _without_hub([row, only_hub], "hub", 10) == (pytest.approx(official["ndcg_cut_10"]), 1)


def test_scorer_helpers() -> None:
    assert segment_bounds(50, [20, 50, 100]) == [(0, 20), (20, 50)]
    assert segment_bounds(7, [20, 50]) == [(0, 7)]
    assert segment_bounds(0, [20]) == []
    batches = make_batches([10, 90, 20, 30], batch_size=2, batch_tokens=100)
    assert batches == [[1], [3, 2], [0]]
    assert probability(0.0) == 0.5
    assert probability(-800.0) == 0.0 and probability(800.0) == 1.0


def test_scorer_module_needs_no_third_party_packages() -> None:
    scorer = ROOT / "src/contextual_retrieval/offload_scorer.py"
    # -S hides site-packages; --help only needs the module level to import.
    done = subprocess.run(
        [sys.executable, "-I", "-S", str(scorer), "--help"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_notebook_is_generated_from_the_scorer_module() -> None:
    namespace: dict[str, Any] = {"__file__": str(ROOT / "notebooks/build_v4c_notebook.py")}
    builder = ROOT / "notebooks/build_v4c_notebook.py"
    exec(compile(builder.read_text(encoding="utf-8"), str(builder), "exec"), namespace)
    committed = json.loads((ROOT / "notebooks/v4c_colab_reranker.ipynb").read_text("utf-8"))
    assert committed == namespace["build_notebook"]()
    sources = ["".join(c["source"]) for c in committed["cells"] if c["cell_type"] == "code"]
    for source in sources:
        if source.startswith("%%writefile"):
            assert source.split("\n", 1)[1] == (
                ROOT / "src/contextual_retrieval/offload_scorer.py"
            ).read_text(encoding="utf-8")
        else:
            lines = [line for line in source.splitlines() if not line.startswith("%")]
            compile("\n".join(lines), "cell", "exec")


def _assert_matches_pytrec(mode: dict[str, Any]) -> None:
    rows, metrics = mode["per_query"], mode["metrics"]
    qrels = {r["query_id"]: {unit: 1 for unit in r["golden_relevance_units"]} for r in rows}
    run = {
        r["query_id"]: {u: float(-i) for i, u in enumerate(r["retrieved_relevance_units"])}
        for r in rows
    }
    scores = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut.10", "recall.1,5,10", "success.1", "recip_rank"}
    ).evaluate(run)
    assert set(scores) == set(qrels)
    for ours, official in (
        ("ndcg_at_10", "ndcg_cut_10"),
        ("recall_at_1", "recall_1"),
        ("hit_at_1", "success_1"),
        ("recall_at_5", "recall_5"),
        ("recall_at_10", "recall_10"),
        ("mrr_at_10", "recip_rank"),
    ):
        mean = sum(row[official] for row in scores.values()) / len(scores)
        assert metrics[ours] == pytest.approx(mean), ours


@pytest.mark.parametrize(
    "path", sorted((ROOT / "results").glob("v4c_*.json")), ids=lambda p: p.name
)
def test_recorded_v4c_runs_match_pytrec_eval_and_never_invent_gpu_latency(path: Path) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    for mode in record["mode_comparisons"]:
        _assert_matches_pytrec(mode)
    assert record["rerank_stats"]["cache_misses"] == 0
    offload = record["rerank_offload"]
    measured = offload["gpu_environment"] is not None
    assert (offload["gpu_latency_by_depth"] is not None) == measured
    assert offload["gpu_latency_status"] == ("measured" if measured else "not measured")


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "results").glob("v4a_*depths*.json"))
    + sorted((ROOT / "results").glob("v4a_reasoning-official*.json")),
    ids=lambda p: p.name,
)
def test_compared_v4a_records_match_pytrec_eval(path: Path) -> None:
    for mode in json.loads(path.read_text(encoding="utf-8"))["mode_comparisons"]:
        _assert_matches_pytrec(mode)


@pytest.mark.parametrize(
    "scores_path",
    sorted((ROOT / "offload/scores").glob("*.scores.*.json.gz")),
    ids=lambda p: p.name,
)
def test_committed_scores_validate_against_their_bundle(scores_path: Path) -> None:
    scores = read_json(scores_path)
    bundle = read_json(ROOT / f"offload/bundles/{scores['slice_id']}.pools.json.gz")
    validate_bundle(bundle)
    validate_scores(scores, bundle)
    spec = load_registry(ROOT / "config/registry.toml").get_reranker("qwen3-reranker-0.6b")
    assert bundle["model"] == model_section(spec)
