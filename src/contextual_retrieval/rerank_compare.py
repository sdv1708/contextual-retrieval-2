"""Matched-depth Reranker comparison built only from committed run records (Stages V4a/V4b/V4c).

Rerankers are comparable only if they reordered the same Candidate Pools, so every record's
first-stage ranking is checked against the rerank-3 reference and mismatches are flagged. A family
without a record (for example V4b before it is run) is listed as absent rather than failing.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from contextual_retrieval.analysis import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_mean_ci,
    holm_adjust,
    sign_flip_p_value,
    split_dev_test,
)
from contextual_retrieval.domain import (
    LatencyMetrics,
    ModeEvaluation,
    QueryEvaluation,
    QueryRanking,
    RunResult,
)
from contextual_retrieval.evaluation import evaluate_rankings

REFERENCE_MODEL = "rerank-3"
FAMILIES: dict[str, str] = {
    "v4a": "hosted cross-encoder",
    "v4b": "reasoning LLM",
    "v4c": "open-weight",
}
LatencySource = Literal["hosted API", "local CPU", "GPU"]


class Difference(BaseModel):
    baseline: str
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float


class HubCheck(BaseModel):
    rank1_fraction: float
    # Records keep ten results per query. Dropping the hub can leave nine, so nDCG@9 is exact and
    # nDCG@10 is a lower bound for queries where the hub had been retrieved.
    ndcg_at_9_without_hub: float
    ndcg_at_10_without_hub_lower_bound: float


class ComparisonRow(BaseModel):
    system: str
    family: str
    source_file: str
    source_mode: str
    same_pool: bool
    first_stage_pool_size: int | None
    ndcg_at_10: float
    ndcg_at_10_ci_low: float
    ndcg_at_10_ci_high: float
    ndcg_at_10_dev: float
    ndcg_at_10_test: float
    recall_at_1: float
    hit_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    vs_reference: Difference | None = None
    vs_first_stage: Difference | None = None
    hubs: dict[str, HubCheck]
    added_latency: LatencyMetrics | None = None
    latency_source: LatencySource | None = None
    gpu_latency: LatencyMetrics | None = None
    api_cost_per_query_usd: float | None = None


class Hub(BaseModel):
    unit: str
    gold_queries: int
    queries_without_other_gold: int


class RerankComparison(BaseModel):
    slice_id: str
    depth: int
    query_count: int
    resamples: int
    seed: int
    reference: str
    hubs: list[Hub]
    absent_families: list[str]
    notes: list[str]
    rows: list[ComparisonRow]


def _load_records(results_dir: Path, slice_id: str) -> list[tuple[str, RunResult]]:
    records: list[tuple[str, RunResult]] = []
    for path in sorted(results_dir.glob("v4*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("slice_id") == slice_id and raw.get("stage") in FAMILIES:
            records.append((path.name, RunResult.model_validate(raw)))
    return records


def _baseline_mode(record: RunResult) -> ModeEvaluation | None:
    modes = record.mode_comparisons or []
    return next((mode for mode in modes if mode.mode == "hybrid_baseline"), None)


def _rerank_mode(record: RunResult, depth: int) -> ModeEvaluation | None:
    modes = record.mode_comparisons or []
    return next((m for m in modes if m.mode == "rerank" and m.candidate_pool_size == depth), None)


def _ranking(mode: ModeEvaluation) -> dict[str, tuple[str, ...]]:
    return {row.query_id: tuple(row.retrieved_relevance_units) for row in mode.per_query}


def _find_reference(
    records: Sequence[tuple[str, RunResult]], slice_id: str, depth: int
) -> tuple[str, RunResult]:
    """The default-pipeline rerank-3 record; prefer the run with the deepest first stage."""
    candidates = [
        (name, record)
        for name, record in records
        if record.stage == "v4a"
        and record.reranker_model == REFERENCE_MODEL
        and (record.dense_stage, record.sparse_encoder) == ("v2", "splade-pp")
        and record.fusion_config is not None
        and record.fusion_config.strategy == "rrf"
        and _baseline_mode(record) is not None
        and _rerank_mode(record, depth) is not None
    ]
    if not candidates:
        raise ValueError(f"No {REFERENCE_MODEL} record at depth {depth} for slice '{slice_id}'")

    def _pool(item: tuple[str, RunResult]) -> int:
        baseline = _baseline_mode(item[1])
        return baseline.candidate_pool_size if baseline is not None else 0

    return max(candidates, key=_pool)


def _without_hub(
    rows: Sequence[QueryEvaluation], hub: str, cutoff: int
) -> tuple[float, int]:
    """Mean nDCG over the queries that keep a gold unit, truncating lists to ``cutoff``."""
    rankings = []
    dropped = 0
    for row in rows:
        gold = tuple(unit for unit in row.golden_relevance_units if unit != hub)
        if not gold:
            dropped += 1
            continue
        kept = [unit for unit in row.retrieved_relevance_units if unit != hub][:cutoff]
        rankings.append((row.query_id, tuple(kept), gold))
    if not rankings:
        return 0.0, dropped
    _, _, scored = evaluate_rankings(
        [
            QueryRanking(
                query_id=query_id,
                retrieved_relevance_units=kept,
                golden_relevance_units=gold,
                latency_ms=0.0,
            )
            for query_id, kept, gold in rankings
        ]
    )
    # evaluate_rankings() normalises by the ideal top 10; rescale to the ideal for this cutoff.
    values = [
        row.ndcg_at_10 * _ideal_dcg(len(gold), 10) / _ideal_dcg(len(gold), cutoff)
        for row, (_, _, gold) in zip(scored, rankings, strict=True)
    ]
    return float(np.mean(values)), dropped


def _ideal_dcg(gold_count: int, cutoff: int) -> float:
    ranks = np.arange(1, min(gold_count, cutoff) + 1)
    return float((1.0 / np.log2(ranks + 1)).sum())


def _hub_check(mode: ModeEvaluation, hub: str) -> HubCheck:
    rank1 = [row.retrieved_relevance_units[:1] == [hub] for row in mode.per_query]
    return HubCheck(
        rank1_fraction=float(np.mean(rank1)),
        ndcg_at_9_without_hub=_without_hub(mode.per_query, hub, 9)[0],
        ndcg_at_10_without_hub_lower_bound=_without_hub(mode.per_query, hub, 10)[0],
    )


def _latency(
    record: RunResult, mode: ModeEvaluation, depth: int
) -> tuple[LatencySource | None, LatencyMetrics | None]:
    """(what produced ``added_latency``, GPU latency if a GPU run was ever imported)."""
    if record.stage != "v4c":
        return ("hosted API" if mode.added_latency is not None else None), None
    offload = record.rerank_offload
    if offload is None:
        return None, None
    gpu = (offload.gpu_latency_by_depth or {}).get(depth)
    return ("GPU" if offload.score_device == "cuda" else "local CPU"), gpu


def build_comparison(
    results_dir: Path,
    slice_id: str,
    depth: int,
    *,
    hub_units: Sequence[str] = (),
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> RerankComparison:
    records = _load_records(results_dir, slice_id)
    reference_name, reference = _find_reference(records, slice_id, depth)
    first_stage = _baseline_mode(reference)
    reference_mode = _rerank_mode(reference, depth)
    assert first_stage is not None and reference_mode is not None
    pool_ranking = _ranking(first_stage)

    gold_counts = Counter(
        unit for row in first_stage.per_query for unit in set(row.golden_relevance_units)
    )
    most_common = min(gold_counts, key=lambda unit: (-gold_counts[unit], unit))
    hubs = [
        Hub(
            unit=unit,
            gold_queries=gold_counts[unit],
            queries_without_other_gold=_without_hub(first_stage.per_query, unit, 10)[1],
        )
        for unit in dict.fromkeys(hub_units or (most_common,))
    ]
    query_ids = sorted(pool_ranking)
    dev, test = split_dev_test(query_ids)
    notes: list[str] = []

    def _values(
        mode: ModeEvaluation, field: Callable[[QueryEvaluation], float | None], ids: Sequence[str]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        by_id = {row.query_id: row for row in mode.per_query}
        return np.array([field(by_id[qid]) or 0.0 for qid in ids], dtype=np.float64)

    def _ndcg(mode: ModeEvaluation, ids: Sequence[str]) -> np.ndarray[
        tuple[int], np.dtype[np.float64]
    ]:
        return _values(mode, lambda row: row.ndcg_at_10, ids)

    def _row(name: str, record: RunResult, mode: ModeEvaluation, system: str) -> ComparisonRow:
        baseline = _baseline_mode(record)
        mean, low, high = bootstrap_mean_ci(_ndcg(mode, query_ids), resamples=resamples, seed=seed)
        is_first_stage = mode.mode == "hybrid_baseline"
        source, gpu = (None, None) if is_first_stage else _latency(record, mode, depth)
        return ComparisonRow(
            system=system,
            family="first stage" if is_first_stage else FAMILIES[record.stage],
            source_file=name,
            source_mode=mode.label,
            same_pool=baseline is not None and _ranking(baseline) == pool_ranking,
            first_stage_pool_size=baseline.candidate_pool_size if baseline else None,
            ndcg_at_10=mean,
            ndcg_at_10_ci_low=low,
            ndcg_at_10_ci_high=high,
            ndcg_at_10_dev=float(_ndcg(mode, dev).mean()),
            ndcg_at_10_test=float(_ndcg(mode, test).mean()),
            recall_at_1=float(_values(mode, lambda row: row.recall_at_1, query_ids).mean()),
            hit_at_1=float(_values(mode, lambda row: row.hit_at_1, query_ids).mean()),
            recall_at_5=float(_values(mode, lambda row: row.recall_at_5, query_ids).mean()),
            recall_at_10=float(_values(mode, lambda row: row.recall_at_10, query_ids).mean()),
            mrr_at_10=float(_values(mode, lambda row: row.mrr_at_10, query_ids).mean()),
            hubs={hub.unit: _hub_check(mode, hub.unit) for hub in hubs},
            added_latency=None if is_first_stage else mode.added_latency,
            latency_source=source,
            gpu_latency=gpu,
            api_cost_per_query_usd=mode.per_query_cost_usd,
        )

    rows = [_row(reference_name, reference, first_stage, "first stage (no reranker)")]
    modes = [first_stage]
    default_pipeline = (reference.dense_stage, reference.sparse_encoder, reference.fusion_config)
    seen_systems: set[str] = {rows[0].system}
    ordered = sorted(records, key=lambda item: (item[1].stage, item[0] != reference_name, item[0]))
    for name, record in ordered:
        mode = _rerank_mode(record, depth)
        pipeline = (record.dense_stage, record.sparse_encoder, record.fusion_config)
        if pipeline != default_pipeline:
            continue
        if mode is None:
            notes.append(f"{name}: no rerank result at depth {depth}")
            continue
        if sorted(_ranking(mode)) != query_ids:
            notes.append(f"{name}: covers a different query set; excluded")
            continue
        system = record.reranker_model or "unknown reranker"
        if record.rerank_offload is not None:
            system += " (GPU scores)" if record.rerank_offload.score_device == "cuda" else (
                " (CPU scores)"
            )
        if system in seen_systems:
            system += f" [{Path(name).stem}]"
        seen_systems.add(system)
        row = _row(name, record, mode, system)
        if not row.same_pool:
            notes.append(f"{name}: first-stage ranking differs from {reference_name}")
        rows.append(row)
        modes.append(mode)

    def _differences(
        baseline_mode: ModeEvaluation, label: str, indices: Sequence[int]
    ) -> dict[int, Difference]:
        base = _ndcg(baseline_mode, query_ids)
        raw = []
        for index in indices:
            diffs = _ndcg(modes[index], query_ids) - base
            diff, low, high = bootstrap_mean_ci(diffs, resamples=resamples, seed=seed)
            p_value = sign_flip_p_value(diffs, resamples=resamples, seed=seed)
            raw.append((index, diff, low, high, p_value))
        adjusted = holm_adjust([item[4] for item in raw])
        return {
            index: Difference(
                baseline=label, diff=diff, ci_low=low, ci_high=high, p_value=p, p_holm=p_holm
            )
            for (index, diff, low, high, p), p_holm in zip(raw, adjusted, strict=True)
        }

    reference_index = next(i for i, mode in enumerate(modes) if mode is reference_mode)
    rerankers = range(1, len(rows))
    vs_first = _differences(first_stage, rows[0].system, rerankers)
    vs_reference = _differences(
        reference_mode, REFERENCE_MODEL, [i for i in rerankers if i != reference_index]
    )
    for index in rerankers:
        rows[index].vs_first_stage = vs_first[index]
        rows[index].vs_reference = vs_reference.get(index)

    present = {row.family for row in rows}
    return RerankComparison(
        slice_id=slice_id,
        depth=depth,
        query_count=len(query_ids),
        resamples=resamples,
        seed=seed,
        reference=REFERENCE_MODEL,
        hubs=hubs,
        absent_families=[
            f"{stage} ({family})" for stage, family in FAMILIES.items() if family not in present
        ],
        notes=notes,
        rows=rows,
    )


def _difference_cell(difference: Difference | None) -> str:
    if difference is None:
        return "—"
    return (
        f"{difference.diff:+.4f} [{difference.ci_low:+.4f}, {difference.ci_high:+.4f}], "
        f"p(Holm) {difference.p_holm:.4f}"
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def render_comparison(comparison: RerankComparison) -> str:
    c = comparison
    metrics = []
    differences = []
    hubs: list[list[str]] = []
    for row in c.rows:
        system = row.system if row.same_pool else f"{row.system} (different pool)"
        metrics.append(
            [
                system,
                row.family,
                f"{row.ndcg_at_10:.4f} [{row.ndcg_at_10_ci_low:.4f}, {row.ndcg_at_10_ci_high:.4f}]",
                f"{row.recall_at_1:.4f}",
                f"{row.hit_at_1:.4f}",
                f"{row.recall_at_5:.4f}",
                f"{row.recall_at_10:.4f}",
                f"{row.mrr_at_10:.4f}",
                f"{row.ndcg_at_10_dev:.4f} / {row.ndcg_at_10_test:.4f}",
                f"{row.added_latency.p50_ms:.0f} ms ({row.latency_source})"
                if row.added_latency is not None
                else "—",
                f"{row.gpu_latency.p50_ms:.0f} ms"
                if row.gpu_latency is not None
                else ("not measured" if row.family == "open-weight" else "—"),
            ]
        )
        if row.vs_first_stage is not None:
            differences.append(
                [system, _difference_cell(row.vs_first_stage), _difference_cell(row.vs_reference)]
            )
        hubs.extend(
            [
                system,
                f"`{unit}`",
                f"{check.rank1_fraction:.4f}",
                f"{check.ndcg_at_9_without_hub:.4f}",
                f"{check.ndcg_at_10_without_hub_lower_bound:.4f}",
            ]
            for unit, check in row.hubs.items()
        )
    lines = [
        f"# Reranker comparison — {c.slice_id}, N={c.depth}, {c.query_count} queries",
        "",
        f"Generated by `cr2 rerank-compare --slice {c.slice_id} --depth {c.depth}` from the run "
        "records listed below. Intervals are 95% bootstrap intervals over queries "
        f"({c.resamples} resamples, seed {c.seed}).",
        "",
        *_table(
            [
                "System",
                "Family",
                "nDCG@10 [CI]",
                "Recall@1",
                "Hit@1",
                "Recall@5",
                "Recall@10",
                "MRR@10",
                "nDCG@10 dev / test",
                "Added latency p50",
                "GPU latency p50",
            ],
            metrics,
        ),
        "",
        "## Paired nDCG@10 differences",
        "",
        *_table(["System", "minus first stage", f"minus {c.reference}"], differences),
        "",
        "## Hub check",
        "",
        *(
            f"`{hub.unit}` is gold for {hub.gold_queries} of {c.query_count} queries "
            f"({hub.queries_without_other_gold} queries have no other gold and are skipped)."
            for hub in c.hubs
        ),
        "The last two columns remove the hub from rankings and gold sets. Records keep ten results "
        "per query, so nDCG@9 is exact while nDCG@10 is a lower bound.",
        "",
        *_table(
            [
                "System",
                "Hub",
                "Hub at rank 1",
                "nDCG@9 without hub",
                "nDCG@10 without hub (lower bound)",
            ],
            hubs,
        ),
        "",
        "## Sources",
        "",
        *(f"- {row.system}: `{row.source_file}` ({row.source_mode})" for row in c.rows),
        *(f"- No result at this depth: {family}" for family in c.absent_families),
        *(f"- Note: {note}" for note in c.notes),
    ]
    return "\n".join(lines) + "\n"


def write_comparison(comparison: RerankComparison, results_dir: Path) -> tuple[Path, Path]:
    # The analysis_ prefix keeps analysis.load_slice() from reading this as a run record.
    stem = f"analysis_rerank_{comparison.slice_id}_n{comparison.depth}"
    markdown, json_path = results_dir / f"{stem}.md", results_dir / f"{stem}.json"
    markdown.write_text(render_comparison(comparison), encoding="utf-8")
    json_path.write_text(comparison.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return markdown, json_path
