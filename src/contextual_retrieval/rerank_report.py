"""Stage V4b report: LLM rerankers vs hosted rerankers over one identical Candidate Pool.

Metrics, latency and cost are read from committed run records. The hub check and sample
rationales need more than the stored top-10, so full rankings are replayed from the Artifact
Cache; a cache miss raises instead of calling an API.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from contextual_retrieval.analysis import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_mean_ci,
    sign_flip_p_value,
    split_dev_test,
)
from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    Chunk,
    ModeEvaluation,
    Query,
    QueryEvaluation,
    QueryRanking,
    RerankResponse,
    RunResult,
)
from contextual_retrieval.evaluation import evaluate_rankings
from contextual_retrieval.registry import RegistryConfig, RerankerSpec, load_registry

HUB_UNIT = "Pony/5_methods_1.txt"
REFERENCE_RERANKER = "rerank-3"
FIRST_STAGE = "first stage"
SAMPLE_COUNT = 5

PerQuery = dict[str, QueryEvaluation]


@dataclass(frozen=True)
class ReportSystem:
    name: str
    depth: int | None
    source_file: str
    mode: ModeEvaluation

    @property
    def label(self) -> str:
        return self.name if self.depth is None else f"{self.name} @{self.depth}"

    @property
    def rows(self) -> PerQuery:
        return {row.query_id: row for row in self.mode.per_query}


class _CacheOnlyReranker:
    """Stands in for the paid backend so a replay can never spend money."""

    def __init__(self, model_spec: RerankerSpec) -> None:
        self._model_spec = model_spec

    @property
    def model_spec(self) -> RerankerSpec:
        return self._model_spec

    def rerank(
        self, query: Query, candidates: Sequence[Chunk], *, top_k: int | None = None
    ) -> RerankResponse:
        raise RuntimeError(f"{self._model_spec.model_id}: query {query.query_id} is not cached")


def load_report_systems(
    results_dir: Path, slice_id: str, depths: Sequence[int]
) -> list[ReportSystem]:
    """First stage plus every v4a/v4b reranker that ran over rerank-3's exact first stage."""
    records: list[tuple[Path, RunResult]] = []
    for path in [*sorted(results_dir.glob("v4[ab]_*.json")), *_probe_files(results_dir)]:
        record = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        if record.slice_id == slice_id and record.mode_comparisons:
            records.append((path, record))

    reference = next(
        (
            (path, record)
            for path, record in records
            if path.name == f"v4a_{slice_id}.json" and record.reranker_model == REFERENCE_RERANKER
        ),
        None,
    )
    if reference is None:
        raise FileNotFoundError(f"no default {REFERENCE_RERANKER} record for slice '{slice_id}'")
    base = _first_stage(reference[1])
    base_ranking = _rankings(base)

    systems = [ReportSystem(FIRST_STAGE, None, reference[0].name, base)]
    for path, record in records:
        if _rankings(_first_stage(record)) != base_ranking:
            continue
        for mode in record.mode_comparisons or ():
            if mode.mode == "rerank" and mode.candidate_pool_size in depths:
                name = mode.label.rsplit(" (N=", 1)[0]
                source = str(path.relative_to(results_dir))
                systems.append(ReportSystem(name, mode.candidate_pool_size, source, mode))
    return systems


def _probe_files(results_dir: Path) -> list[Path]:
    # Diagnostic probes live apart so they never enter the model-selection families.
    return sorted((results_dir / "probes").glob("v4b_*.json"))


def _first_stage(record: RunResult) -> ModeEvaluation:
    return next(m for m in record.mode_comparisons or () if m.mode == "hybrid_baseline")


def _rankings(mode: ModeEvaluation) -> dict[str, list[str]]:
    return {row.query_id: row.retrieved_relevance_units for row in mode.per_query}


def _is_llm(system: ReportSystem) -> bool:
    return system.mode.rerank_stats is not None and system.mode.rerank_stats.output_tokens > 0


def _is_probe(system: ReportSystem) -> bool:
    return system.source_file.startswith("probes/")


def paired_diff(
    a: PerQuery, b: PerQuery, query_ids: Iterable[str], metric: str = "ndcg_at_10"
) -> dict[str, float | int]:
    ids = sorted(set(query_ids) & set(a) & set(b))
    diffs = np.array(
        [float(getattr(a[q], metric)) - float(getattr(b[q], metric)) for q in ids],
        dtype=np.float64,
    )
    mean, low, high = bootstrap_mean_ci(diffs, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED)
    p_value = sign_flip_p_value(diffs, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED)
    return {"n": len(ids), "diff": mean, "ci_low": low, "ci_high": high, "p_value": p_value}


def remove_unit(rankings: Iterable[QueryRanking], unit: str) -> list[QueryRanking]:
    """Drop ``unit`` from every ranking and gold set; queries left without gold are dropped."""
    out: list[QueryRanking] = []
    for ranking in rankings:
        gold = tuple(u for u in ranking.golden_relevance_units if u != unit)
        if gold:
            retrieved = tuple(u for u in ranking.retrieved_relevance_units if u != unit)
            out.append(
                ranking.model_copy(
                    update={"golden_relevance_units": gold, "retrieved_relevance_units": retrieved}
                )
            )
    return out


def truncate_and_backfill(
    ranking: QueryRanking, first_stage: QueryRanking, keep: int, depth: int
) -> QueryRanking:
    """Keep the top ``keep`` units, then fill with the depth-N pool in first-stage order.

    This is what an LLM that ranks only ``keep`` candidates gets, applied to another reranker.
    """
    head = ranking.retrieved_relevance_units[:keep]
    pool = first_stage.retrieved_relevance_units[:depth]
    filled = (*head, *(u for u in pool if u not in head))
    return ranking.model_copy(update={"retrieved_relevance_units": filled})


def replay_full_rankings(
    registry: RegistryConfig, slice_id: str, systems: Sequence[ReportSystem]
) -> tuple[dict[str, list[QueryRanking]], dict[str, list[RerankResponse]]]:
    """Rebuild the first-stage pools and replay every reranker at full depth from cache."""
    from contextual_retrieval import pipeline
    from contextual_retrieval.reranker import CachedReranker

    loaded = pipeline._load_slice(
        registry, slice_id=slice_id, benchmark_slice=None, auto_download=False
    )
    cfg = pipeline.validate_v4a_options(registry)
    dense, _ = pipeline._load_dense_stage_artifacts(
        registry, loaded, cfg.dense_stage, pipeline._DenseOverrides()
    )
    pool_size = systems[0].mode.candidate_pool_size
    pools = pipeline._build_hybrid_candidate_pools(
        registry,
        loaded,
        dense,
        cfg.sparse_spec,
        cfg.primary_fusion,
        pool_size,
        storage_dir=None,
        collection_name="rerank_report",
    ).pools_per_query

    def ranking(query: Query, units: Iterable[str]) -> QueryRanking:
        return QueryRanking(
            query_id=query.query_id,
            retrieved_relevance_units=tuple(units),
            golden_relevance_units=query.golden_relevance_units,
            latency_ms=0.0,
        )

    chunk_by_id = {chunk.chunk_id: chunk for chunk in loaded.corpus.chunks}
    rankings: dict[str, list[QueryRanking]] = {}
    responses: dict[str, list[RerankResponse]] = {}
    with ArtifactCache(
        registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    ) as cache:
        for system in systems:
            if system.depth is None:
                rankings[system.label] = [
                    ranking(q, (hit.chunk_id for hit in pool))
                    for q, pool in zip(loaded.queries, pools, strict=True)
                ]
            else:
                reranker = CachedReranker(
                    _CacheOnlyReranker(registry.get_reranker(system.name)), cache
                )
                replies, _ = reranker.rerank_many_with_stats(
                    [
                        (q, [chunk_by_id[hit.chunk_id] for hit in pool[: system.depth]])
                        for q, pool in zip(loaded.queries, pools, strict=True)
                    ]
                )
                responses[system.label] = replies
                rankings[system.label] = [
                    ranking(q, (hit.chunk_id for hit in reply.hits))
                    for q, reply in zip(loaded.queries, replies, strict=True)
                ]
            for replayed in rankings[system.label]:
                stored = system.rows[replayed.query_id].retrieved_relevance_units
                if list(replayed.retrieved_relevance_units[: len(stored)]) != stored:
                    raise RuntimeError(
                        f"{system.label}: replay of query {replayed.query_id} disagrees with "
                        f"{system.source_file}"
                    )
    return rankings, responses


def _output_quality(system: ReportSystem) -> dict[str, Any]:
    diagnostics = [
        row.rerank_diagnostics for row in system.mode.per_query if row.rerank_diagnostics
    ]
    valid = [d.valid_items for d in diagnostics]
    stats = system.mode.rerank_stats
    return {
        "responses": len(diagnostics),
        "fallback_responses": sum(d.fallback_reason is not None for d in diagnostics),
        "repaired_responses": sum(d.repaired for d in diagnostics),
        "responses_with_order_inversions": sum(d.order_inversions > 0 for d in diagnostics),
        "dropped_out_of_range": sum(d.dropped_out_of_range for d in diagnostics),
        "dropped_duplicates": sum(d.dropped_duplicates for d in diagnostics),
        "ranked_items_min": min(valid),
        "ranked_items_median": float(np.median(valid)),
        "ranked_items_max": max(valid),
        "top10_slots_not_ranked_by_llm": sum(max(0, 10 - v) for v in valid),
        "output_tokens": stats.output_tokens if stats else 0,
    }


def _hub_check(
    systems: Sequence[ReportSystem],
    rankings: dict[str, list[QueryRanking]],
    reference: dict[int | None, str],
) -> dict[str, Any]:
    stripped: dict[str, PerQuery] = {}
    means: dict[str, float] = {}
    for system in systems:
        metrics, _, rows = evaluate_rankings(remove_unit(rankings[system.label], HUB_UNIT))
        stripped[system.label] = {row.query_id: row for row in rows}
        means[system.label] = metrics.ndcg_at_10
    out: dict[str, Any] = {}
    for system in systems:
        firsts = [r.retrieved_relevance_units[0] for r in rankings[system.label]]
        rows_without = stripped[system.label]
        other = reference.get(system.depth)
        out[system.label] = {
            "rank1_hub_fraction": firsts.count(HUB_UNIT) / len(firsts),
            "distinct_rank1_passages": len(set(firsts)),
            "ndcg_at_10_with_hub": system.mode.metrics.ndcg_at_10,
            "ndcg_at_10_without_hub": means[system.label],
            "n_queries_without_hub": len(rows_without),
            "without_hub_vs_reference": (
                paired_diff(rows_without, stripped[other], rows_without)
                if other is not None and other != system.label
                else None
            ),
            "without_hub_vs_first_stage": (
                paired_diff(rows_without, stripped[FIRST_STAGE], rows_without)
                if system.depth is not None
                else None
            ),
        }
    return out


def _matched_length(
    systems: Sequence[ReportSystem],
    rankings: dict[str, list[QueryRanking]],
    reference: dict[int | None, str],
) -> dict[str, Any]:
    """LLM vs the reference reranker cut to the number of items the LLM ranked, per query."""
    out: dict[str, Any] = {}
    for system in systems:
        if not _is_llm(system) or _is_probe(system) or system.depth is None:
            continue
        rows = system.rows
        cut = []
        for ref, first in zip(
            rankings[reference[system.depth]], rankings[FIRST_STAGE], strict=True
        ):
            diagnostics = rows[ref.query_id].rerank_diagnostics
            keep = diagnostics.valid_items if diagnostics else 0
            cut.append(truncate_and_backfill(ref, first, keep, system.depth))
        metrics, _, cut_rows = evaluate_rankings(cut)
        out[system.label] = {
            "reference": reference[system.depth],
            "llm_ndcg_at_10": system.mode.metrics.ndcg_at_10,
            "reference_truncated_ndcg_at_10": metrics.ndcg_at_10,
            "diff": paired_diff(rows, {row.query_id: row for row in cut_rows}, rows),
        }
    return out


def _rank1_positions(
    rankings: dict[str, list[QueryRanking]], label: str
) -> dict[str, float]:
    """Where in the first-stage order each system's rank-1 pick came from (1-based)."""
    positions = [
        first.retrieved_relevance_units.index(ranked.retrieved_relevance_units[0]) + 1
        for ranked, first in zip(rankings[label], rankings[FIRST_STAGE], strict=True)
    ]
    return {
        "median": float(np.median(positions)),
        "share_in_top10": float(np.mean([p <= 10 for p in positions])),
    }


def _samples(
    system: ReportSystem, responses: Sequence[RerankResponse], count: int
) -> list[dict[str, Any]]:
    """Evenly spaced queries in dataset order: a fixed rule, not a pick of good examples."""
    rows = system.mode.per_query
    step = len(rows) // count
    out = []
    for index in range(0, step * count, step):
        response, row = responses[index], rows[index]
        out.append(
            {
                "query_id": row.query_id,
                "reasoning_summary": response.reasoning_summary,
                "top3": [
                    {
                        "passage": item.chunk_id,
                        "score": item.score,
                        "rationale": item.rationale,
                        "is_gold": item.chunk_id in row.golden_relevance_units,
                    }
                    for item in response.rationales[:3]
                ],
            }
        )
    return out


def build_report(
    registry: RegistryConfig, results_dir: Path, slice_id: str, depths: Sequence[int]
) -> dict[str, Any]:
    systems = load_report_systems(results_dir, slice_id, depths)
    by_label = {s.label: s for s in systems}
    first = systems[0]
    dev, test = split_dev_test(sorted(first.rows))
    splits = {"all": [*dev, *test], "dev": dev, "test": test}
    reference: dict[int | None, str] = {
        s.depth: s.label for s in systems if s.name == REFERENCE_RERANKER
    }

    table = []
    for s in systems:
        rows, m = s.rows, s.mode.metrics
        latency = s.mode.added_latency
        table.append(
            {
                "system": s.label,
                "source_file": s.source_file,
                "is_probe": _is_probe(s),
                **m.model_dump(),
                "ndcg_at_10_dev": float(np.mean([rows[q].ndcg_at_10 for q in dev])),
                "ndcg_at_10_test": float(np.mean([rows[q].ndcg_at_10 for q in test])),
                "added_p50_ms": latency.p50_ms if latency else None,
                "added_p95_ms": latency.p95_ms if latency else None,
                "per_query_cost_usd": s.mode.per_query_cost_usd,
            }
        )

    comparisons = []

    def compare(a: ReportSystem, b: ReportSystem, reason: str) -> None:
        for split, ids in splits.items():
            diff = paired_diff(a.rows, b.rows, ids)
            comparisons.append(
                {"a": a.label, "b": b.label, "reason": reason, "split": split, **diff}
            )

    for s in systems:
        if not _is_llm(s):
            continue
        if _is_probe(s):
            unshuffled = by_label.get(f"{s.name.rsplit('-shuffle', 1)[0]} @{s.depth}")
            if unshuffled is not None:
                compare(s, unshuffled, "shuffled vs first-stage presentation order")
            continue
        compare(s, by_label[reference[s.depth]], f"vs {REFERENCE_RERANKER}, same depth")
        compare(s, first, "vs first stage")
        up_to = by_label.get(f"{s.name.removesuffix('-full')} @{s.depth}")
        if up_to is not None and up_to is not s:
            compare(s, up_to, "exact-count vs up-to-k prompt")

    # The one choice made from evaluation results: which LLM configuration to recommend.
    dev_mean = {row["system"]: row["ndcg_at_10_dev"] for row in table}
    llm = [s for s in systems if _is_llm(s) and not _is_probe(s)]
    hosted = [s for s in systems if s.name == REFERENCE_RERANKER]
    selection = None
    if llm:
        pick = max(llm, key=lambda s: dev_mean[s.label])
        ref = max(hosted, key=lambda s: dev_mean[s.label])
        selection = {
            "llm_dev_winner": pick.label,
            "hosted_dev_winner": ref.label,
            "test": paired_diff(pick.rows, ref.rows, test),
            "all": paired_diff(pick.rows, ref.rows, splits["all"]),
        }

    rankings, responses = replay_full_rankings(registry, slice_id, systems)
    return {
        "slice_id": slice_id,
        "depths": list(depths),
        "first_stage_pool_size": first.mode.candidate_pool_size,
        "n_queries": len(splits["all"]),
        "table": table,
        "comparisons": comparisons,
        "dev_selection": selection,
        "hub_unit": HUB_UNIT,
        "hub_check": _hub_check(systems, rankings, reference),
        "matched_length": _matched_length(systems, rankings, reference),
        "rank1_first_stage_position": {
            s.label: _rank1_positions(rankings, s.label) for s in systems if s.depth is not None
        },
        "output_quality": {s.label: _output_quality(s) for s in systems if _is_llm(s)},
        "samples": {
            s.label: _samples(s, responses[s.label], SAMPLE_COUNT)
            for s in llm
            if s.depth == max(depths)
        },
    }


def _ci(d: dict[str, Any]) -> str:
    return f"{d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Stage V4b rerankers on `{report['slice_id']}`",
        "",
        f"Generated by `python -m contextual_retrieval.rerank_report`. {report['n_queries']} "
        f"queries; every system reranks the same top-{report['first_stage_pool_size']} "
        "SPLADE + V2 RRF pool, cut to depth @N. Differences are paired, with 95% bootstrap CIs.",
        "",
        "## Results",
        "",
        "| System | nDCG@10 | dev | test | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 "
        "| added p50 ms | added p95 ms | $/query | Record |",
        "| :-- " * 13 + "|",
    ]
    for r in report["table"]:
        lines.append(
            f"| {r['system']} | {r['ndcg_at_10']:.4f} | {r['ndcg_at_10_dev']:.4f} "
            f"| {r['ndcg_at_10_test']:.4f} | {r['recall_at_1']:.4f} | {r['hit_at_1']:.4f} "
            f"| {r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | {r['mrr_at_10']:.4f} "
            f"| {r['added_p50_ms']:.0f} | {r['added_p95_ms']:.0f} "
            f"| {r['per_query_cost_usd']:.6f} | `{r['source_file']}` |"
        )
    lines += [
        "",
        "## Paired nDCG@10 differences (A minus B)",
        "",
        "| A | B | Comparison | all 112 | dev | test | p (all) |".replace(
            "112", str(report["n_queries"])
        ),
        "| :-- " * 7 + "|",
    ]
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for c in report["comparisons"]:
        grouped.setdefault((c["a"], c["b"], c["reason"]), {})[c["split"]] = c
    for (a, b, reason), by_split in grouped.items():
        cells = " | ".join(_ci(by_split[s]) for s in ("all", "dev", "test"))
        lines.append(f"| {a} | {b} | {reason} | {cells} | {by_split['all']['p_value']:.4f} |")
    sel = report["dev_selection"]
    if sel:
        lines += [
            "",
            f"Best on dev: LLM `{sel['llm_dev_winner']}`, hosted `{sel['hosted_dev_winner']}`. "
            f"Difference on test {_ci(sel['test'])}; on all queries {_ci(sel['all'])}.",
        ]
    lines += [
        "",
        f"## Hub check (`{report['hub_unit']}`)",
        "",
        "| System | rank-1 is hub | distinct rank-1 passages | nDCG@10 | nDCG@10 without hub "
        "| n | without hub vs rerank-3 | without hub vs first stage |",
        "| :-- " * 8 + "|",
    ]
    for label, h in report["hub_check"].items():
        vs_ref, vs_first = h["without_hub_vs_reference"], h["without_hub_vs_first_stage"]
        lines.append(
            f"| {label} | {h['rank1_hub_fraction']:.1%} | {h['distinct_rank1_passages']} "
            f"| {h['ndcg_at_10_with_hub']:.4f} | {h['ndcg_at_10_without_hub']:.4f} "
            f"| {h['n_queries_without_hub']} | {_ci(vs_ref) if vs_ref else '-'} "
            f"| {_ci(vs_first) if vs_first else '-'} |"
        )
    lines += [
        "",
        "## LLM output quality",
        "",
        "| System | responses | fallbacks | repaired | with order inversions "
        "| ranked items min / median / max | top-10 slots not ranked by the LLM | output tokens |",
        "| :-- " * 8 + "|",
    ]
    for label, q in report["output_quality"].items():
        lines.append(
            f"| {label} | {q['responses']} | {q['fallback_responses']} "
            f"| {q['repaired_responses']} | {q['responses_with_order_inversions']} "
            f"| {q['ranked_items_min']} / {q['ranked_items_median']:g} / {q['ranked_items_max']} "
            f"| {q['top10_slots_not_ranked_by_llm']} | {q['output_tokens']:,} |"
        )
    lines += [
        "",
        "Slots the LLM left unranked are filled in first-stage order. Giving rerank-3 the same "
        "limit (its top k, k = items the LLM ranked for that query, then first-stage order):",
        "",
        "| LLM system | LLM nDCG@10 | rerank-3 cut to the same k | LLM minus rerank-3 |",
        "| :-- " * 4 + "|",
    ]
    for label, m in report["matched_length"].items():
        lines.append(
            f"| {label} | {m['llm_ndcg_at_10']:.4f} | {m['reference_truncated_ndcg_at_10']:.4f} "
            f"| {_ci(m['diff'])} |"
        )
    lines += [
        "",
        "First-stage position of each system's rank-1 pick:",
        "",
        "| System | median position | share from first-stage top 10 |",
        "| :-- " * 3 + "|",
    ]
    for label, pos in report["rank1_first_stage_position"].items():
        lines.append(f"| {label} | {pos['median']:g} | {pos['share_in_top10']:.1%} |")
    lines += ["", "## Sample rationales (verbatim, evenly spaced queries)"]
    for label, samples in report["samples"].items():
        lines += ["", f"### {label}"]
        for s in samples:
            lines += ["", f"**Query {s['query_id']}.** {s['reasoning_summary']}", ""]
            lines += [
                f"{i}. `{t['passage']}` ({t['score']:.2f}, {'gold' if t['is_gold'] else 'not gold'}"
                f"): {t['rationale']}"
                for i, t in enumerate(s["top3"], start=1)
            ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contextual_retrieval.rerank_report")
    parser.add_argument("--slice", dest="slice_id", default="reasoning-official")
    parser.add_argument("--depths", default="20,50")
    args = parser.parse_args(argv)

    registry = load_registry()
    results_dir = registry.resolve_path(registry.paths.results_dir)
    depths = [int(part) for part in args.depths.split(",")]
    report = build_report(registry, results_dir, args.slice_id, depths)
    stem = results_dir / f"analysis_v4b_{args.slice_id}"
    json_path, md_path = stem.with_suffix(".json"), stem.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
