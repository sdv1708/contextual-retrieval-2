"""Offline cross-record check: Stage V5 arms against every recorded rerank-only system.

A V5 run already contains V4a at matched candidate depth. This compares it with deeper V4a records
at similar dollar cost, on all Queries and on the held-out test half. No API calls.

Records keep only the top 10, so the hub-free metric is nDCG@9: once the hub is dropped every system
still has nine recorded ranks, which makes it exact and equally deep for both sides.

Run with ``python -m contextual_retrieval.escalation_compare --slice reasoning-official``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from contextual_retrieval.analysis import (
    bootstrap_mean_ci,
    load_slice,
    paired_comparison,
    sign_flip_p_value,
    split_dev_test,
)
from contextual_retrieval.domain import RunResult
from contextual_retrieval.evaluation import _ndcg_at_k


def _query_costs(results_dir: Path, source_file: str) -> dict[tuple[str, int], float]:
    record = RunResult.model_validate_json((results_dir / source_file).read_text("utf-8"))
    return {
        (mode.label if mode.mode == "escalation" else mode.mode, mode.candidate_pool_size): (
            mode.per_query_cost_usd or 0.0
        )
        for mode in record.mode_comparisons or ()
    }


def _hub_free_ndcg9(
    results_dir: Path, source_file: str, key: tuple[str, int], hub: str
) -> dict[str, float]:
    record = RunResult.model_validate_json((results_dir / source_file).read_text("utf-8"))
    scores: dict[str, float] = {}
    for mode in record.mode_comparisons or ():
        label = mode.label if mode.mode == "escalation" else mode.mode
        if (label, mode.candidate_pool_size) != key:
            continue
        for row in mode.per_query:
            gold = set(row.golden_relevance_units) - {hub}
            if gold:
                ranked = [u for u in row.retrieved_relevance_units if u != hub]
                scores[row.query_id] = _ndcg_at_k(ranked, gold, 9)
    return scores


def _hub_free_row(
    free_a: dict[str, float], free_b: dict[str, float], shared: list[str], hub: str
) -> dict[str, object] | None:
    if not shared:
        return None
    diffs = [free_a[q] - free_b[q] for q in shared]
    diff, low, high = bootstrap_mean_ci(diffs)
    return {
        "hub_unit": hub,
        "n_queries": len(shared),
        "mean_a": sum(free_a[q] for q in shared) / len(shared),
        "mean_b": sum(free_b[q] for q in shared) / len(shared),
        "diff": diff,
        "ci_low": low,
        "ci_high": high,
        "p_value": sign_flip_p_value(diffs),
    }


def compare_with_rerank_only(results_dir: Path, slice_id: str) -> dict[str, object]:
    loaded = load_slice(results_dir, slice_id)
    _, test_ids = split_dev_test(loaded.query_ids)
    # Only the default V4a pipeline (same first stage and Reranker as V5), at any depth.
    default_v4a = re.compile(rf"v4a_{re.escape(slice_id)}(_depths[\d_]+)?\.json")
    v5 = [s for s in loaded.systems if s.stage == "v5" and s.mode == "escalation"]
    v4a = [
        s
        for s in loaded.systems
        if s.stage == "v4a"
        and s.mode == "rerank"
        and default_v4a.fullmatch(s.source_file)
    ]
    rows: list[dict[str, object]] = []
    for a in v5:
        for b in v4a:
            cost_a = _query_costs(results_dir, a.source_file)[
                (a.mode_key, a.candidate_pool_size or 0)
            ]
            cost_b = _query_costs(results_dir, b.source_file)[
                ("rerank", b.candidate_pool_size or 0)
            ]
            record_a = RunResult.model_validate_json(
                (results_dir / a.source_file).read_text("utf-8")
            )
            hub = record_a.escalation.hub_checks[0].hub_unit if record_a.escalation else ""
            free_a = _hub_free_ndcg9(
                results_dir, a.source_file, (a.mode_key, a.candidate_pool_size or 0), hub
            )
            free_b = _hub_free_ndcg9(
                results_dir, b.source_file, ("rerank", b.candidate_pool_size or 0), hub
            )
            for subset, ids in (("all", None), ("test", test_ids)):
                shared = [q for q in sorted(ids or free_a) if q in free_a and q in free_b]
                result = paired_comparison(a, b, reason=subset, query_ids=ids)
                if result is not None:
                    rows.append(
                        {
                            "subset": subset,
                            "a_file": a.source_file,
                            "b_file": b.source_file,
                            "b_depth": b.candidate_pool_size,
                            "a_cost_per_query_usd": cost_a,
                            "b_cost_per_query_usd": cost_b,
                            **asdict(result),
                            "without_hub_ndcg_at_9": _hub_free_row(free_a, free_b, shared, hub),
                        }
                    )
    return {"slice_id": slice_id, "metric": "ndcg_at_10", "comparisons": rows}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", required=True, dest="slice_id")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    payload = compare_with_rerank_only(args.results_dir, args.slice_id)
    target = args.results_dir / f"analysis_v5_{args.slice_id}.json"
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
