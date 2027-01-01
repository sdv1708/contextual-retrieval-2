"""Rich console tables for Stage V5 runs and cost estimates."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from contextual_retrieval.domain import EscalationReport, StageV5CostEstimate


def print_v5_cost_estimate(estimate: StageV5CostEstimate, console: Console) -> None:
    table = Table(title=f"Stage V5 Dry-Run Estimate — {estimate.slice_name}")
    table.add_column("Item", style="bold")
    table.add_column("Projection", justify="right")
    table.add_row("First pass (embeddings + V4a)", f"${estimate.base.projected_total_cost_usd:.6f}")
    table.add_row(
        "Escalated Queries" if estimate.exact else "Escalated Queries (upper bound)",
        str(estimate.projected_escalations),
    )
    table.add_row(
        f"{estimate.escalation_model} cache (hits / misses)",
        f"{estimate.llm_cache_hits} / {estimate.llm_cache_misses}",
    )
    table.add_row(
        "LLM tokens (in / out)", f"{estimate.llm_input_tokens:,} / {estimate.llm_output_tokens:,}"
    )
    table.add_row("Projected LLM Spend", f"${estimate.projected_llm_cost_usd:.6f}")
    table.add_row(
        "Projected Final Rerank Spend", f"${estimate.projected_final_rerank_cost_usd:.6f}"
    )
    table.add_row("Projected Total Spend", f"${estimate.projected_total_cost_usd:.6f}")
    console.print(table)


def print_escalation_report(report: EscalationReport, console: Console) -> None:
    gate = report.thresholds
    title = (
        f"Confidence Gate top1>={gate.top1:g}, margin>={gate.margin:g} "
        f"({report.threshold_source}; LLM={report.escalation_model})"
    )
    arms = Table(title=title)
    for column in ("Subset", "Arm", "Esc. rate", "NDCG@10", "95% CI", "p95 ms", "+$/query"):
        arms.add_column(column, justify="left" if column in ("Subset", "Arm") else "right")
    for arm in report.arms:
        arms.add_row(
            arm.subset,
            arm.arm,
            f"{arm.escalation_rate:.1%}" if arm.escalation_rate is not None else "—",
            f"{arm.metrics.ndcg_at_10:.4f}",
            f"[{arm.ndcg_ci_low:.4f}, {arm.ndcg_ci_high:.4f}]",
            f"{arm.latency.p95_ms:.0f}" if arm.latency is not None else "—",
            f"${arm.incremental_cost_per_query_usd:.6f}",
        )
    console.print(arms)

    pairs = Table(title="Paired NDCG@10 differences (held-out test half)")
    for column in ("A", "B", "A - B", "95% CI", "p"):
        pairs.add_column(column, justify="left" if len(column) == 1 and column != "p" else "right")
    for pair in report.comparisons:
        if pair.subset == "test":
            pairs.add_row(
                pair.a,
                pair.b,
                f"{pair.diff:+.4f}",
                f"[{pair.ci_low:+.4f}, {pair.ci_high:+.4f}]",
                f"{pair.p_value:.4f}",
            )
    console.print(pairs)

    frontier = [point for point in report.sweep if point.pareto_optimal]
    if frontier:
        sweep = Table(title=f"Pareto points ({len(report.sweep)} grid points, all Queries)")
        for column in ("top1", "margin", "Esc. rate", "NDCG@10", "Lift", "Rescued", "Regressed",
                       "p95 ms", "+$/query"):
            sweep.add_column(column, justify="right")
        for point in sorted(frontier, key=lambda p: p.escalation_rate):
            sweep.add_row(
                f"{point.thresholds.top1:g}",
                f"{point.thresholds.margin:g}",
                f"{point.escalation_rate:.1%}",
                f"{point.metrics.ndcg_at_10:.4f}",
                f"{point.ndcg_lift_vs_base:+.4f}",
                str(point.rescued_queries),
                str(point.regressed_queries),
                f"{point.latency.p95_ms:.0f}",
                f"${point.incremental_cost_per_query_usd:.6f}",
            )
        console.print(sweep)

    calls = report.call_stats
    console.print(
        f"Escalation: {report.escalation_rate:.1%} of Queries, "
        f"{len(report.rescued_queries)} rescued, {len(report.regressed_queries)} regressed. "
        f"External calls this run: LLM {calls.llm_external_calls}, "
        f"embedding {calls.embedding_external_calls}, rerank {calls.rerank_external_calls}."
    )
