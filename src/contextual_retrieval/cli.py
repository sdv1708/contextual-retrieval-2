from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from contextual_retrieval.answer_quality_cli import answer_quality
from contextual_retrieval.domain import (
    FusionStrategy,
    PrecisionMode,
    RunResult,
    StageV1CostEstimate,
    StageV2CostEstimate,
    StageV4CostEstimate,
    StageV5CostEstimate,
)
from contextual_retrieval.escalation_view import print_escalation_report, print_v5_cost_estimate
from contextual_retrieval.offload_cli import register_offload_commands, require_imported_scores
from contextual_retrieval.pipeline import (
    HybridStageId,
    RerankStageId,
    estimate_hybrid_stage_cost,
    estimate_rerank_stage_cost,
    estimate_stage_v1_cost,
    estimate_stage_v2_cost,
    estimate_stage_v3c_cost,
    run_stage_v0,
    run_stage_v1,
    run_stage_v2,
    run_stage_v3a,
    run_stage_v3b,
    run_stage_v3c,
    run_stage_v4a,
    run_stage_v4b,
    run_stage_v4c,
    validate_hybrid_stage_options,
    validate_rerank_stage_options,
    validate_v3c_options,
)
from contextual_retrieval.registry import DEFAULT_REGISTRY_PATH, RegistryConfig, load_registry
from contextual_retrieval.stage_v5 import (
    estimate_stage_v5_cost,
    run_stage_v5,
    validate_v5_options,
)

app = typer.Typer(
    name="cr2",
    help="Contextual Retrieval 2.0 reproducible retrieval-benchmarking CLI.",
    no_args_is_help=True,
)
console = Console()


@dataclass(frozen=True)
class _StageCapabilities:
    supports_dry_run: bool = False
    supports_context_model: bool = False
    supports_hybrid: bool = False
    supports_sparse_encoder: bool = False
    supports_compression: bool = False
    supports_reranker: bool = False
    supports_escalation: bool = False


_STAGE_CAPABILITIES: dict[str, _StageCapabilities] = {
    "v0": _StageCapabilities(),
    "v1": _StageCapabilities(supports_dry_run=True, supports_context_model=True),
    "v2": _StageCapabilities(supports_dry_run=True),
    "v3a": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
    ),
    "v3b": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
        supports_sparse_encoder=True,
    ),
    "v3c": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
        supports_sparse_encoder=True,
        supports_compression=True,
    ),
    "v4a": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
        supports_sparse_encoder=True,
        supports_reranker=True,
    ),
    "v4b": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
        supports_sparse_encoder=True,
        supports_reranker=True,
    ),
    "v5": _StageCapabilities(supports_dry_run=True, supports_escalation=True),
    "v4c": _StageCapabilities(
        supports_dry_run=True,
        supports_context_model=True,
        supports_hybrid=True,
        supports_sparse_encoder=True,
        supports_reranker=True,
    ),
}


@app.callback()
def main() -> None:
    """Contextual Retrieval 2.0 benchmark CLI."""


def _fmt_delta(delta: float) -> str:
    return f"{delta:+.4f}"


def _print_cost_estimate(estimate: StageV1CostEstimate) -> None:
    table = Table(title=f"Stage V1 Dry-Run Estimate — {estimate.slice_name}")
    table.add_column("Item", style="bold")
    table.add_column("Projection", justify="right")

    table.add_row(
        "Models (Context / Embed)",
        f"{estimate.context_model} / {estimate.embedding_model}",
    )
    table.add_row("Corpus", f"{estimate.total_documents} docs / {estimate.total_chunks} chunks")
    table.add_row(
        "Context Artifact Cache (hits / misses)",
        f"{estimate.llm_cache_hits} / {estimate.llm_cache_misses}",
    )
    table.add_row(
        "Projected Prompt-Cache Hit Calls",
        f"{estimate.projected_prompt_cache_hits} / {estimate.llm_cache_misses}",
    )
    table.add_row("LLM Uncached Input Tokens", f"{estimate.llm_uncached_input_tokens:,}")
    table.add_row("LLM Prompt-Cached Input Tokens", f"{estimate.llm_cached_input_tokens:,}")
    table.add_row("LLM Projected Output Tokens", f"{estimate.llm_projected_output_tokens:,}")
    table.add_row(
        "Embedding Cache (hits / misses)",
        f"{estimate.embedding_cache_hits} / {estimate.embedding_cache_misses}",
    )
    table.add_row("Embedding Uncached Tokens", f"{estimate.embedding_uncached_tokens:,}")
    table.add_row("Projected LLM Spend", f"${estimate.projected_llm_cost_usd:.6f}")
    table.add_row("Projected Embedding Spend", f"${estimate.projected_embedding_cost_usd:.6f}")
    table.add_row("Projected Total Spend", f"${estimate.projected_total_cost_usd:.6f}")
    console.print(table)


def _print_v2_cost_estimate(estimate: StageV2CostEstimate) -> None:
    table = Table(title=f"Stage V2 Dry-Run Estimate — {estimate.slice_name}")
    table.add_column("Item", style="bold")
    table.add_column("Projection", justify="right")

    table.add_row("Embedding Model", estimate.embedding_model)
    table.add_row(
        "Corpus",
        f"{estimate.total_documents} docs ({estimate.unique_document_groups} groups) / "
        f"{estimate.total_chunks} chunks",
    )
    table.add_row(
        "Document Group Cache (hits / misses)",
        f"{estimate.document_cache_hits} / {estimate.document_cache_misses}",
    )
    table.add_row(
        "Chunk Coverage (cached / uncached)",
        f"{estimate.chunk_cache_hits} / {estimate.chunk_cache_misses}",
    )
    table.add_row(
        "Query Cache (hits / misses)",
        f"{estimate.query_cache_hits} / {estimate.query_cache_misses}",
    )
    table.add_row("Document Uncached Tokens", f"{estimate.document_uncached_tokens:,}")
    table.add_row("Query Uncached Tokens", f"{estimate.query_uncached_tokens:,}")
    table.add_row("Projected Document Spend", f"${estimate.projected_document_cost_usd:.6f}")
    table.add_row("Projected Query Spend", f"${estimate.projected_query_cost_usd:.6f}")
    table.add_row("Projected Total Spend", f"${estimate.projected_total_cost_usd:.6f}")
    console.print(table)


def _print_v4_cost_estimate(estimate: StageV4CostEstimate) -> None:
    table = Table(title=f"Stage {estimate.stage.upper()} Dry-Run Estimate — {estimate.slice_name}")
    table.add_column("Item", style="bold")
    table.add_column("Projection", justify="right")

    table.add_row(
        "Pipeline (Dense / Sparse / Reranker)",
        f"{estimate.dense_stage} / {estimate.sparse_encoder} / {estimate.reranker_model}",
    )
    table.add_row("Queries", str(estimate.query_count))
    if not estimate.rerank_cache_checked:
        table.add_row("Rerank Cache Status", "Estimated (dense stage uncached)")
    for d in estimate.depth_estimates:
        tok_summary = (
            f"{d.uncached_input_tokens:,} in / {d.uncached_output_tokens:,} out tok"
            if d.uncached_output_tokens > 0
            else f"{d.uncached_tokens:,} uncached tok"
        )
        table.add_row(
            f"Pool N={d.candidate_pool_size} Cache (hits / misses)",
            f"{d.cache_hits} / {d.cache_misses} ({tok_summary})",
        )
        table.add_row(
            f"Pool N={d.candidate_pool_size} Spend (uncached / steady-state $/q)",
            f"${d.projected_cost_usd:.6f} / ${d.projected_per_query_cost_usd:.6f}",
        )
    if estimate.projected_dense_cost_usd > 0.0:
        table.add_row("Projected Dense Spend", f"${estimate.projected_dense_cost_usd:.6f}")
    table.add_row("Projected Rerank Spend", f"${estimate.projected_rerank_cost_usd:.6f}")
    table.add_row("Projected Total Spend", f"${estimate.projected_total_cost_usd:.6f}")
    console.print(table)


def _print_rerank_comparison(result: RunResult) -> None:
    if not result.mode_comparisons:
        return
    title = (
        f"Stage {result.stage.upper()} — {result.slice_name} "
        f"(Reranker={result.reranker_model}, Dense={result.dense_stage}, "
        f"Sparse={result.sparse_encoder})"
    )
    table = Table(title=title)
    table.add_column("Mode", style="bold")
    table.add_column("Pool N", justify="right")
    table.add_column("NDCG@10", justify="right")
    table.add_column("R@1", justify="right")
    table.add_column("Hit@1", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("d1st", justify="right")
    table.add_column("+p50/+p95 ms", justify="right")
    table.add_column("$/query", justify="right")

    for entry in result.mode_comparisons:
        is_primary = (
            entry.mode == "rerank" and entry.candidate_pool_size == result.candidate_pool_size
        )
        label = f"{entry.label} *" if is_primary else entry.label
        r1 = f"{entry.metrics.recall_at_1:.4f}" if entry.metrics.recall_at_1 is not None else "—"
        h1 = f"{entry.metrics.hit_at_1:.4f}" if entry.metrics.hit_at_1 is not None else "—"
        d_first = (
            _fmt_delta(entry.lift_vs_first_stage.ndcg_at_10_delta)
            if entry.lift_vs_first_stage is not None
            else "—"
        )
        added = (
            f"{entry.added_latency.p50_ms:.2f} / {entry.added_latency.p95_ms:.2f}"
            if entry.added_latency is not None
            else "—"
        )
        pq_cost = (
            f"${entry.per_query_cost_usd:.6f}" if entry.per_query_cost_usd is not None else "—"
        )
        table.add_row(
            label,
            str(entry.candidate_pool_size),
            f"{entry.metrics.ndcg_at_10:.4f}",
            r1,
            h1,
            f"{entry.metrics.recall_at_5:.4f}",
            f"{entry.metrics.recall_at_10:.4f}",
            f"{entry.metrics.mrr_at_10:.4f}",
            d_first,
            added,
            pq_cost,
        )
    console.print(table)


def _print_hybrid_mode_comparison(result: RunResult) -> None:
    if not result.mode_comparisons:
        return
    has_bm25s_lift = any(entry.lift_vs_bm25s is not None for entry in result.mode_comparisons)
    title = (
        f"Stage {result.stage.upper()} — {result.slice_name} "
        f"(Pool={result.candidate_pool_size}, Dense={result.dense_stage}, "
        f"Sparse={result.sparse_encoder})"
    )
    table = Table(title=title)
    table.add_column("Mode", style="bold")
    table.add_column("NDCG@10", justify="right")
    table.add_column("R@1", justify="right")
    table.add_column("Hit@1", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("dDense", justify="right")
    if has_bm25s_lift:
        table.add_column("dBM25S", justify="right")
    table.add_column("p50/p95 ms", justify="right")
    table.add_column("Mem MB", justify="right")

    for entry in result.mode_comparisons:
        is_primary = entry.mode == result.retrieval_mode
        label = f"{entry.label} *" if is_primary else entry.label
        r1 = f"{entry.metrics.recall_at_1:.4f}" if entry.metrics.recall_at_1 is not None else "—"
        h1 = f"{entry.metrics.hit_at_1:.4f}" if entry.metrics.hit_at_1 is not None else "—"
        d_dense = (
            _fmt_delta(entry.lift_vs_dense.ndcg_at_10_delta)
            if entry.lift_vs_dense is not None
            else "—"
        )
        row = [
            label,
            f"{entry.metrics.ndcg_at_10:.4f}",
            r1,
            h1,
            f"{entry.metrics.recall_at_5:.4f}",
            f"{entry.metrics.recall_at_10:.4f}",
            f"{entry.metrics.mrr_at_10:.4f}",
            d_dense,
        ]
        if has_bm25s_lift:
            d_bm25s = (
                _fmt_delta(entry.lift_vs_bm25s.ndcg_at_10_delta)
                if entry.lift_vs_bm25s is not None
                else "—"
            )
            row.append(d_bm25s)
        row.extend(
            [
                f"{entry.latency.p50_ms:.2f} / {entry.latency.p95_ms:.2f}",
                f"{entry.index_memory_mb:.3f}",
            ]
        )
        table.add_row(*row)
    console.print(table)


def _print_compression_sweep(result: RunResult) -> None:
    if not result.compression_sweeps:
        return
    mode_tag = (
        f"Hybrid ({result.sparse_encoder}, {result.fusion_config.format_summary()})"
        if result.sparse_encoder and result.fusion_config is not None
        else "Standalone Dense"
    )
    title = (
        f"Stage {result.stage.upper()} Compression Sweep — {result.slice_name} "
        f"({mode_tag}, Pool={result.candidate_pool_size})"
    )
    table = Table(title=title)
    table.add_column("Config", style="bold")
    table.add_column("NDCG@10", justify="right")
    table.add_column("Ret%", justify="right")
    table.add_column("R@1", justify="right")
    table.add_column("Hit@1", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("p50/p95 ms", justify="right")
    table.add_column("Vec MB", justify="right")
    table.add_column("Idx MB", justify="right")
    table.add_column("Rescore MB", justify="right")
    table.add_column("Total MB", justify="right")
    table.add_column("Savings", justify="right")

    for entry in result.compression_sweeps:
        r1 = f"{entry.metrics.recall_at_1:.4f}" if entry.metrics.recall_at_1 is not None else "—"
        h1 = f"{entry.metrics.hit_at_1:.4f}" if entry.metrics.hit_at_1 is not None else "—"
        table.add_row(
            entry.config.format_label(),
            f"{entry.metrics.ndcg_at_10:.4f}",
            f"{entry.ndcg_retention_pct:.1f}%",
            r1,
            h1,
            f"{entry.metrics.recall_at_10:.4f}",
            f"{entry.metrics.mrr_at_10:.4f}",
            f"{entry.latency.p50_ms:.2f} / {entry.latency.p95_ms:.2f}",
            f"{entry.storage.vector_memory_mb:.3f}",
            f"{entry.storage.index_memory_mb:.3f}",
            f"{entry.storage.rescore_storage_mb:.3f}",
            f"{entry.storage.total_storage_mb:.3f}",
            f"{entry.memory_savings_ratio:.2f}x",
        )
    console.print(table)


def _print_run_summary(result: RunResult, output_path: Path) -> None:
    if result.mode_comparisons:
        if result.reranker_model is not None:
            _print_rerank_comparison(result)
        else:
            _print_hybrid_mode_comparison(result)
    if result.compression_sweeps:
        _print_compression_sweep(result)
    if result.escalation is not None:
        print_escalation_report(result.escalation, console)
    table = Table(title=f"Stage {result.stage.upper()} — {result.slice_name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    if result.dense_stage:
        table.add_row("Dense Stage", result.dense_stage)
    if result.sparse_encoder:
        table.add_row("Sparse Encoder", result.sparse_encoder)
    if result.fusion_config is not None:
        table.add_row("Primary Fusion", result.fusion_config.format_summary())
    if result.reranker_model:
        table.add_row("Reranker Model", result.reranker_model)
    if result.candidate_pool_size is not None:
        pool_label = "Primary Rerank Pool" if result.reranker_model else "Candidate Pool"
        table.add_row(pool_label, str(result.candidate_pool_size))
    if result.context_model:
        table.add_row("Context LLM", result.context_model)
    table.add_row("Embedding Model", f"{result.embedding_model} ({result.dimensions}d)")
    table.add_row("Corpus", f"{result.corpus_documents} docs / {result.corpus_chunks} chunks")
    table.add_row("Queries", str(result.query_count))
    table.add_row("NDCG@10", f"{result.metrics.ndcg_at_10:.4f}")
    if result.metrics.recall_at_1 is not None:
        table.add_row("Recall@1", f"{result.metrics.recall_at_1:.4f}")
    if result.metrics.hit_at_1 is not None:
        table.add_row("Hit@1", f"{result.metrics.hit_at_1:.4f}")
    table.add_row("Recall@5", f"{result.metrics.recall_at_5:.4f}")
    table.add_row("Recall@10", f"{result.metrics.recall_at_10:.4f}")
    table.add_row("MRR@10", f"{result.metrics.mrr_at_10:.4f}")
    if result.lift_vs_first_stage is not None:
        lift = result.lift_vs_first_stage
        table.add_row(
            "Lift vs 1st-Stage Hybrid (NDCG@10 / R@5 / R@10 / MRR@10)",
            f"{_fmt_delta(lift.ndcg_at_10_delta)} / {_fmt_delta(lift.recall_at_5_delta)} / "
            f"{_fmt_delta(lift.recall_at_10_delta)} / {_fmt_delta(lift.mrr_at_10_delta)}",
        )
    if result.lift_vs_baseline is not None:
        lift = result.lift_vs_baseline
        label = lift.baseline_stage.upper()
        table.add_row(
            f"Lift vs {label} (NDCG@10 / R@5 / R@10 / MRR@10)",
            f"{_fmt_delta(lift.ndcg_at_10_delta)} / {_fmt_delta(lift.recall_at_5_delta)} / "
            f"{_fmt_delta(lift.recall_at_10_delta)} / {_fmt_delta(lift.mrr_at_10_delta)}",
        )
    table.add_row(
        "Query Latency p50 / p95",
        f"{result.latency.p50_ms:.2f} ms / {result.latency.p95_ms:.2f} ms",
    )
    if result.added_latency is not None:
        table.add_row(
            "Added Rerank Latency p50 / p95",
            f"+{result.added_latency.p50_ms:.2f} ms / +{result.added_latency.p95_ms:.2f} ms",
        )
    if result.per_query_cost_usd is not None:
        table.add_row("Primary Per-Query Rerank Cost", f"${result.per_query_cost_usd:.6f}")
    table.add_row("Index Memory", f"{result.index_memory_mb:.3f} MB")
    if result.context_stats is not None:
        cs = result.context_stats
        table.add_row("Context Cache (hits / misses)", f"{cs.cache_hits} / {cs.cache_misses}")
        table.add_row("LLM External Calls", str(cs.external_calls))
        table.add_row(
            "Prompt Cache (cached / uncached input tok)",
            f"{cs.cached_input_tokens:,} / {cs.uncached_input_tokens:,} "
            f"({cs.prompt_cache_hit_calls} hit calls)",
        )
        table.add_row("LLM Output Tokens", f"{cs.output_tokens:,}")
    if result.ingestion is not None:
        ing = result.ingestion
        table.add_row(
            "Ingestion Latency (ctx / emb / idx)",
            f"{ing.total_latency_s:.2f}s ("
            f"{ing.context_latency_s:.2f}s / "
            f"{ing.embedding_latency_s:.2f}s / "
            f"{ing.indexing_latency_s:.2f}s)",
        )
        table.add_row(
            "Ingestion Cost (est / actual)",
            f"${ing.estimated_cost_usd:.6f} / ${ing.actual_run_cost_usd:.6f}",
        )
    if result.sparse_stats is not None:
        ss = result.sparse_stats
        table.add_row(
            "Sparse Cache (hits / misses)",
            f"{ss.cache_hits} / {ss.cache_misses} ({ss.inference_batches} inference batches)",
        )
    if result.rerank_stats is not None:
        rs = result.rerank_stats
        table.add_row(
            "Rerank Cache (hits / misses)",
            f"{rs.cache_hits} / {rs.cache_misses} ({rs.external_calls} API calls)",
        )
        if rs.input_tokens > 0 or rs.output_tokens > 0:
            table.add_row(
                "Rerank Tokens (in / cached / out)",
                f"{rs.input_tokens:,} / {rs.cached_input_tokens:,} / {rs.output_tokens:,}",
            )
        if rs.fallback_calls > 0:
            table.add_row("Rerank Fallbacks", str(rs.fallback_calls))
    table.add_row(
        "Embedding Cache (hits / misses)",
        f"{result.embedding_stats.cache_hits} / {result.embedding_stats.cache_misses}",
    )
    table.add_row("Embedding External Calls", str(result.embedding_stats.external_calls))
    table.add_row("Estimated Full Cost", f"${result.estimated_api_cost_usd:.6f}")
    table.add_row("Actual Run Cost", f"${result.actual_run_cost_usd:.6f}")
    table.add_row("Run Record", str(output_path))
    console.print(table)


def _resolve_slice_ids(
    registry: RegistryConfig,
    slice_id: str | None,
    *,
    stage_id: str | None = None,
) -> list[str]:
    stage_default = (
        registry.stages[stage_id].default_slice
        if stage_id is not None and stage_id in registry.stages
        else None
    )
    requested = slice_id or stage_default or registry.defaults.slice
    if requested.lower() == "all":
        return list(registry.slices.keys())
    if requested not in registry.slices:
        available = ", ".join([*sorted(registry.slices), "all"])
        raise typer.BadParameter(
            f"Unknown benchmark slice '{requested}'. Available: {available}"
        )
    return [requested]


def _print_multi_slice_comparison(results: Sequence[RunResult]) -> None:
    stage_label = results[0].stage.upper()
    table = Table(title=f"Stage {stage_label} — Per-Slice Summary")
    table.add_column("Slice", style="bold")
    table.add_column("Unit")
    table.add_column("NDCG@10", justify="right")
    table.add_column("R@1", justify="right")
    table.add_column("Hit@1", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("p50/p95 ms", justify="right")
    table.add_column("Mem MB", justify="right")

    for result in results:
        r1 = f"{result.metrics.recall_at_1:.4f}" if result.metrics.recall_at_1 is not None else "—"
        h1 = f"{result.metrics.hit_at_1:.4f}" if result.metrics.hit_at_1 is not None else "—"
        table.add_row(
            result.slice_name,
            result.relevance_unit,
            f"{result.metrics.ndcg_at_10:.4f}",
            r1,
            h1,
            f"{result.metrics.recall_at_5:.4f}",
            f"{result.metrics.recall_at_10:.4f}",
            f"{result.metrics.mrr_at_10:.4f}",
            f"{result.latency.p50_ms:.2f} / {result.latency.p95_ms:.2f}",
            f"{result.index_memory_mb:.3f}",
        )
    console.print(table)


def _guard_paid_stage[
    T: (StageV1CostEstimate, StageV2CostEstimate, StageV4CostEstimate, StageV5CostEstimate)
](
    stage_label: str,
    estimates: Sequence[T],
    printer: Callable[[T], None],
    *,
    dry_run: bool,
    yes: bool,
    action_label: str = "ingestion",
) -> bool:
    """Print cost estimates and prompt when paid work exists. Returns True if dry-run exited."""
    if dry_run:
        for est in estimates:
            printer(est)
        return True
    paid = [est for est in estimates if est.has_paid_work]
    if not paid:
        return False
    for est in paid:
        printer(est)
    total_projected = sum(est.projected_total_cost_usd for est in paid)
    if not yes and not typer.confirm(
        f"Proceed with paid Stage {stage_label} {action_label} (~${total_projected:.6f})?",
        default=False,
    ):
        console.print(
            f"[yellow]Stage {stage_label} paid {action_label} aborted "
            f"(~${total_projected:.6f}).[/yellow]"
        )
        raise typer.Exit(code=1)
    return False


def _guard_dense_stage_estimates(
    stage_label: str,
    estimates: Sequence[StageV1CostEstimate | StageV2CostEstimate | None],
    *,
    dry_run: bool,
    yes: bool,
) -> bool:
    v1_ests = [e for e in estimates if isinstance(e, StageV1CostEstimate)]
    v2_ests = [e for e in estimates if isinstance(e, StageV2CostEstimate)]
    if v1_ests:
        return _guard_paid_stage(
            stage_label, v1_ests, _print_cost_estimate, dry_run=dry_run, yes=yes
        )
    if v2_ests:
        return _guard_paid_stage(
            stage_label, v2_ests, _print_v2_cost_estimate, dry_run=dry_run, yes=yes
        )
    if dry_run:
        console.print(
            f"Stage {stage_label} with dense_stage=v0 has no V1/V2 dry-run estimate."
        )
        return True
    return False


def _parse_csv_dimensions(raw: str) -> list[int]:
    dims: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid integer '{token}' in --dimensions (expected comma-separated ints)."
            ) from exc
        if value <= 0:
            raise typer.BadParameter(f"--dimensions values must be positive, got {value}.")
        dims.append(value)
    if not dims:
        raise typer.BadParameter("--dimensions must specify at least one positive integer.")
    return dims


def _parse_csv_precisions(raw: str) -> list[PrecisionMode]:
    precisions: list[PrecisionMode] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token == "float32":
            precisions.append("float32")
        elif token == "int8":
            precisions.append("int8")
        elif token == "binary":
            precisions.append("binary")
        else:
            raise typer.BadParameter(
                f"Invalid precision '{part.strip()}' in --precision. "
                "Choose from: float32, int8, binary."
            )
    if not precisions:
        raise typer.BadParameter("--precision must specify at least one mode.")
    return precisions


def _parse_rescore_flag(raw: str) -> tuple[bool, ...]:
    lowered = raw.strip().lower()
    if lowered == "both":
        return (False, True)
    if lowered == "on":
        return (True,)
    if lowered == "off":
        return (False,)
    raise typer.BadParameter(f"Invalid --rescore '{raw}'. Choose 'both', 'on', or 'off'.")


@app.command()
def run(
    stage: Annotated[
        str | None,
        typer.Option("--stage", help="Pipeline Stage to execute (defaults to registry default)."),
    ] = None,
    slice_id: Annotated[
        str | None,
        typer.Option(
            "--slice",
            help="Benchmark Slice ID or 'all' to run every configured slice.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override configured embedding model key from registry."),
    ] = None,
    context_model: Annotated[
        str | None,
        typer.Option(
            "--context-model",
            help="Override configured ingestion LLM key from registry.",
        ),
    ] = None,
    dense_stage: Annotated[
        str | None,
        typer.Option(
            "--dense-stage",
            help="Prior embedding Stage providing Dense Vectors for hybrid Stages (v0, v1, v2).",
        ),
    ] = None,
    sparse_encoder: Annotated[
        str | None,
        typer.Option(
            "--sparse-encoder",
            help=(
                "Sparse encoder key for Stage V3b, hybrid Stage V3c, or Stage V4a "
                "(e.g. bm25s, splade-pp, minicoil-v1)."
            ),
        ),
    ] = None,
    dimensions: Annotated[
        str | None,
        typer.Option(
            "--dimensions",
            help="Comma-separated Matryoshka dimensions for Stage V3c (e.g. 2048,1024,512,256).",
        ),
    ] = None,
    precision: Annotated[
        str | None,
        typer.Option(
            "--precision",
            help="Comma-separated precision modes for Stage V3c (float32,int8,binary).",
        ),
    ] = None,
    rescore: Annotated[
        str | None,
        typer.Option(
            "--rescore",
            help="Rescoring sweep mode for Stage V3c: 'both', 'on', or 'off'.",
        ),
    ] = None,
    oversampling: Annotated[
        float | None,
        typer.Option(
            "--oversampling",
            help="Oversampling factor (>= 1.0) for quantized rescoring in Stage V3c.",
        ),
    ] = None,
    scalar_quantile: Annotated[
        float | None,
        typer.Option(
            "--scalar-quantile",
            help="Quantile clipping threshold in (0.5, 1.0] for int8 scalar quantization.",
        ),
    ] = None,
    reranker: Annotated[
        str | None,
        typer.Option(
            "--reranker",
            help=(
                "Reranker model key for Stage V4a/V4b "
                "(e.g. rerank-3, rerank-3-lite, gpt-6-luna, gpt-6.2-sol, gpt-5.2)."
            ),
        ),
    ] = None,
    pool_depths: Annotated[
        str | None,
        typer.Option(
            "--pool-depths",
            help="Comma-separated Candidate Pool depths for Stage V4a/V4b sweep (e.g. '20,50').",
        ),
    ] = None,
    fusion: Annotated[
        str | None,
        typer.Option(
            "--fusion",
            help="Primary Fusion Strategy for hybrid Stages ('rrf' or 'linear').",
        ),
    ] = None,
    rrf_k: Annotated[
        int | None,
        typer.Option("--rrf-k", help="RRF rank smoothing constant k (must be > 0)."),
    ] = None,
    dense_weight: Annotated[
        float | None,
        typer.Option("--dense-weight", help="Dense weight for Weighted Linear Fusion (>= 0)."),
    ] = None,
    sparse_weight: Annotated[
        float | None,
        typer.Option("--sparse-weight", help="Sparse weight for Weighted Linear Fusion (>= 0)."),
    ] = None,
    candidate_pool_size: Annotated[
        int | None,
        typer.Option(
            "--candidate-pool-size",
            help="Shared Candidate Pool budget for hybrid comparison modes.",
        ),
    ] = None,
    escalation_model: Annotated[
        str | None,
        typer.Option(
            "--escalation-model",
            help=(
                "LLM key for Stage V5 sub-queries "
                "(e.g. gpt-5.2-escalation, gpt-6-luna-escalation)."
            ),
        ),
    ] = None,
    gate_top1: Annotated[
        float | None,
        typer.Option(
            "--gate-top1",
            help=(
                "Stage V5 Confidence Gate: escalate Queries whose top-1 Reranker score is below "
                "this. Without any gate option, Stage V5 sweeps the registry threshold grid."
            ),
        ),
    ] = None,
    gate_margin: Annotated[
        float | None,
        typer.Option(
            "--gate-margin",
            help=(
                "Stage V5 Confidence Gate: escalate Queries whose top-1-to-top-5 margin is below "
                "this."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print projected token volume and USD spend without executing paid batches.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Auto-approve paid ingestion batches without interactive confirmation.",
        ),
    ] = False,
    auto_download: Annotated[
        bool,
        typer.Option(
            "--auto-download/--no-auto-download",
            help="Automatically download missing Benchmark Slice files.",
        ),
    ] = True,
    registry_path: Annotated[
        Path,
        typer.Option("--registry", help="Path to the central configuration registry TOML."),
    ] = DEFAULT_REGISTRY_PATH,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional output path for the structured JSON run record."),
    ] = None,
) -> None:
    load_dotenv()
    registry = load_registry(registry_path)
    resolved_stage = (stage or registry.defaults.stage).lower()

    caps = _STAGE_CAPABILITIES.get(resolved_stage)
    if caps is None:
        available = ", ".join(_STAGE_CAPABILITIES)
        raise typer.BadParameter(
            f"Stage '{resolved_stage}' is not implemented yet. Available: {available}"
        )
    if dry_run and not caps.supports_dry_run:
        raise typer.BadParameter(
            "--dry-run is only supported for Stages V1, V2, V3a, V3b, V3c, V4a, V4b, and V5."
        )
    if not caps.supports_escalation and any(
        opt is not None for opt in (escalation_model, gate_top1, gate_margin)
    ):
        raise typer.BadParameter(
            "--escalation-model, --gate-top1, and --gate-margin are only supported for Stage V5."
        )
    if model is not None and caps.supports_escalation:
        raise typer.BadParameter("--model is not supported for Stage V5; use --escalation-model.")
    if context_model is not None and not caps.supports_context_model:
        raise typer.BadParameter(
            "--context-model is only supported for "
            "Stages V1, V3a (v1), V3b (v1), V3c (v1), V4a (v1), and V4b (v1)."
        )
    if sparse_encoder is not None and not caps.supports_sparse_encoder:
        raise typer.BadParameter(
            "--sparse-encoder is only supported for Stages V3b, V3c, V4a, and V4b."
        )
    if (reranker is not None or pool_depths is not None) and not caps.supports_reranker:
        raise typer.BadParameter(
            "--reranker and --pool-depths are only supported for Stages V4a and V4b."
        )
    hybrid_opts_set = any(
        opt is not None
        for opt in (dense_stage, fusion, rrf_k, dense_weight, sparse_weight, candidate_pool_size)
    )
    if hybrid_opts_set and not caps.supports_hybrid:
        raise typer.BadParameter(
            "Hybrid options (--dense-stage, --fusion, --rrf-k, --dense-weight, "
            "--sparse-weight, --candidate-pool-size) are only supported for "
            "Stages V3a, V3b, V3c, V4a, and V4b."
        )
    compression_opts_set = any(
        opt is not None
        for opt in (dimensions, precision, rescore, oversampling, scalar_quantile)
    )
    if compression_opts_set and not caps.supports_compression:
        raise typer.BadParameter(
            "Compression options (--dimensions, --precision, --rescore, --oversampling, "
            "--scalar-quantile) are only supported for Stage V3c."
        )

    parsed_pool_depths: list[int] | None = None
    if pool_depths is not None:
        parts = [part.strip() for part in pool_depths.split(",") if part.strip()]
        if not parts:
            raise typer.BadParameter("--pool-depths must contain at least one positive integer.")
        try:
            parsed_pool_depths = [int(part) for part in parts]
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid --pool-depths '{pool_depths}'. "
                "Provide comma-separated integers, e.g. '20,50'."
            ) from exc

    resolved_fusion: FusionStrategy | None = None
    if fusion is not None:
        lowered_fusion = fusion.lower()
        if lowered_fusion not in ("rrf", "linear"):
            raise typer.BadParameter(
                f"Invalid --fusion '{fusion}'. Choose 'rrf' or 'linear'."
            )
        resolved_fusion = "rrf" if lowered_fusion == "rrf" else "linear"

    parsed_dims = _parse_csv_dimensions(dimensions) if dimensions is not None else None
    parsed_precisions = _parse_csv_precisions(precision) if precision is not None else None
    parsed_rescores = _parse_rescore_flag(rescore) if rescore is not None else None

    hybrid_stage: HybridStageId | None = (
        "v3a" if resolved_stage == "v3a" else ("v3b" if resolved_stage == "v3b" else None)
    )
    rerank_stage: RerankStageId | None = (
        "v4a" if resolved_stage == "v4a" else ("v4b" if resolved_stage == "v4b" else None)
    )
    if resolved_stage == "v4c":
        rerank_stage = "v4c"
    if hybrid_stage is not None:
        try:
            validate_hybrid_stage_options(
                registry,
                hybrid_stage,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                context_model_name=context_model,
            )
        except (KeyError, ValueError, ValidationError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif resolved_stage == "v3c":
        try:
            validate_v3c_options(
                registry,
                dense_stage=dense_stage,
                model_name=model,
                context_model_name=context_model,
                dimensions=parsed_dims,
                precisions=parsed_precisions,
                rescore_modes=parsed_rescores,
                oversampling=oversampling,
                scalar_quantile=scalar_quantile,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
            )
        except (KeyError, ValueError, ValidationError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif rerank_stage is not None:
        try:
            validate_rerank_stage_options(
                registry,
                rerank_stage,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                reranker_name=reranker,
                rerank_pool_depths=parsed_pool_depths,
                context_model_name=context_model,
            )
        except (KeyError, ValueError, ValidationError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    elif resolved_stage == "v5":
        try:
            validate_v5_options(
                registry,
                escalation_model_name=escalation_model,
                gate_top1=gate_top1,
                gate_margin=gate_margin,
            )
        except (KeyError, ValueError, ValidationError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    slice_ids = _resolve_slice_ids(registry, slice_id, stage_id=resolved_stage)
    if len(slice_ids) > 1 and output is not None:
        raise typer.BadParameter(
            "--output cannot be used with --slice all; each Benchmark Slice writes its own record."
        )

    if resolved_stage == "v1":
        v1_estimates = [
            estimate_stage_v1_cost(
                registry,
                slice_id=sid,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if _guard_paid_stage("V1", v1_estimates, _print_cost_estimate, dry_run=dry_run, yes=yes):
            return
    elif resolved_stage == "v2":
        v2_estimates = [
            estimate_stage_v2_cost(
                registry,
                slice_id=sid,
                model_name=model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if _guard_paid_stage("V2", v2_estimates, _print_v2_cost_estimate, dry_run=dry_run, yes=yes):
            return
    elif hybrid_stage is not None:
        hybrid_estimates = [
            estimate_hybrid_stage_cost(
                registry,
                hybrid_stage,
                slice_id=sid,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if _guard_dense_stage_estimates(
            hybrid_stage.upper(), hybrid_estimates, dry_run=dry_run, yes=yes
        ):
            return
    elif resolved_stage == "v3c":
        v3c_estimates = [
            estimate_stage_v3c_cost(
                registry,
                slice_id=sid,
                dense_stage=dense_stage,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if _guard_dense_stage_estimates("V3C", v3c_estimates, dry_run=dry_run, yes=yes):
            return
    elif rerank_stage is not None:
        v4_estimates = [
            estimate_rerank_stage_cost(
                registry,
                rerank_stage,
                slice_id=sid,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                reranker_name=reranker,
                rerank_pool_depths=parsed_pool_depths,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if rerank_stage == "v4c" and not dry_run:
            require_imported_scores(v4_estimates)
        if _guard_paid_stage(
            rerank_stage.upper(),
            v4_estimates,
            _print_v4_cost_estimate,
            dry_run=dry_run,
            yes=yes,
            action_label="run",
        ):
            return
    elif resolved_stage == "v5":
        v5_estimates = [
            estimate_stage_v5_cost(
                registry,
                slice_id=sid,
                escalation_model_name=escalation_model,
                gate_top1=gate_top1,
                gate_margin=gate_margin,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        if _guard_paid_stage(
            "V5",
            v5_estimates,
            lambda est: print_v5_cost_estimate(est, console),
            dry_run=dry_run,
            yes=yes,
            action_label="run",
        ):
            return

    results: list[RunResult] = []
    for sid in slice_ids:
        if resolved_stage == "v0":
            result, output_path = run_stage_v0(
                registry,
                slice_id=sid,
                model_name=model,
                auto_download=auto_download,
                output_path=output,
            )
        elif resolved_stage == "v1":
            result, output_path = run_stage_v1(
                registry,
                slice_id=sid,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        elif resolved_stage == "v2":
            result, output_path = run_stage_v2(
                registry,
                slice_id=sid,
                model_name=model,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        elif resolved_stage == "v3a":
            result, output_path = run_stage_v3a(
                registry,
                slice_id=sid,
                dense_stage=dense_stage,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        elif resolved_stage == "v3b":
            result, output_path = run_stage_v3b(
                registry,
                slice_id=sid,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        elif resolved_stage == "v3c":
            result, output_path = run_stage_v3c(
                registry,
                slice_id=sid,
                dense_stage=dense_stage,
                model_name=model,
                context_model_name=context_model,
                dimensions=parsed_dims,
                precisions=parsed_precisions,
                rescore_modes=parsed_rescores,
                oversampling=oversampling,
                scalar_quantile=scalar_quantile,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        elif resolved_stage == "v5":
            result, output_path = run_stage_v5(
                registry,
                slice_id=sid,
                escalation_model_name=escalation_model,
                gate_top1=gate_top1,
                gate_margin=gate_margin,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        else:
            run_v4 = run_stage_v4a if resolved_stage == "v4a" else run_stage_v4b
            if resolved_stage == "v4c":
                run_v4 = run_stage_v4c
            result, output_path = run_v4(
                registry,
                slice_id=sid,
                dense_stage=dense_stage,
                sparse_encoder_name=sparse_encoder,
                fusion_strategy=resolved_fusion,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                candidate_pool_size=candidate_pool_size,
                reranker_name=reranker,
                rerank_pool_depths=parsed_pool_depths,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
                auto_approve=True,
                output_path=output,
            )
        _print_run_summary(result, output_path)
        results.append(result)

    if len(results) > 1:
        _print_multi_slice_comparison(results)


app.command("answer-quality")(answer_quality)
register_offload_commands(app)


if __name__ == "__main__":
    app()
