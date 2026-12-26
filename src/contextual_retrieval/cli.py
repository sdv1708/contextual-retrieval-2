from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from contextual_retrieval.domain import RunResult, StageV1CostEstimate
from contextual_retrieval.pipeline import (
    estimate_stage_v1_cost,
    run_stage_v0,
    run_stage_v1,
)
from contextual_retrieval.registry import DEFAULT_REGISTRY_PATH, RegistryConfig, load_registry

app = typer.Typer(
    name="cr2",
    help="Contextual Retrieval 2.0 reproducible retrieval-benchmarking CLI.",
    no_args_is_help=True,
)
console = Console()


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


def _print_run_summary(result: RunResult, output_path: Path) -> None:
    table = Table(title=f"Stage {result.stage.upper()} — {result.slice_name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    if result.context_model:
        table.add_row("Context LLM", result.context_model)
    table.add_row("Embedding Model", f"{result.embedding_model} ({result.dimensions}d)")
    table.add_row("Corpus", f"{result.corpus_documents} docs / {result.corpus_chunks} chunks")
    table.add_row("Queries", str(result.query_count))
    table.add_row("NDCG@10", f"{result.metrics.ndcg_at_10:.4f}")
    table.add_row("Recall@5", f"{result.metrics.recall_at_5:.4f}")
    table.add_row("Recall@10", f"{result.metrics.recall_at_10:.4f}")
    table.add_row("MRR@10", f"{result.metrics.mrr_at_10:.4f}")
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
    table.add_row(
        "Embedding Cache (hits / misses)",
        f"{result.embedding_stats.cache_hits} / {result.embedding_stats.cache_misses}",
    )
    table.add_row("Embedding External Calls", str(result.embedding_stats.external_calls))
    table.add_row("Estimated Full Cost", f"${result.estimated_api_cost_usd:.6f}")
    table.add_row("Actual Run Cost", f"${result.actual_run_cost_usd:.6f}")
    table.add_row("Run Record", str(output_path))
    console.print(table)


def _resolve_slice_ids(registry: RegistryConfig, slice_id: str | None) -> list[str]:
    requested = slice_id or registry.defaults.slice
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
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("p50/p95 ms", justify="right")
    table.add_column("Mem MB", justify="right")

    for result in results:
        table.add_row(
            result.slice_name,
            result.relevance_unit,
            f"{result.metrics.ndcg_at_10:.4f}",
            f"{result.metrics.recall_at_5:.4f}",
            f"{result.metrics.recall_at_10:.4f}",
            f"{result.metrics.mrr_at_10:.4f}",
            f"{result.latency.p50_ms:.2f} / {result.latency.p95_ms:.2f}",
            f"{result.index_memory_mb:.3f}",
        )
    console.print(table)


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

    if resolved_stage not in {"v0", "v1"}:
        raise typer.BadParameter(
            f"Stage '{resolved_stage}' is not implemented yet. Available: v0, v1"
        )
    if resolved_stage != "v1":
        if dry_run:
            raise typer.BadParameter("--dry-run is only supported for Stage V1.")
        if context_model is not None:
            raise typer.BadParameter("--context-model is only supported for Stage V1.")

    slice_ids = _resolve_slice_ids(registry, slice_id)
    if len(slice_ids) > 1 and output is not None:
        raise typer.BadParameter(
            "--output cannot be used with --slice all; each Benchmark Slice writes its own record."
        )

    if resolved_stage == "v1":
        # Compute and display upfront cost estimates across all requested slices before paid calls.
        estimates = [
            estimate_stage_v1_cost(
                registry,
                slice_id=sid,
                model_name=model,
                context_model_name=context_model,
                auto_download=auto_download,
            )
            for sid in slice_ids
        ]
        paid_estimates = [est for est in estimates if est.has_paid_work]
        if dry_run:
            for est in estimates:
                _print_cost_estimate(est)
            return
        if paid_estimates:
            for est in paid_estimates:
                _print_cost_estimate(est)
            total_projected = sum(est.projected_total_cost_usd for est in paid_estimates)
            if not yes and not typer.confirm(
                f"Proceed with paid Stage V1 ingestion (~${total_projected:.6f})?",
                default=False,
            ):
                console.print(
                    f"[yellow]Stage V1 paid ingestion aborted (~${total_projected:.6f}).[/yellow]"
                )
                raise typer.Exit(code=1)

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
        else:
            result, output_path = run_stage_v1(
                registry,
                slice_id=sid,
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


if __name__ == "__main__":
    app()
