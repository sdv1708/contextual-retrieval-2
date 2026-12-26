from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from contextual_retrieval.domain import RunResult
from contextual_retrieval.pipeline import run_stage_v0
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


def _print_run_summary(result: RunResult, output_path: Path) -> None:
    table = Table(title=f"Stage {result.stage.upper()} — {result.slice_name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Embedding Model", f"{result.embedding_model} ({result.dimensions}d)")
    table.add_row("Corpus", f"{result.corpus_documents} docs / {result.corpus_chunks} chunks")
    table.add_row("Queries", str(result.query_count))
    table.add_row("NDCG@10", f"{result.metrics.ndcg_at_10:.4f}")
    table.add_row("Recall@5", f"{result.metrics.recall_at_5:.4f}")
    table.add_row("Recall@10", f"{result.metrics.recall_at_10:.4f}")
    table.add_row("MRR@10", f"{result.metrics.mrr_at_10:.4f}")
    table.add_row(
        "Query Latency p50 / p95",
        f"{result.latency.p50_ms:.2f} ms / {result.latency.p95_ms:.2f} ms",
    )
    table.add_row("Index Memory", f"{result.index_memory_mb:.3f} MB")
    table.add_row(
        "Artifact Cache (hits / misses)",
        f"{result.embedding_stats.cache_hits} / {result.embedding_stats.cache_misses}",
    )
    table.add_row("External API Calls", str(result.embedding_stats.external_calls))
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


def _print_multi_slice_comparison(records: list[tuple[RunResult, Path]]) -> None:
    stage_label = records[0][0].stage.upper()
    table = Table(title=f"Stage {stage_label} — Per-Slice Summary")
    table.add_column("Slice", style="bold")
    table.add_column("Unit")
    table.add_column("NDCG@10", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR@10", justify="right")
    table.add_column("p50/p95 ms", justify="right")
    table.add_column("Mem MB", justify="right")

    for result, _ in records:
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

    if resolved_stage != "v0":
        raise typer.BadParameter(f"Stage '{resolved_stage}' is not implemented yet. Available: v0")

    slice_ids = _resolve_slice_ids(registry, slice_id)
    if len(slice_ids) > 1 and output is not None:
        raise typer.BadParameter(
            "--output cannot be used with --slice all; each Benchmark Slice writes its own record."
        )

    records: list[tuple[RunResult, Path]] = []
    for sid in slice_ids:
        result, output_path = run_stage_v0(
            registry,
            slice_id=sid,
            model_name=model,
            auto_download=auto_download,
            output_path=output,
        )
        _print_run_summary(result, output_path)
        records.append((result, output_path))

    if len(records) > 1:
        _print_multi_slice_comparison(records)


if __name__ == "__main__":
    app()
