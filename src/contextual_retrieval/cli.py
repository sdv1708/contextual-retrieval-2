from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from contextual_retrieval.datasets import ensure_slice_files
from contextual_retrieval.domain import RunResult
from contextual_retrieval.pipeline import run_stage_v0
from contextual_retrieval.registry import DEFAULT_REGISTRY_PATH, load_registry

app = typer.Typer(
    name="cr2",
    help="Contextual Retrieval 2.0 reproducible retrieval-benchmarking CLI.",
    no_args_is_help=True,
)
console = Console()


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


@app.command()
def download(
    slice_id: Annotated[
        str | None,
        typer.Option("--slice", help="Benchmark Slice ID from the configuration registry."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download files even if already present."),
    ] = False,
    registry_path: Annotated[
        Path,
        typer.Option("--registry", help="Path to the central configuration registry TOML."),
    ] = DEFAULT_REGISTRY_PATH,
) -> None:
    registry = load_registry(registry_path)
    resolved_slice = slice_id or registry.defaults.slice
    corpus_path, queries_path = ensure_slice_files(registry, resolved_slice, force=force)
    console.print(f"Corpus:  {corpus_path}")
    console.print(f"Queries: {queries_path}")


@app.command()
def run(
    stage: Annotated[
        str | None,
        typer.Option("--stage", help="Pipeline Stage to execute (defaults to registry default)."),
    ] = None,
    slice_id: Annotated[
        str | None,
        typer.Option("--slice", help="Benchmark Slice ID (defaults to registry default)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override configured embedding model key from registry."),
    ] = None,
    top_k: Annotated[
        int | None,
        typer.Option("--top-k", min=1, help="Final top-k cutoff (defaults to registry default)."),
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

    result, output_path = run_stage_v0(
        registry,
        slice_id=slice_id,
        model_name=model,
        top_k=top_k,
        auto_download=auto_download,
        output_path=output,
    )
    _print_run_summary(result, output_path)


if __name__ == "__main__":
    app()
