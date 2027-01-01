"""CLI commands for the Stage V4c offload loop: rerank-export, -import, -agreement and -compare."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import BenchmarkSlice, StageV4CostEstimate
from contextual_retrieval.offload import (
    MAX_MEAN_ABS_DIFF,
    MIN_MEAN_SPEARMAN,
    MIN_TOP10_OVERLAP,
    ScoreAgreement,
    build_bundle,
    import_scores,
    score_agreement,
)
from contextual_retrieval.offload_scorer import (
    BundleError,
    read_json,
    validate_bundle,
    validate_scores,
    write_json,
)
from contextual_retrieval.pipeline import (
    _build_hybrid_candidate_pools,
    _DenseOverrides,
    _load_dense_stage_artifacts,
    _load_slice,
    _resolve_rerank_first_stage_pool,
    estimate_rerank_stage_cost,
    validate_rerank_stage_options,
)
from contextual_retrieval.registry import (
    DEFAULT_REGISTRY_PATH,
    RegistryConfig,
    RerankerSpec,
    load_registry,
)
from contextual_retrieval.rerank_compare import (
    build_comparison,
    render_comparison,
    write_comparison,
)

console = Console()

BUNDLE_DIR = Path("offload/bundles")
EXPORT_SLICES = ("reasoning-official", "direct-codebase")

RegistryOption = Annotated[
    Path, typer.Option("--registry", help="Path to the central configuration registry TOML.")
]


def require_imported_scores(estimates: Sequence[StageV4CostEstimate]) -> None:
    """Stage V4c never scores locally: stop with instructions instead of a paid-run prompt."""
    for estimate in estimates:
        missing = {
            d.candidate_pool_size: d.cache_misses
            for d in estimate.depth_estimates
            if d.cache_misses > 0
        }
        if missing:
            detail = ", ".join(f"N={depth}: {count} queries" for depth, count in missing.items())
            console.print(
                f"[red]No imported {estimate.reranker_model} scores for slice "
                f"'{estimate.slice_id}' ({detail}).[/red]\n"
                "Run 'cr2 rerank-export', score the bundle with "
                "notebooks/v4c_colab_reranker.ipynb, then 'cr2 rerank-import'. If the scores "
                "cover fewer depths or another pool size, pass the matching --pool-depths and "
                "--candidate-pool-size."
            )
            raise typer.Exit(code=1)


def export_candidate_pools(
    registry: RegistryConfig,
    slice_id: str,
    *,
    reranker_name: str | None = None,
    pool_depths: Sequence[int] | None = None,
    candidate_pool_size: int | None = None,
    benchmark_slice: BenchmarkSlice | None = None,
    approve_paid_embeddings: bool = False,
    auto_download: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """Build the same first-stage pools as a Stage V4a/V4c run and bundle them."""
    cfg = validate_rerank_stage_options(
        registry,
        "v4c",
        reranker_name=reranker_name,
        rerank_pool_depths=pool_depths,
        candidate_pool_size=candidate_pool_size,
    )
    loaded = _load_slice(
        registry,
        slice_id=slice_id,
        benchmark_slice=benchmark_slice,
        auto_download=auto_download,
    )
    if not approve_paid_embeddings:
        estimate = estimate_rerank_stage_cost(
            registry,
            "v4c",
            reranker_name=reranker_name,
            rerank_pool_depths=pool_depths,
            candidate_pool_size=candidate_pool_size,
            benchmark_slice=loaded,
            **overrides,
        )
        dense = estimate.dense_cost_estimate
        if estimate.dense_has_paid_work or (dense is not None and dense.has_paid_work):
            raise ValueError(
                f"Slice '{slice_id}' needs paid first-stage embeddings "
                f"(~${estimate.projected_dense_cost_usd:.6f}); pass --yes to approve"
            )
    sparse_encoder = overrides.pop("sparse_encoder", None)
    dense_artifacts, _ = _load_dense_stage_artifacts(
        registry, loaded, cfg.dense_stage, _DenseOverrides(**overrides)
    )
    pool_size, _ = _resolve_rerank_first_stage_pool(registry, loaded, cfg)
    pools = _build_hybrid_candidate_pools(
        registry,
        loaded,
        dense_artifacts,
        sparse_encoder.encoder_spec if sparse_encoder is not None else cfg.sparse_spec,
        cfg.primary_fusion,
        pool_size,
        storage_dir=None,
        collection_name="v4c_export_hybrid",
        sparse_encoder=sparse_encoder,
    )
    chunk_by_id = {chunk.chunk_id: chunk for chunk in loaded.corpus.chunks}
    return build_bundle(
        cfg.reranker_spec,
        loaded.slice_id,
        cfg.pool_depths,
        {
            "dense_stage": cfg.dense_stage,
            "embedding_model": dense_artifacts.embed_spec.model_id,
            "sparse_encoder": cfg.sparse_encoder_name,
            "fusion": cfg.primary_fusion.format_summary(),
            "candidate_pool_size": pool_size,
        },
        [
            (query, [chunk_by_id[hit.chunk_id] for hit in pool])
            for query, pool in zip(loaded.queries, pools.pools_per_query, strict=True)
        ],
    )


def _spec_for_bundle(registry: RegistryConfig, bundle: dict[str, Any]) -> RerankerSpec:
    model_id = bundle["model"]["model_id"]
    for spec in registry.rerankers.values():
        if spec.provider == "open_weight" and spec.model_id == model_id:
            return spec
    raise BundleError(f"No open-weight reranker in the registry has model_id '{model_id}'")


def _print_agreement(agreement: ScoreAgreement) -> None:
    table = Table(title=f"Score agreement with reference (N={agreement.depth}, no labels used)")
    table.add_column("Check", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Required", justify="right")
    table.add_row("Pairs compared", str(agreement.pairs), "")
    table.add_row(
        "Mean |P(yes) difference|", f"{agreement.mean_abs_diff:.5f}", f"<= {MAX_MEAN_ABS_DIFF}"
    )
    table.add_row("Max |P(yes) difference|", f"{agreement.max_abs_diff:.5f}", "reported only")
    table.add_row(
        "Mean per-query Spearman", f"{agreement.mean_spearman:.5f}", f">= {MIN_MEAN_SPEARMAN}"
    )
    table.add_row(
        "Mean top-10 overlap", f"{agreement.mean_top10_overlap:.4f}", f">= {MIN_TOP10_OVERLAP}"
    )
    table.add_row("Same rank-1 passage", f"{agreement.top1_agreement:.4f}", "reported only")
    console.print(table)
    console.print("CONSISTENT" if agreement.consistent else "[red]INCONSISTENT[/red]")


def rerank_export(
    slice_ids: Annotated[
        list[str] | None,
        typer.Option("--slice", help="Slice to export; repeatable. Default: both slices."),
    ] = None,
    reranker: Annotated[
        str | None, typer.Option("--reranker", help="Open-weight reranker key from registry.")
    ] = None,
    pool_depths: Annotated[
        str | None, typer.Option("--pool-depths", help="Comma-separated depths, e.g. 20,50,100.")
    ] = None,
    candidate_pool_size: Annotated[
        int | None, typer.Option("--candidate-pool-size", help="First-stage pool size.")
    ] = None,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for <slice>.pools.json.gz.")
    ] = BUNDLE_DIR,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Approve paid first-stage embeddings.")
    ] = False,
    registry_path: RegistryOption = DEFAULT_REGISTRY_PATH,
) -> None:
    """Export Candidate Pools as compact bundles for off-machine scoring (Stage V4c)."""
    load_dotenv()
    registry = load_registry(registry_path)
    for slice_id in slice_ids or EXPORT_SLICES:
        try:
            depths = [int(part) for part in pool_depths.split(",")] if pool_depths else None
            bundle = export_candidate_pools(
                registry,
                slice_id,
                reranker_name=reranker,
                pool_depths=depths,
                candidate_pool_size=candidate_pool_size,
                approve_paid_embeddings=yes,
            )
        except (KeyError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        path = output_dir / f"{slice_id}.pools.json.gz"
        write_json(path, bundle)
        pairs = sum(len(query["passage_ids"]) for query in bundle["queries"])
        console.print(
            f"{path}: {len(bundle['queries'])} queries, {len(bundle['passages'])} unique "
            f"passages, {pairs} pairs, {path.stat().st_size / 1e6:.2f} MB, "
            f"sha256 {bundle['bundle_sha256'][:12]}"
        )


def rerank_import(
    bundle_path: Annotated[Path, typer.Option("--bundle", help="The exported bundle.")],
    scores_path: Annotated[Path, typer.Option("--scores", help="The scored file to import.")],
    reference_path: Annotated[
        Path | None,
        typer.Option("--reference", help="Earlier score file that the scores must agree with."),
    ] = None,
    allow_disagreement: Annotated[
        bool,
        typer.Option("--allow-disagreement", help="Import even if the reference check fails."),
    ] = False,
    registry_path: RegistryOption = DEFAULT_REGISTRY_PATH,
) -> None:
    """Validate an off-machine score file and import it into the Artifact Cache (Stage V4c)."""
    registry = load_registry(registry_path)
    try:
        bundle = read_json(bundle_path)
        scores = read_json(scores_path)
        validate_bundle(bundle)
        validate_scores(scores, bundle)
        spec = _spec_for_bundle(registry, bundle)
        if reference_path is not None:
            reference = read_json(reference_path)
            validate_scores(reference, bundle)
            agreement = score_agreement(scores, reference)
            _print_agreement(agreement)
            if not agreement.consistent and not allow_disagreement:
                console.print("Nothing was imported. Use --allow-disagreement to override.")
                raise typer.Exit(code=1)
        cache_dir = registry.resolve_path(registry.paths.cache_dir)
        with ArtifactCache(cache_dir / "artifact_cache.sqlite3") as cache:
            summary = import_scores(cache, spec, bundle, scores)
    except BundleError as exc:
        console.print(f"[red]Import refused:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"Imported {summary.entries_written} cache entries ({summary.entries_replaced} replaced) "
        f"for '{summary.slice_id}', depths {list(summary.pool_depths)}, scored by "
        f"{summary.model_id} on {summary.device_type} ({summary.device_name})."
    )


def rerank_agreement(
    scores_path: Annotated[Path, typer.Option("--scores", help="The score file to check.")],
    reference_path: Annotated[Path, typer.Option("--reference", help="The score file to trust.")],
    output: Annotated[
        Path | None, typer.Option("--output", help="Also write the agreement as JSON.")
    ] = None,
) -> None:
    """Check that two score files for one bundle agree, without importing or using labels."""
    try:
        scores, reference = read_json(scores_path), read_json(reference_path)
        agreement = score_agreement(scores, reference)
    except BundleError as exc:
        console.print(f"[red]Cannot compare:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    _print_agreement(agreement)
    if output is not None:
        record = {
            "scores": {"file": str(scores_path), "environment": scores["environment"]},
            "reference": {"file": str(reference_path), "environment": reference["environment"]},
            **asdict(agreement),
            "consistent": agreement.consistent,
        }
        output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if not agreement.consistent:
        raise typer.Exit(code=1)


def rerank_compare(
    slice_id: Annotated[str, typer.Option("--slice", help="Slice to compare.")],
    depth: Annotated[
        int, typer.Option("--depth", help="Candidate Pool depth shared by all rerankers.")
    ] = 50,
    hub_units: Annotated[
        list[str] | None,
        typer.Option("--hub", help="Passage for the hub check; repeatable. Default: top gold."),
    ] = None,
    registry_path: RegistryOption = DEFAULT_REGISTRY_PATH,
) -> None:
    """Compare every recorded reranker at one depth over the same first-stage pool."""
    registry = load_registry(registry_path)
    results_dir = registry.resolve_path(registry.paths.results_dir)
    try:
        comparison = build_comparison(results_dir, slice_id, depth, hub_units=hub_units or ())
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    markdown, json_path = write_comparison(comparison, results_dir)
    typer.echo(render_comparison(comparison))
    console.print(f"wrote {markdown} and {json_path}")


def register_offload_commands(app: typer.Typer) -> None:
    app.command("rerank-export")(rerank_export)
    app.command("rerank-import")(rerank_import)
    app.command("rerank-agreement")(rerank_agreement)
    app.command("rerank-compare")(rerank_compare)
