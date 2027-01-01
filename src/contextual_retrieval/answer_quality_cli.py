"""``cr2 answer-quality``: dry run, paid run and summary tables for the answer-quality check."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from contextual_retrieval.answer_quality import (
    AnswerQualityResult,
    StudyConfig,
    result_json,
    run_study,
)
from contextual_retrieval.answer_quality_llm import (
    CachedCompleter,
    CallStats,
    DryRunCompleter,
    OpenAIClient,
)
from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import make_tiktoken_counter
from contextual_retrieval.registry import DEFAULT_REGISTRY_PATH, RegistryConfig, load_registry

console = Console(width=140)  # the comparison table does not fit 80 columns
RESULT_FILE = "answer_quality_v0-vs-v5.json"
RUN_LOG_FILE = "answer_quality_v0-vs-v5_runs.json"


def estimate_cost(
    registry: RegistryConfig, cache: ArtifactCache, cfg: StudyConfig | None = None
) -> CallStats:
    """Walk the whole study without calling an API; uncached requests are projected."""
    counter = make_tiktoken_counter(cache_dir=registry.resolve_path(registry.paths.cache_dir))
    completer = DryRunCompleter(cache, counter)
    run_study(registry, completer, cfg)
    return completer.stats


def append_run_log(
    path: Path, *, projected_usd: float, stats: CallStats, result: AnswerQualityResult, text: str
) -> None:
    """Call counts differ between a cold run and a replay, so they live outside the artifact."""
    runs = json.loads(path.read_text("utf-8")) if path.exists() else []
    runs.append(
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "projected_cost_usd": projected_usd,
            "external_calls": stats.external_calls,
            "cache_hits": stats.cache_hits,
            "actual_cost_usd": stats.actual_cost_usd,
            "calls_by_prompt": dict(sorted(stats.calls_by_kind.items())),
            "cost_by_prompt_usd": dict(sorted(stats.cost_by_kind.items())),
            "total_token_cost_usd": result.token_cost_usd,
            "artifact_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    )
    path.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


def _print_calls(title: str, stats: CallStats) -> None:
    table = Table(title=title)
    for column in ("prompt", "calls", "cost"):
        table.add_column(column)
    for kind in sorted(stats.calls_by_kind):
        table.add_row(kind, str(stats.calls_by_kind[kind]), f"${stats.cost_by_kind[kind]:.4f}")
    table.add_row("total", str(stats.external_calls), f"${stats.actual_cost_usd:.4f}")
    console.print(table)
    console.print(f"Cached requests: {stats.cache_hits}")


def print_summary(result: AnswerQualityResult) -> None:
    means = Table(title="Mean score (1-5, first judge pass)")
    for column in ("sample", "subset", "metric", "arm", "n", "mean [95% CI]"):
        means.add_column(column)
    for s in result.arm_scores:
        means.add_row(
            s.sample,
            s.subset,
            s.metric,
            s.arm,
            str(s.n),
            f"{s.mean:.2f} [{s.ci_low:.2f}, {s.ci_high:.2f}]",
        )
    console.print(means)

    pairs = Table(title="Paired comparisons (first judge pass)")
    for column in (
        "sample",
        "subset",
        "metric",
        "a - b",
        "win/tie/loss",
        "sign p",
        "mean diff [95% CI]",
        "detectable",
    ):
        pairs.add_column(column)
    for c in result.comparisons:
        if c.scores != "first pass":
            continue
        pairs.add_row(
            c.sample,
            c.subset,
            c.metric,
            f"{c.a} - {c.b}" + (" (primary)" if c.primary else ""),
            f"{c.wins}/{c.ties}/{c.losses}",
            f"{c.sign_test_p:.3f}",
            f"{c.mean_diff:+.2f} [{c.ci_low:+.2f}, {c.ci_high:+.2f}]",
            f"{c.detectable_diff:.2f}",
        )
    console.print(pairs)

    for p in result.preferences:
        console.print(
            f"Preference {p.subset}: {p.a} vs {p.b} {p.wins}/{p.ties}/{p.losses}, "
            f"sign p={p.sign_test_p:.3f}"
        )
    for agreement in result.judge_agreement:
        kappa = agreement.quadratic_kappa
        console.print(
            f"Judge agreement {agreement.subset}/{agreement.metric}: "
            f"exact {agreement.exact:.2f}, within one {agreement.within_one:.2f}, "
            f"weighted kappa {'n/a' if kappa is None else f'{kappa:.2f}'} (n={agreement.n})"
        )
    if result.position_bias is not None:
        bias = result.position_bias
        console.print(
            f"Position: first slot chosen {bias.first_slot_chosen}, second "
            f"{bias.second_slot_chosen}, ties {bias.tie_verdicts}; winner flipped with order in "
            f"{bias.order_flips}/{bias.pairs_judged} pairs"
        )


def answer_quality(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only project the spend.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Skip the paid-run confirmation.")] = False,
    max_cost: Annotated[
        float, typer.Option("--max-cost", help="Refuse or stop a run above this spend (USD).")
    ] = 8.0,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_REGISTRY_PATH,
) -> None:
    """Judge answers generated from Stage V0 and Stage V5 contexts, blind to the Stage."""
    load_dotenv()
    registry = load_registry(config)
    db_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"
    with ArtifactCache(db_path) as cache:
        projected = estimate_cost(registry, cache)
        if dry_run or projected.external_calls:
            _print_calls("Projected API calls", projected)
        if dry_run:
            return
        if projected.actual_cost_usd > max_cost:
            console.print(f"[red]Projected spend exceeds --max-cost ${max_cost:.2f}.[/red]")
            raise typer.Exit(code=1)
        if projected.external_calls and not yes:
            typer.confirm(f"Spend about ${projected.actual_cost_usd:.2f}?", abort=True)
        completer = CachedCompleter(OpenAIClient(), cache, max_cost_usd=max_cost)
        result = run_study(registry, completer)

    results_dir = registry.resolve_path(registry.paths.results_dir)
    text = result_json(result)
    (results_dir / RESULT_FILE).write_text(text, encoding="utf-8")
    append_run_log(
        results_dir / RUN_LOG_FILE,
        projected_usd=projected.actual_cost_usd,
        stats=completer.stats,
        result=result,
        text=text,
    )
    print_summary(result)
    _print_calls("Actual API calls", completer.stats)
    console.print(f"Wrote {results_dir / RESULT_FILE}")
