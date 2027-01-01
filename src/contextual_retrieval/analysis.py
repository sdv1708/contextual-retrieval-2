"""Offline statistical analysis of benchmark result records (no API calls, no network).

Reads ``results/*.json`` records for one slice and produces:

* per-system nDCG@10 with bootstrap confidence intervals,
* paired comparisons (paired bootstrap CI + sign-flip randomization test),
* honest model selection (pick on a dev half of the queries, score on the test half),
* label-concentration diagnostics including a query-independent popularity prior,
* an old-vs-new slice table.

Run with ``python -m contextual_retrieval.analysis --slice reasoning-official``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from contextual_retrieval.domain import (
    CompressionEvaluation,
    ModeEvaluation,
    QueryEvaluation,
    QueryRanking,
    RetrievalMetrics,
    RunResult,
)
from contextual_retrieval.evaluation import evaluate_rankings

FloatArray = npt.NDArray[np.float64]

METRICS: tuple[str, ...] = ("ndcg_at_10", "recall_at_10", "mrr_at_10", "recall_at_1")
PRIMARY_METRIC = "ndcg_at_10"
EXPECTED_STAGES: tuple[str, ...] = ("v0", "v1", "v2", "v3a", "v3b", "v3c", "v4a", "v4b")
DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 42
DEFAULT_SPLIT_SEED = 0
SPLIT_STABILITY_REPEATS = 1_000
_TOL = 1e-12


# --------------------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class System:
    """One evaluated configuration: a (record file, mode/config) pair."""

    label: str
    stage: str
    source_file: str
    mode: str
    mode_key: str
    is_hybrid: bool
    is_reranked: bool
    is_headline: bool
    sparse_encoder: str | None
    fusion_strategy: str | None
    reranker_model: str | None
    candidate_pool_size: int | None
    compression_config_id: str | None
    aggregate: dict[str, float]
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def has_per_query(self) -> bool:
        return bool(self.per_query)

    def values(self, query_ids: Sequence[str], metric: str = PRIMARY_METRIC) -> FloatArray:
        return np.array([self.per_query[qid][metric] for qid in query_ids], dtype=np.float64)

    def mean(self, query_ids: Sequence[str], metric: str = PRIMARY_METRIC) -> float:
        ids = [qid for qid in query_ids if qid in self.per_query]
        if not ids:
            return float("nan")
        return float(self.values(ids, metric).mean())


@dataclass(frozen=True)
class LoadedSlice:
    slice_id: str
    systems: list[System]
    gold: dict[str, tuple[str, ...]]
    files: list[str]
    skipped: list[str]
    warnings: list[str]
    relevance_unit: str | None

    @property
    def query_ids(self) -> list[str]:
        return sorted(self.gold)

    def by_label(self) -> dict[str, System]:
        return {system.label: system for system in self.systems}


@dataclass(frozen=True)
class SystemSummary:
    label: str
    stage: str
    source_file: str
    mode: str
    is_hybrid: bool
    is_reranked: bool
    is_headline: bool
    n_queries: int
    ci_available: bool
    ndcg_at_10: float
    ndcg_at_10_ci_low: float | None
    ndcg_at_10_ci_high: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    recall_at_1: float | None


@dataclass(frozen=True)
class PairSpec:
    a: str
    b: str
    reason: str


@dataclass(frozen=True)
class PairedComparison:
    a: str
    b: str
    reason: str
    n_queries: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float
    ci_excludes_zero: bool


@dataclass(frozen=True)
class CandidateScore:
    label: str
    all_mean: float
    dev_mean: float
    test_mean: float


@dataclass(frozen=True)
class FamilySelection:
    family: str
    kind: str
    candidates: list[CandidateScore]
    all_winner: str
    all_winner_all_mean: float
    all_winner_all_ci_low: float
    all_winner_all_ci_high: float
    all_winner_test_mean: float
    dev_winner: str
    dev_winner_dev_mean: float
    dev_winner_test_mean: float
    dev_winner_test_ci_low: float
    dev_winner_test_ci_high: float
    same_winner: bool
    optimism: float
    split_agreement: float
    repeated_split_test_mean: float


@dataclass(frozen=True)
class PriorScore:
    fit_on: str
    scored_on: str
    n_queries: int
    ranking: list[str]
    ndcg_at_10: float
    ndcg_at_10_ci_low: float
    ndcg_at_10_ci_high: float
    recall_at_10: float


@dataclass(frozen=True)
class Concentration:
    n_queries: int
    unique_gold_units: int
    total_gold_labels: int
    gold_per_query_mean: float
    gold_per_query_median: float
    gold_per_query_min: int
    gold_per_query_max: int
    top10_label_coverage: float
    top_units: list[tuple[str, int]]
    prior_optimistic: PriorScore
    prior_honest: PriorScore | None
    best_dev_pipeline_vs_honest_prior: PairedComparison | None


@dataclass(frozen=True)
class CrossSliceRow:
    key: str
    kind: str
    old_label: str
    new_label: str
    old_ndcg: float
    old_abs_vs_v0: float | None
    old_rel_vs_v0: float | None
    old_vs_v0_ci: tuple[float, float] | None
    new_ndcg: float
    new_abs_vs_v0: float | None
    new_rel_vs_v0: float | None
    new_vs_v0_ci: tuple[float, float] | None
    verdict: str


@dataclass(frozen=True)
class CrossSlicePair:
    a: str
    b: str
    reason: str
    old_diff: float
    old_ci: tuple[float, float]
    old_p: float
    new_diff: float
    new_ci: tuple[float, float]
    new_p: float
    verdict: str


@dataclass(frozen=True)
class SliceAnalysis:
    slice_id: str
    relevance_unit: str | None
    resamples: int
    seed: int
    split_seed: int
    files: list[str]
    skipped: list[str]
    warnings: list[str]
    stages_found: list[str]
    stages_missing: list[str]
    n_queries: int
    dev_query_ids: list[str]
    test_query_ids: list[str]
    baseline: str | None
    systems: list[SystemSummary]
    pairs: list[PairedComparison]
    selections: list[FamilySelection]
    concentration: Concentration | None
    cross_slice: list[CrossSliceRow] = field(default_factory=list)
    cross_slice_pairs: list[CrossSlicePair] = field(default_factory=list)
    compare_slice_id: str | None = None


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _bootstrap_indices(n: int, resamples: int, seed: int) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(resamples, n), dtype=np.int64)


@lru_cache(maxsize=16)
def _sign_matrix(n: int, resamples: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed + 1)
    signs: FloatArray = rng.integers(0, 2, size=(resamples, n)).astype(np.float64) * 2.0 - 1.0
    return signs


def bootstrap_mean_ci(
    values: Sequence[float] | FloatArray,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap CI over queries. Returns (mean, low, high).

    Passing per-query *differences* gives the paired bootstrap CI of the mean difference.
    The resampled indices depend only on (n, resamples, seed), so every system with the
    same query count is resampled on identical query draws.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap an empty sample")
    idx = _bootstrap_indices(int(arr.size), resamples, seed)
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(low), float(high)


def sign_flip_p_value(
    diffs: Sequence[float] | FloatArray,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided paired randomization test: randomly flip the sign of each paired difference."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot test an empty sample")
    observed = abs(float(arr.mean()))
    signs = _sign_matrix(int(arr.size), resamples, seed)
    permuted = np.abs(signs @ arr) / arr.size
    extreme = int(np.count_nonzero(permuted >= observed - _TOL))
    return (extreme + 1) / (resamples + 1)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def split_dev_test(
    query_ids: Iterable[str], *, seed: int = DEFAULT_SPLIT_SEED
) -> tuple[list[str], list[str]]:
    """Deterministic 50/50 split: rank ids by a seeded SHA-256 of the id, first half is dev.

    Independent of the order the ids arrive in; dev gets the extra query when n is odd.
    """

    def _key(query_id: str) -> tuple[str, str]:
        digest = hashlib.sha256(f"{seed}:{query_id}".encode()).hexdigest()
        return digest, query_id

    ranked = sorted(set(query_ids), key=_key)
    half = (len(ranked) + 1) // 2
    return sorted(ranked[:half]), sorted(ranked[half:])


# --------------------------------------------------------------------------------------
# Loading and flattening
# --------------------------------------------------------------------------------------


def _stage_sort_key(stage: str) -> tuple[int, str]:
    if stage in EXPECTED_STAGES:
        return EXPECTED_STAGES.index(stage), stage
    return len(EXPECTED_STAGES), stage


def _file_variant(path: Path, stage: str, slice_id: str) -> str:
    stem = path.stem
    prefix = f"{stage}_{slice_id}"
    if stem.startswith(prefix):
        return stem[len(prefix) :].lstrip("_")
    return stem


def _descriptor(record: RunResult) -> str:
    """Record-derived qualifier so labels agree across slices regardless of file naming."""
    parts: list[str] = []
    if record.stage == "v3b":
        parts.append(record.sparse_encoder or "")
    elif record.stage == "v3c":
        sparse = f"+{record.sparse_encoder}" if record.sparse_encoder else ""
        parts.append(f"{record.embedding_model}{sparse}")
    elif record.stage.startswith("v4"):
        reranker = record.reranker_model or "rerank"
        parts.append(
            f"{reranker} over {record.sparse_encoder}" if record.sparse_encoder else reranker
        )
    # v2 is the project's default dense stage; only a different one is spelled out.
    if record.dense_stage is not None and record.dense_stage != "v2":
        parts.append(f"dense-{record.dense_stage}")
    return ", ".join(part for part in parts if part)


def _aggregate(metrics: RetrievalMetrics) -> dict[str, float]:
    out = {
        "ndcg_at_10": metrics.ndcg_at_10,
        "recall_at_10": metrics.recall_at_10,
        "mrr_at_10": metrics.mrr_at_10,
    }
    if metrics.recall_at_1 is not None:
        out["recall_at_1"] = metrics.recall_at_1
    return out


def _recompute(row: QueryEvaluation) -> QueryEvaluation:
    ranking = QueryRanking(
        query_id=row.query_id,
        retrieved_relevance_units=tuple(row.retrieved_relevance_units),
        golden_relevance_units=tuple(row.golden_relevance_units),
        latency_ms=0.0,
    )
    return evaluate_rankings([ranking])[2][0]


def _per_query_table(
    rows: Sequence[QueryEvaluation], *, where: str, warnings: list[str]
) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    mismatches = 0
    for row in rows:
        recomputed = _recompute(row)
        if abs(recomputed.ndcg_at_10 - row.ndcg_at_10) > 1e-9:
            mismatches += 1
        recall_1 = row.recall_at_1 if row.recall_at_1 is not None else recomputed.recall_at_1
        table[row.query_id] = {
            "ndcg_at_10": row.ndcg_at_10,
            "recall_at_10": row.recall_at_10,
            "mrr_at_10": row.mrr_at_10,
            "recall_at_1": recall_1 if recall_1 is not None else 0.0,
        }
    if mismatches:
        warnings.append(
            f"{where}: stored nDCG@10 differs from the value recomputed from the stored "
            f"top-10 list for {mismatches} queries (stored values are used)"
        )
    return table


def _flatten_record(record: RunResult, path: Path, warnings: list[str]) -> list[tuple[System, str]]:
    """Return (system, file variant) pairs for one record."""
    variant = _file_variant(path, record.stage, record.slice_id)
    descriptor = _descriptor(record)
    base = f"{record.stage}[{descriptor}]" if descriptor else record.stage
    headline_ndcg = record.metrics.ndcg_at_10
    systems: list[System] = []
    seen_keys: Counter[str] = Counter()

    def _add(
        *,
        mode: str,
        mode_key: str,
        metrics: RetrievalMetrics,
        rows: Sequence[QueryEvaluation],
        is_hybrid: bool,
        is_reranked: bool,
        is_headline: bool,
        sparse_encoder: str | None,
        fusion_strategy: str | None,
        reranker_model: str | None,
        pool: int | None,
        config_id: str | None,
    ) -> None:
        seen_keys[mode_key] += 1
        key = mode_key if seen_keys[mode_key] == 1 else f"{mode_key}#{seen_keys[mode_key]}"
        label = f"{base}/{key}" if key else base
        systems.append(
            System(
                label=label,
                stage=record.stage,
                source_file=path.name,
                mode=mode,
                mode_key=key,
                is_hybrid=is_hybrid,
                is_reranked=is_reranked,
                is_headline=is_headline,
                sparse_encoder=sparse_encoder,
                fusion_strategy=fusion_strategy,
                reranker_model=reranker_model,
                candidate_pool_size=pool,
                compression_config_id=config_id,
                aggregate=_aggregate(metrics),
                per_query=_per_query_table(rows, where=f"{path.name} {label}", warnings=warnings),
            )
        )

    modes: Sequence[ModeEvaluation] = record.mode_comparisons or ()
    sweeps: Sequence[CompressionEvaluation] = record.compression_sweeps or ()

    for mode in modes:
        reranked = mode.mode == "rerank" or mode.reranker_model is not None
        hybrid = mode.fusion_config is not None and not reranked
        fused = mode.fusion_config is not None
        sparse = mode.sparse_encoder or (record.sparse_encoder if fused else None)
        if mode.mode == "bm25s":
            sparse = "bm25s"
        headline = (
            abs(mode.metrics.ndcg_at_10 - headline_ndcg) <= _TOL
            and mode.mode == record.retrieval_mode
            and (not reranked or mode.candidate_pool_size == record.candidate_pool_size)
        )
        _add(
            mode=mode.mode,
            mode_key=(
                mode.label
                if mode.mode == "escalation"
                else f"rerank@{mode.candidate_pool_size}" if reranked else mode.mode
            ),
            metrics=mode.metrics,
            rows=mode.per_query,
            is_hybrid=hybrid,
            is_reranked=reranked,
            is_headline=headline,
            sparse_encoder=sparse,
            fusion_strategy=mode.fusion_config.strategy if mode.fusion_config else None,
            reranker_model=mode.reranker_model,
            pool=mode.candidate_pool_size,
            config_id=None,
        )

    for sweep in sweeps:
        hybrid = sweep.retrieval_mode != "dense" or sweep.fusion_config is not None
        _add(
            mode=sweep.retrieval_mode,
            mode_key=sweep.config.config_id(),
            metrics=sweep.metrics,
            rows=sweep.per_query,
            is_hybrid=hybrid,
            is_reranked=False,
            is_headline=sweep.config == record.compression_config,
            sparse_encoder=sweep.sparse_encoder,
            fusion_strategy=sweep.fusion_config.strategy if sweep.fusion_config else None,
            reranker_model=None,
            pool=sweep.candidate_pool_size,
            config_id=sweep.config.config_id(),
        )

    if not systems:
        reranked = record.reranker_model is not None or record.retrieval_mode == "rerank"
        _add(
            mode=record.retrieval_mode or "dense",
            mode_key="",
            metrics=record.metrics,
            rows=record.per_query,
            is_hybrid=record.fusion_config is not None and not reranked,
            is_reranked=reranked,
            is_headline=True,
            sparse_encoder=record.sparse_encoder,
            fusion_strategy=record.fusion_config.strategy if record.fusion_config else None,
            reranker_model=record.reranker_model,
            pool=record.candidate_pool_size,
            config_id=None,
        )
    return [(system, variant) for system in systems]


def _collect_gold(
    record: RunResult, path: Path, gold: dict[str, tuple[str, ...]], warnings: list[str]
) -> None:
    row_sets: list[Sequence[QueryEvaluation]] = [record.per_query]
    row_sets.extend(mode.per_query for mode in record.mode_comparisons or ())
    row_sets.extend(sweep.per_query for sweep in record.compression_sweeps or ())
    conflicts = 0
    for rows in row_sets:
        for row in rows:
            units = tuple(sorted(set(row.golden_relevance_units)))
            known = gold.setdefault(row.query_id, units)
            if known != units:
                conflicts += 1
    if conflicts:
        warnings.append(
            f"{path.name}: gold labels disagree with earlier records for {conflicts} "
            "query rows (first-seen labels are used for the diagnostics)"
        )


def load_slice(results_dir: Path, slice_id: str) -> LoadedSlice:
    """Load every record whose ``slice_id`` field equals ``slice_id`` and flatten it."""
    warnings: list[str] = []
    skipped: list[str] = []
    records: list[tuple[Path, RunResult]] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith("analysis_"):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append(f"{path.name}: unreadable ({type(exc).__name__})")
            continue
        if not isinstance(raw, dict) or raw.get("slice_id") != slice_id:
            continue
        try:
            records.append((path, RunResult.model_validate(raw)))
        except ValidationError as exc:
            skipped.append(f"{path.name}: schema mismatch ({exc.error_count()} errors)")
    records.sort(key=lambda item: (_stage_sort_key(item[1].stage), item[0].name))

    gold: dict[str, tuple[str, ...]] = {}
    flattened: list[tuple[System, str]] = []
    units = {record.relevance_unit for _, record in records}
    for path, record in records:
        _collect_gold(record, path, gold, warnings)
        flattened.extend(_flatten_record(record, path, warnings))
    if len(units) > 1:
        warnings.append(f"records disagree on relevance_unit: {sorted(units)}")

    # Disambiguate labels that collide across files with the file-name variant.
    counts = Counter(system.label for system, _ in flattened)
    systems: list[System] = []
    used: Counter[str] = Counter()
    for system, variant in flattened:
        label = system.label
        if counts[label] > 1:
            label = f"{label}~{variant or Path(system.source_file).stem}"
        used[label] += 1
        if used[label] > 1:
            label = f"{label}~{Path(system.source_file).stem}#{used[label]}"
        systems.append(system if label == system.label else _relabel(system, label))

    n_expected = len(gold)
    for system in systems:
        if system.has_per_query and len(system.per_query) != n_expected:
            warnings.append(
                f"{system.label}: has {len(system.per_query)} queries, slice has {n_expected}; "
                "comparisons use the shared queries only"
            )
    return LoadedSlice(
        slice_id=slice_id,
        systems=systems,
        gold=gold,
        files=[path.name for path, _ in records],
        skipped=skipped,
        warnings=warnings,
        relevance_unit=next(iter(sorted(units)), None),
    )


def _relabel(system: System, label: str) -> System:
    data = {name: getattr(system, name) for name in system.__dataclass_fields__}
    data["label"] = label
    return System(**data)


# --------------------------------------------------------------------------------------
# Per-system summaries and paired comparisons
# --------------------------------------------------------------------------------------


def summarize_system(system: System, *, resamples: int, seed: int) -> SystemSummary:
    if not system.has_per_query:
        return SystemSummary(
            label=system.label,
            stage=system.stage,
            source_file=system.source_file,
            mode=system.mode,
            is_hybrid=system.is_hybrid,
            is_reranked=system.is_reranked,
            is_headline=system.is_headline,
            n_queries=0,
            ci_available=False,
            ndcg_at_10=system.aggregate["ndcg_at_10"],
            ndcg_at_10_ci_low=None,
            ndcg_at_10_ci_high=None,
            recall_at_10=system.aggregate.get("recall_at_10"),
            mrr_at_10=system.aggregate.get("mrr_at_10"),
            recall_at_1=system.aggregate.get("recall_at_1"),
        )
    ids = sorted(system.per_query)
    mean, low, high = bootstrap_mean_ci(system.values(ids), resamples=resamples, seed=seed)
    return SystemSummary(
        label=system.label,
        stage=system.stage,
        source_file=system.source_file,
        mode=system.mode,
        is_hybrid=system.is_hybrid,
        is_reranked=system.is_reranked,
        is_headline=system.is_headline,
        n_queries=len(ids),
        ci_available=True,
        ndcg_at_10=mean,
        ndcg_at_10_ci_low=low,
        ndcg_at_10_ci_high=high,
        recall_at_10=system.mean(ids, "recall_at_10"),
        mrr_at_10=system.mean(ids, "mrr_at_10"),
        recall_at_1=system.mean(ids, "recall_at_1"),
    )


def _compare_arrays(
    a: FloatArray,
    b: FloatArray,
    *,
    label_a: str,
    label_b: str,
    reason: str,
    resamples: int,
    seed: int,
) -> PairedComparison:
    diffs = a - b
    diff, low, high = bootstrap_mean_ci(diffs, resamples=resamples, seed=seed)
    p_value = sign_flip_p_value(diffs, resamples=resamples, seed=seed)
    return PairedComparison(
        a=label_a,
        b=label_b,
        reason=reason,
        n_queries=int(diffs.size),
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=diff,
        ci_low=low,
        ci_high=high,
        p_value=p_value,
        p_holm=p_value,
        ci_excludes_zero=low > 0.0 or high < 0.0,
    )


def paired_comparison(
    a: System,
    b: System,
    *,
    reason: str = "",
    query_ids: Sequence[str] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> PairedComparison | None:
    """Paired nDCG@10 comparison of ``a`` minus ``b`` on their shared queries."""
    shared = set(a.per_query) & set(b.per_query)
    if query_ids is not None:
        shared &= set(query_ids)
    ids = sorted(shared)
    if not ids:
        return None
    return _compare_arrays(
        a.values(ids),
        b.values(ids),
        label_a=a.label,
        label_b=b.label,
        reason=reason,
        resamples=resamples,
        seed=seed,
    )


def _best(systems: Sequence[System], query_ids: Sequence[str]) -> System | None:
    """Highest mean nDCG@10 on ``query_ids``; ties go to the earliest system (stable)."""
    best: System | None = None
    best_mean = float("-inf")
    for system in systems:
        mean = system.mean(query_ids)
        if mean == mean and mean > best_mean + _TOL:
            best, best_mean = system, mean
    return best


def find_baseline(systems: Sequence[System]) -> System | None:
    v0 = [s for s in systems if s.stage == "v0" and s.has_per_query]
    exact = [s for s in v0 if s.label == "v0"]
    candidates = exact or v0
    return candidates[0] if candidates else None


def default_pairs(loaded: LoadedSlice) -> list[PairSpec]:
    systems = [s for s in loaded.systems if s.has_per_query]
    all_ids = loaded.query_ids
    specs: list[PairSpec] = []

    baseline = find_baseline(systems)
    if baseline is not None:
        specs.extend(
            PairSpec(s.label, baseline.label, "vs V0") for s in systems if s is not baseline
        )

    by_label = {s.label: s for s in systems}
    if "v1" in by_label and "v2" in by_label:
        specs.append(PairSpec("v2", "v1", "V2 vs V1"))

    by_file: dict[str, list[System]] = {}
    for system in systems:
        by_file.setdefault(system.source_file, []).append(system)

    dense_sweeps = {
        s.compression_config_id: s
        for s in systems
        if s.stage == "v3c" and not s.is_hybrid and s.compression_config_id is not None
    }
    for system in systems:
        if not system.is_hybrid:
            continue
        dense = next((s for s in by_file[system.source_file] if s.mode_key == "dense"), None)
        if dense is None and system.compression_config_id is not None:
            dense = dense_sweeps.get(system.compression_config_id)
        if dense is not None:
            specs.append(PairSpec(system.label, dense.label, "hybrid vs dense-only"))

    non_reranked = [s for s in systems if not s.is_reranked]
    best_first_stage = _best(non_reranked, all_ids)
    for system in systems:
        if not system.is_reranked:
            continue
        first = next((s for s in by_file[system.source_file] if not s.is_reranked), None)
        if first is not None:
            specs.append(PairSpec(system.label, first.label, "rerank vs own first stage"))
        if best_first_stage is not None:
            specs.append(
                PairSpec(system.label, best_first_stage.label, "rerank vs best non-reranked")
            )
    specs.extend(_matched_hosted_pairs(systems, by_file))
    return specs


def _matched_hosted_pairs(
    systems: Sequence[System], by_file: dict[str, list[System]]
) -> list[PairSpec]:
    """LLM (v4b) vs hosted (v4a) rerankers at the same depth over an identical first stage."""

    def first_stage(system: System) -> dict[str, dict[str, float]] | None:
        own = (s for s in by_file[system.source_file] if not s.is_reranked)
        first = next(own, None)
        return first.per_query if first is not None else None

    reranked = [s for s in systems if s.is_reranked]
    return [
        PairSpec(llm.label, hosted.label, "LLM vs hosted reranker, same pool and depth")
        for llm in reranked
        if llm.stage == "v4b"
        for hosted in reranked
        if hosted.stage == "v4a"
        and hosted.candidate_pool_size == llm.candidate_pool_size
        and hosted.sparse_encoder == llm.sparse_encoder
        and first_stage(hosted) is not None
        and first_stage(hosted) == first_stage(llm)
    ]


def run_pairs(
    loaded: LoadedSlice, specs: Sequence[PairSpec], *, resamples: int, seed: int
) -> tuple[list[PairedComparison], list[str]]:
    by_label = loaded.by_label()
    merged: dict[tuple[str, str], list[str]] = {}
    for spec in specs:
        reasons = merged.setdefault((spec.a, spec.b), [])
        if spec.reason and spec.reason not in reasons:
            reasons.append(spec.reason)

    results: list[PairedComparison] = []
    problems: list[str] = []
    for (label_a, label_b), reasons in merged.items():
        a, b = by_label.get(label_a), by_label.get(label_b)
        if a is None or b is None:
            missing = label_a if a is None else label_b
            problems.append(f"pair {label_a} vs {label_b}: unknown system {missing!r}")
            continue
        result = paired_comparison(a, b, reason="; ".join(reasons), resamples=resamples, seed=seed)
        if result is None:
            problems.append(f"pair {label_a} vs {label_b}: no shared per-query data")
            continue
        results.append(result)

    adjusted = holm_adjust([r.p_value for r in results])
    return [_with_holm(r, p) for r, p in zip(results, adjusted, strict=True)], problems


def _with_holm(result: PairedComparison, p_holm: float) -> PairedComparison:
    data = asdict(result)
    data["p_holm"] = p_holm
    return PairedComparison(**data)


# --------------------------------------------------------------------------------------
# Honest model selection
# --------------------------------------------------------------------------------------


def select_family(
    family: str,
    kind: str,
    candidates: Sequence[System],
    dev_ids: Sequence[str],
    test_ids: Sequence[str],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> FamilySelection | None:
    """Pick the family winner on dev, score it on test; contrast with picking on all queries."""
    usable = [s for s in candidates if s.has_per_query]
    if len(usable) < 2:
        return None
    shared = set(usable[0].per_query)
    for system in usable[1:]:
        shared &= set(system.per_query)
    dev = sorted(shared & set(dev_ids))
    test = sorted(shared & set(test_ids))
    all_ids = sorted(dev + test)
    if not dev or not test:
        return None

    all_winner = _best(usable, all_ids)
    dev_winner = _best(usable, dev)
    if all_winner is None or dev_winner is None:
        return None
    _, all_low, all_high = bootstrap_mean_ci(
        all_winner.values(all_ids), resamples=resamples, seed=seed
    )
    test_mean, test_low, test_high = bootstrap_mean_ci(
        dev_winner.values(test), resamples=resamples, seed=seed
    )

    # Stability: repeat the pick-on-half / score-on-other-half procedure over random halves.
    matrix = np.stack([s.values(all_ids) for s in usable])
    rng = np.random.default_rng(seed + 2)
    n = len(all_ids)
    half = (n + 1) // 2
    winner_index = usable.index(dev_winner)
    agree = 0
    held_out: list[float] = []
    for _ in range(SPLIT_STABILITY_REPEATS):
        order = rng.permutation(n)
        pick, score = order[:half], order[half:]
        chosen = int(np.argmax(matrix[:, pick].mean(axis=1)))
        agree += int(chosen == winner_index)
        held_out.append(float(matrix[chosen, score].mean()))

    all_mean = all_winner.mean(all_ids)
    return FamilySelection(
        family=family,
        kind=kind,
        candidates=[
            CandidateScore(s.label, s.mean(all_ids), s.mean(dev), s.mean(test)) for s in usable
        ],
        all_winner=all_winner.label,
        all_winner_all_mean=all_mean,
        all_winner_all_ci_low=all_low,
        all_winner_all_ci_high=all_high,
        all_winner_test_mean=all_winner.mean(test),
        dev_winner=dev_winner.label,
        dev_winner_dev_mean=dev_winner.mean(dev),
        dev_winner_test_mean=test_mean,
        dev_winner_test_ci_low=test_low,
        dev_winner_test_ci_high=test_high,
        same_winner=all_winner.label == dev_winner.label,
        optimism=all_mean - test_mean,
        split_agreement=agree / SPLIT_STABILITY_REPEATS,
        repeated_split_test_mean=float(np.mean(held_out)),
    )


def build_families(loaded: LoadedSlice) -> list[tuple[str, str, list[System]]]:
    """Families of alternatives among which the project picked a winner."""
    systems = [s for s in loaded.systems if s.has_per_query]
    by_file: dict[str, list[System]] = {}
    for system in systems:
        by_file.setdefault(system.source_file, []).append(system)

    families: list[tuple[str, str, list[System]]] = []
    for file_name, members in by_file.items():
        stage = members[0].stage
        if stage.startswith("v4"):
            reranked = [s for s in members if s.is_reranked]
            families.append((f"rerank depth in {file_name}", "rerank_depth", reranked))
        elif stage in ("v3a", "v3b"):
            hybrids = [s for s in members if s.is_hybrid]
            families.append((f"fusion mode in {file_name}", "fusion_mode", hybrids))
        elif stage == "v3c":
            families.append((f"compression config in {file_name}", "compression", members))

    # Sparse encoder across v3a/v3b records: one candidate per (encoder, fusion strategy).
    seen: set[tuple[str | None, str | None]] = set()
    encoder_candidates: list[System] = []
    for system in systems:
        if system.stage not in ("v3a", "v3b") or not system.is_hybrid:
            continue
        key = (system.sparse_encoder, system.fusion_strategy)
        if key not in seen:
            seen.add(key)
            encoder_candidates.append(system)
    if len({s.sparse_encoder for s in encoder_candidates}) > 1:
        families.append(
            (
                "sparse encoder x fusion across v3a/v3b records",
                "sparse_encoder",
                encoder_candidates,
            )
        )

    rerankers = [s for s in systems if s.is_reranked]
    if len({s.source_file for s in rerankers}) > 1:
        families.append(("reranker x depth across v4 records", "reranker", rerankers))

    non_reranked = [s for s in systems if not s.is_reranked]
    families.append(("best non-reranked pipeline", "best_first_stage", non_reranked))
    families.append(("best overall pipeline", "best_overall", systems))
    return families


# --------------------------------------------------------------------------------------
# Label concentration / popularity prior
# --------------------------------------------------------------------------------------


def popularity_ranking(
    gold: Mapping[str, Sequence[str]], fit_ids: Iterable[str], *, k: int = 10
) -> list[str]:
    """Top-k most frequent gold units among ``fit_ids`` (ties broken by unit id)."""
    counts: Counter[str] = Counter()
    for query_id in fit_ids:
        counts.update(set(gold[query_id]))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [unit for unit, _ in ranked[:k]]


def score_fixed_ranking(
    gold: Mapping[str, Sequence[str]], ranking: Sequence[str], score_ids: Sequence[str]
) -> list[QueryEvaluation]:
    """Score one query-independent ranking with the repo's own metric definitions."""
    rankings = [
        QueryRanking(
            query_id=query_id,
            retrieved_relevance_units=tuple(ranking),
            golden_relevance_units=tuple(gold[query_id]),
            latency_ms=0.0,
        )
        for query_id in score_ids
    ]
    return evaluate_rankings(rankings)[2]


def _prior_score(
    gold: Mapping[str, Sequence[str]],
    fit_ids: Sequence[str],
    score_ids: Sequence[str],
    *,
    fit_on: str,
    scored_on: str,
    resamples: int,
    seed: int,
) -> tuple[PriorScore, list[QueryEvaluation]]:
    ranking = popularity_ranking(gold, fit_ids)
    rows = score_fixed_ranking(gold, ranking, score_ids)
    mean, low, high = bootstrap_mean_ci(
        [row.ndcg_at_10 for row in rows], resamples=resamples, seed=seed
    )
    score = PriorScore(
        fit_on=fit_on,
        scored_on=scored_on,
        n_queries=len(rows),
        ranking=ranking,
        ndcg_at_10=mean,
        ndcg_at_10_ci_low=low,
        ndcg_at_10_ci_high=high,
        recall_at_10=float(np.mean([row.recall_at_10 for row in rows])),
    )
    return score, rows


def concentration_diagnostics(
    gold: Mapping[str, Sequence[str]],
    dev_ids: Sequence[str],
    test_ids: Sequence[str],
    *,
    best_dev_pipeline: System | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Concentration | None:
    if not gold:
        return None
    all_ids = sorted(gold)
    sizes = [len(set(gold[query_id])) for query_id in all_ids]
    counts: Counter[str] = Counter()
    for query_id in all_ids:
        counts.update(set(gold[query_id]))
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    total = sum(sizes)

    optimistic, _ = _prior_score(
        gold, all_ids, all_ids, fit_on="all", scored_on="all", resamples=resamples, seed=seed
    )
    honest: PriorScore | None = None
    versus: PairedComparison | None = None
    if dev_ids and test_ids:
        honest, rows = _prior_score(
            gold, dev_ids, test_ids, fit_on="dev", scored_on="test", resamples=resamples, seed=seed
        )
        if best_dev_pipeline is not None:
            ids = [row.query_id for row in rows if row.query_id in best_dev_pipeline.per_query]
            prior_by_id = {row.query_id: row.ndcg_at_10 for row in rows}
            if ids:
                versus = _compare_arrays(
                    best_dev_pipeline.values(ids),
                    np.array([prior_by_id[qid] for qid in ids], dtype=np.float64),
                    label_a=best_dev_pipeline.label,
                    label_b="popularity prior (fit on dev)",
                    reason="best dev-chosen pipeline vs popularity prior, test queries",
                    resamples=resamples,
                    seed=seed,
                )
    return Concentration(
        n_queries=len(all_ids),
        unique_gold_units=len(counts),
        total_gold_labels=total,
        gold_per_query_mean=total / len(all_ids),
        gold_per_query_median=float(statistics.median(sizes)),
        gold_per_query_min=min(sizes),
        gold_per_query_max=max(sizes),
        top10_label_coverage=sum(count for _, count in top) / total if total else 0.0,
        top_units=top,
        prior_optimistic=optimistic,
        prior_honest=honest,
        best_dev_pipeline_vs_honest_prior=versus,
    )


# --------------------------------------------------------------------------------------
# Whole-slice analysis and cross-slice table
# --------------------------------------------------------------------------------------


def analyze_slice(
    results_dir: Path,
    slice_id: str,
    *,
    pairs: Sequence[PairSpec] | None = None,
    include_default_pairs: bool = True,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[SliceAnalysis, LoadedSlice]:
    loaded = load_slice(results_dir, slice_id)
    warnings = list(loaded.warnings)
    dev_ids, test_ids = split_dev_test(loaded.query_ids, seed=split_seed)

    summaries = [summarize_system(s, resamples=resamples, seed=seed) for s in loaded.systems]
    no_ci = [s.label for s in summaries if not s.ci_available]
    if no_ci:
        warnings.append("no per-query data (aggregate only, CIs unavailable): " + ", ".join(no_ci))

    specs: list[PairSpec] = list(default_pairs(loaded)) if include_default_pairs else []
    specs.extend(pairs or ())
    comparisons, problems = run_pairs(loaded, specs, resamples=resamples, seed=seed)
    warnings.extend(problems)

    selections: list[FamilySelection] = []
    for family, kind, members in build_families(loaded):
        selection = select_family(
            family, kind, members, dev_ids, test_ids, resamples=resamples, seed=seed
        )
        if selection is not None:
            selections.append(selection)

    usable = [s for s in loaded.systems if s.has_per_query]
    concentration = concentration_diagnostics(
        loaded.gold,
        dev_ids,
        test_ids,
        best_dev_pipeline=_best(usable, dev_ids),
        resamples=resamples,
        seed=seed,
    )

    baseline = find_baseline(loaded.systems)
    stages = sorted({s.stage for s in loaded.systems}, key=_stage_sort_key)
    analysis = SliceAnalysis(
        slice_id=slice_id,
        relevance_unit=loaded.relevance_unit,
        resamples=resamples,
        seed=seed,
        split_seed=split_seed,
        files=loaded.files,
        skipped=loaded.skipped,
        warnings=warnings,
        stages_found=stages,
        stages_missing=[stage for stage in EXPECTED_STAGES if stage not in stages],
        n_queries=len(loaded.gold),
        dev_query_ids=dev_ids,
        test_query_ids=test_ids,
        baseline=baseline.label if baseline else None,
        systems=summaries,
        pairs=comparisons,
        selections=selections,
        concentration=concentration,
    )
    return analysis, loaded


def _vs_baseline(
    system: System, baseline: System | None, *, resamples: int, seed: int
) -> tuple[float | None, float | None, tuple[float, float] | None]:
    if baseline is None or system is baseline:
        return (0.0, 0.0, None) if baseline is not None else (None, None, None)
    result = paired_comparison(system, baseline, resamples=resamples, seed=seed)
    if result is None:
        return None, None, None
    relative = result.diff / result.mean_b if result.mean_b > 0.0 else None
    return result.diff, relative, (result.ci_low, result.ci_high)


def _verdict(
    old_delta: float | None,
    old_ci: tuple[float, float] | None,
    new_delta: float | None,
    new_ci: tuple[float, float] | None,
) -> str:
    if old_ci is None or new_ci is None or old_delta is None or new_delta is None:
        return "n/a"

    def _state(delta: float, ci: tuple[float, float]) -> str:
        if ci[0] > 0.0:
            return "gain"
        if ci[1] < 0.0:
            return "loss"
        return "unclear(+)" if delta >= 0.0 else "unclear(-)"

    old_state, new_state = _state(old_delta, old_ci), _state(new_delta, new_ci)
    if old_state == "gain" and new_state == "gain":
        return "survives"
    if old_state == "gain":
        return f"does not survive ({new_state})"
    return f"old {old_state} -> new {new_state}"


def cross_slice_table(
    old: LoadedSlice, new: LoadedSlice, *, resamples: int, seed: int
) -> list[CrossSliceRow]:
    """Old vs new nDCG@10 for systems with the same label, plus per-stage headline rows."""
    old_base, new_base = find_baseline(old.systems), find_baseline(new.systems)
    rows: list[CrossSliceRow] = []

    def _row(key: str, kind: str, old_system: System, new_system: System) -> CrossSliceRow:
        old_abs, old_rel, old_ci = _vs_baseline(
            old_system, old_base, resamples=resamples, seed=seed
        )
        new_abs, new_rel, new_ci = _vs_baseline(
            new_system, new_base, resamples=resamples, seed=seed
        )
        return CrossSliceRow(
            key=key,
            kind=kind,
            old_label=old_system.label,
            new_label=new_system.label,
            old_ndcg=old_system.mean(sorted(old_system.per_query)),
            old_abs_vs_v0=old_abs,
            old_rel_vs_v0=old_rel,
            old_vs_v0_ci=old_ci,
            new_ndcg=new_system.mean(sorted(new_system.per_query)),
            new_abs_vs_v0=new_abs,
            new_rel_vs_v0=new_rel,
            new_vs_v0_ci=new_ci,
            verdict=_verdict(old_abs, old_ci, new_abs, new_ci),
        )

    old_by_label = {s.label: s for s in old.systems if s.has_per_query}
    for system in new.systems:
        match = old_by_label.get(system.label)
        if system.has_per_query and match is not None:
            rows.append(_row(system.label, "same label", match, system))

    def _headlines(loaded: LoadedSlice) -> dict[str, System]:
        out: dict[str, System] = {}
        for stage in sorted({s.stage for s in loaded.systems}, key=_stage_sort_key):
            members = [
                s for s in loaded.systems if s.stage == stage and s.is_headline and s.has_per_query
            ]
            best = _best(members, loaded.query_ids)
            if best is not None:
                out[stage] = best
        return out

    # Stage headlines are only added when the two slices' headline configs differ, since
    # identical configs are already covered by the same-label rows above.
    old_head, new_head = _headlines(old), _headlines(new)
    for stage, new_system in new_head.items():
        old_system = old_head.get(stage)
        if old_system is not None and old_system.label != new_system.label:
            rows.append(
                _row(
                    f"{stage} headline", "stage headline, different configs", old_system, new_system
                )
            )
    return rows


def cross_slice_pairs(
    old_pairs: Sequence[PairedComparison], new_pairs: Sequence[PairedComparison]
) -> list[CrossSlicePair]:
    """Paired comparisons (same A and B labels) that exist on both slices, side by side."""
    old_by_key = {(p.a, p.b): p for p in old_pairs}
    rows: list[CrossSlicePair] = []
    for new in new_pairs:
        old = old_by_key.get((new.a, new.b))
        if old is None:
            continue
        rows.append(
            CrossSlicePair(
                a=new.a,
                b=new.b,
                reason=new.reason,
                old_diff=old.diff,
                old_ci=(old.ci_low, old.ci_high),
                old_p=old.p_value,
                new_diff=new.diff,
                new_ci=(new.ci_low, new.ci_high),
                new_p=new.p_value,
                verdict=_verdict(
                    old.diff, (old.ci_low, old.ci_high), new.diff, (new.ci_low, new.ci_high)
                ),
            )
        )
    return rows


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def _f(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None or value != value else f"{value:.{digits}f}"


def _signed(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None or value != value else f"{value:+.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None or value != value else f"{value * 100:+.0f}%"


def _ci(low: float | None, high: float | None, *, signed: bool = False) -> str:
    if low is None or high is None:
        return "n/a"
    fmt = _signed if signed else _f
    return f"[{fmt(low)}, {fmt(high)}]"


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def render_markdown(analysis: SliceAnalysis) -> str:
    a = analysis
    out: list[str] = [f"# Offline analysis: slice `{a.slice_id}`", ""]
    out += [
        f"- Records found ({len(a.files)}): " + (", ".join(f"`{f}`" for f in a.files) or "none"),
        f"- Stages found: {', '.join(a.stages_found) or 'none'}; "
        f"not yet present: {', '.join(a.stages_missing) or 'none'}",
        f"- Queries: {a.n_queries} (dev {len(a.dev_query_ids)} / test {len(a.test_query_ids)}, "
        f"split = SHA-256 rank of query_id, split seed {a.split_seed}); "
        f"relevance unit: {a.relevance_unit or 'n/a'}",
        f"- Uncertainty: {a.resamples:,} bootstrap resamples over queries, 95% percentile "
        f"intervals, seed {a.seed}; p-values from a two-sided paired sign-flip test "
        f"({a.resamples:,} draws); `p (Holm)` adjusts across every pair listed below.",
    ]
    out += [f"- Skipped: {item}" for item in a.skipped]
    out += [f"- Warning: {item}" for item in a.warnings]
    out.append("")

    out += ["## 1. Label concentration", ""]
    c = a.concentration
    if c is None:
        out += ["No per-query gold labels available.", ""]
    else:
        out += [
            f"- {c.unique_gold_units} unique gold units across {c.n_queries} queries "
            f"({c.total_gold_labels} query-unit labels).",
            f"- Gold units per query: mean {c.gold_per_query_mean:.1f}, median "
            f"{c.gold_per_query_median:g}, min {c.gold_per_query_min}, "
            f"max {c.gold_per_query_max}.",
            f"- The 10 most frequent gold units account for {c.top10_label_coverage:.1%} "
            "of all labels.",
            "",
            "Query-independent popularity prior (same 10 units returned for every query):",
            "",
        ]
        priors = [c.prior_optimistic] + ([c.prior_honest] if c.prior_honest else [])
        out += _table(
            ["frequencies from", "scored on", "n", "nDCG@10", "95% CI", "Recall@10"],
            (
                [
                    p.fit_on,
                    p.scored_on,
                    str(p.n_queries),
                    _f(p.ndcg_at_10),
                    _ci(p.ndcg_at_10_ci_low, p.ndcg_at_10_ci_high),
                    _f(p.recall_at_10),
                ]
                for p in priors
            ),
        )
        v = c.best_dev_pipeline_vs_honest_prior
        if v is not None:
            out += [
                "",
                f"Best pipeline chosen on dev (`{v.a}`) vs the dev-fitted prior, on the "
                f"{v.n_queries} test queries: {_f(v.mean_a)} vs {_f(v.mean_b)}, difference "
                f"{_signed(v.diff)} {_ci(v.ci_low, v.ci_high, signed=True)}, p={_p(v.p_value)}.",
            ]
        out.append("")

    out += ["## 2. Systems", ""]
    if a.systems:
        out += _table(
            ["system", "n", "nDCG@10", "95% CI", "Recall@10", "MRR@10", "Recall@1", "file"],
            (
                [
                    f"`{s.label}`" + (" (headline)" if s.is_headline else ""),
                    str(s.n_queries) if s.ci_available else "aggregate",
                    _f(s.ndcg_at_10),
                    _ci(s.ndcg_at_10_ci_low, s.ndcg_at_10_ci_high)
                    if s.ci_available
                    else "unavailable",
                    _f(s.recall_at_10),
                    _f(s.mrr_at_10),
                    _f(s.recall_at_1),
                    s.source_file,
                ]
                for s in a.systems
            ),
        )
    else:
        out.append("No systems found.")
    out.append("")

    out += ["## 3. Paired comparisons (nDCG@10, A minus B)", ""]
    if a.pairs:
        out += _table(
            ["A", "B", "why", "n", "A", "B", "diff", "95% CI", "p", "p (Holm)", "CI excl. 0"],
            (
                [
                    f"`{p.a}`",
                    f"`{p.b}`",
                    p.reason,
                    str(p.n_queries),
                    _f(p.mean_a),
                    _f(p.mean_b),
                    _signed(p.diff),
                    _ci(p.ci_low, p.ci_high, signed=True),
                    _p(p.p_value),
                    _p(p.p_holm),
                    "yes" if p.ci_excludes_zero else "no",
                ]
                for p in a.pairs
            ),
        )
        if any("best non-reranked" in p.reason for p in a.pairs):
            out += [
                "",
                "The opponent in `rerank vs best non-reranked` is the non-reranked system with "
                "the highest all-query nDCG@10, i.e. the strongest available opponent.",
            ]
    else:
        out.append("No pairs could be formed.")
    out.append("")

    out += ["## 4. Honest model selection", ""]
    if a.selections:
        out += [
            "`picked on all` is the figure obtained by choosing the winner on the same "
            "queries it is reported on (optimistic). `picked on dev -> test` chooses on the "
            "dev half and reports the untouched test half. `agreement` is the share of "
            f"{SPLIT_STABILITY_REPEATS:,} random half-splits that pick the same winner as the "
            "dev half; `repeated-split` is the mean held-out nDCG@10 of the per-split winner.",
            "",
        ]
        out += _table(
            [
                "family",
                "k",
                "picked on all",
                "nDCG@10 (all)",
                "95% CI",
                "picked on dev",
                "nDCG@10 (test)",
                "95% CI",
                "same pick",
                "agreement",
                "repeated-split",
            ],
            (
                [
                    s.family,
                    str(len(s.candidates)),
                    f"`{s.all_winner}`",
                    _f(s.all_winner_all_mean),
                    _ci(s.all_winner_all_ci_low, s.all_winner_all_ci_high),
                    f"`{s.dev_winner}`",
                    _f(s.dev_winner_test_mean),
                    _ci(s.dev_winner_test_ci_low, s.dev_winner_test_ci_high),
                    "yes" if s.same_winner else "no",
                    f"{s.split_agreement:.0%}",
                    _f(s.repeated_split_test_mean),
                ]
                for s in a.selections
            ),
        )
    else:
        out.append("No family has two or more alternatives with per-query data yet.")
    out.append("")

    if a.compare_slice_id is not None:
        out += [f"## 5. Old (`{a.compare_slice_id}`) vs new (`{a.slice_id}`)", ""]
        if a.cross_slice:
            out += [
                "Lift is against each slice's own V0 (absolute difference, relative lift, "
                "paired 95% CI of the difference). `survives` means the gain over V0 has a "
                "CI above zero on both slices. The slices differ in corpus and relevance "
                "unit, so absolute scores are not comparable across columns, and a relative "
                "lift over a near-zero V0 is large by construction: read the absolute "
                "difference and its CI.",
                "",
            ]
            out += _table(
                [
                    "system",
                    "match",
                    "old nDCG@10",
                    "old vs V0",
                    "old 95% CI",
                    "new nDCG@10",
                    "new vs V0",
                    "new 95% CI",
                    "verdict",
                ],
                (
                    [
                        f"`{r.new_label}`"
                        if r.old_label == r.new_label
                        else f"{r.key}: old `{r.old_label}` / new `{r.new_label}`",
                        r.kind,
                        _f(r.old_ndcg),
                        f"{_signed(r.old_abs_vs_v0)} ({_pct(r.old_rel_vs_v0)})",
                        _ci(*r.old_vs_v0_ci, signed=True) if r.old_vs_v0_ci else "n/a",
                        _f(r.new_ndcg),
                        f"{_signed(r.new_abs_vs_v0)} ({_pct(r.new_rel_vs_v0)})",
                        _ci(*r.new_vs_v0_ci, signed=True) if r.new_vs_v0_ci else "n/a",
                        r.verdict,
                    ]
                    for r in a.cross_slice
                ),
            )
        else:
            out.append("No system is present in both slices yet.")
        if a.cross_slice_pairs:
            out += [
                "",
                "Paired comparisons available on both slices (nDCG@10, A minus B):",
                "",
            ]
            out += _table(
                ["A", "B", "why", "old diff", "old 95% CI", "new diff", "new 95% CI", "verdict"],
                (
                    [
                        f"`{r.a}`",
                        f"`{r.b}`",
                        r.reason,
                        _signed(r.old_diff),
                        _ci(*r.old_ci, signed=True),
                        _signed(r.new_diff),
                        _ci(*r.new_ci, signed=True),
                        r.verdict,
                    ]
                    for r in a.cross_slice_pairs
                ),
            )
        out.append("")
    return "\n".join(out)


def render_summary(analysis: SliceAnalysis) -> str:
    a = analysis
    lines = [
        f"slice {a.slice_id}: {len(a.files)} records, {len(a.systems)} systems, "
        f"{a.n_queries} queries; stages {', '.join(a.stages_found) or 'none'}"
        + (f"; missing {', '.join(a.stages_missing)}" if a.stages_missing else "")
    ]
    c = a.concentration
    if c is not None:
        honest = c.prior_honest
        lines.append(
            f"labels: {c.unique_gold_units} unique gold units, {c.gold_per_query_mean:.1f} per "
            f"query; popularity prior nDCG@10 {_f(c.prior_optimistic.ndcg_at_10)} (all->all)"
            + (f", {_f(honest.ndcg_at_10)} (dev->test)" if honest else "")
        )
    ranked = sorted(a.systems, key=lambda s: -s.ndcg_at_10)
    for s in ranked[:5]:
        ci = _ci(s.ndcg_at_10_ci_low, s.ndcg_at_10_ci_high) if s.ci_available else "CI n/a"
        lines.append(f"  {s.label}: nDCG@10 {_f(s.ndcg_at_10)} {ci}")
    for sel in a.selections:
        if sel.kind == "best_overall":
            lines.append(
                f"best overall: picked on all {sel.all_winner} = {_f(sel.all_winner_all_mean)}; "
                f"picked on dev {sel.dev_winner} -> test {_f(sel.dev_winner_test_mean)} "
                f"{_ci(sel.dev_winner_test_ci_low, sel.dev_winner_test_ci_high)}"
            )
    significant = sum(1 for p in a.pairs if p.ci_excludes_zero)
    holm = sum(1 for p in a.pairs if p.p_holm < 0.05)
    lines.append(
        f"pairs: {len(a.pairs)} compared, {significant} with a CI excluding 0, "
        f"{holm} with Holm-adjusted p<0.05"
    )
    if a.compare_slice_id is not None:
        survive = sum(1 for r in a.cross_slice if r.verdict == "survives")
        for r in a.cross_slice_pairs:
            if "vs V0" not in r.reason:
                lines.append(
                    f"  {r.a} vs {r.b}: old {_signed(r.old_diff)} "
                    f"{_ci(*r.old_ci, signed=True)}, new {_signed(r.new_diff)} "
                    f"{_ci(*r.new_ci, signed=True)} -> {r.verdict}"
                )
        lines.append(
            f"vs {a.compare_slice_id}: {len(a.cross_slice)} matched rows, {survive} gains over "
            "V0 survive"
        )
    return "\n".join(lines)


def _json_default(value: object) -> Any:
    if isinstance(value, float) and value != value:
        return None
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if value == value else None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def write_outputs(analysis: SliceAnalysis, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"analysis_{analysis.slice_id}.md"
    json_path = output_dir / f"analysis_{analysis.slice_id}.json"
    md_path.write_text(render_markdown(analysis) + "\n", encoding="utf-8")
    payload = json.dumps(_clean(asdict(analysis)), indent=2, default=_json_default)
    json_path.write_text(payload + "\n", encoding="utf-8")
    return md_path, json_path


def run(
    results_dir: Path,
    slice_id: str,
    *,
    compare_slice: str | None = None,
    output_dir: Path | None = None,
    pairs: Sequence[PairSpec] | None = None,
    include_default_pairs: bool = True,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[SliceAnalysis, Path, Path]:
    analysis, loaded = analyze_slice(
        results_dir,
        slice_id,
        pairs=pairs,
        include_default_pairs=include_default_pairs,
        resamples=resamples,
        seed=seed,
        split_seed=split_seed,
    )
    if compare_slice is not None:
        old = load_slice(results_dir, compare_slice)
        old_pairs, _ = run_pairs(old, default_pairs(old), resamples=resamples, seed=seed)
        data = {name: getattr(analysis, name) for name in analysis.__dataclass_fields__}
        data["compare_slice_id"] = compare_slice
        data["cross_slice"] = cross_slice_table(old, loaded, resamples=resamples, seed=seed)
        data["cross_slice_pairs"] = cross_slice_pairs(old_pairs, analysis.pairs)
        analysis = SliceAnalysis(**data)
    md_path, json_path = write_outputs(analysis, output_dir or results_dir)
    return analysis, md_path, json_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m contextual_retrieval.analysis",
        description="Offline uncertainty, honest-selection and label-concentration analysis.",
    )
    parser.add_argument("--slice", required=True, dest="slice_id", help="slice id to analyse")
    parser.add_argument("--compare-slice", default=None, help="older slice for the side-by-side")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None, help="default: results dir")
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        default=[],
        metavar=("A", "B"),
        help="extra paired comparison A minus B by system label (repeatable)",
    )
    parser.add_argument(
        "--no-default-pairs", action="store_true", help="only run the --pair comparisons"
    )
    args = parser.parse_args(argv)

    analysis, md_path, json_path = run(
        args.results_dir,
        args.slice_id,
        compare_slice=args.compare_slice,
        output_dir=args.output_dir,
        pairs=[PairSpec(a, b, "requested") for a, b in args.pair],
        include_default_pairs=not args.no_default_pairs,
        resamples=args.resamples,
        seed=args.seed,
        split_seed=args.split_seed,
    )
    print(render_summary(analysis))
    for warning in analysis.skipped + analysis.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"wrote {md_path} and {json_path}")
    return 0 if analysis.systems else 1


if __name__ == "__main__":
    raise SystemExit(main())
