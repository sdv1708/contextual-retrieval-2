"""Stage V5 evaluation: threshold sweep, dev/test selection, control arms, gate diagnostics.

Everything here consumes relevance labels (through per-query metrics) and therefore runs strictly
after retrieval. Arrays are aligned to one query order throughout.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata

from contextual_retrieval.analysis import bootstrap_mean_ci, sign_flip_p_value, split_dev_test
from contextual_retrieval.domain import (
    ArmComparison,
    ArmScore,
    ConfidenceSignals,
    GateSignalSummary,
    GateThresholds,
    HubCheck,
    QueryEvaluation,
    QueryRanking,
    RandomGateControl,
    RepeatedSplitCheck,
    RetrievalMetrics,
    ThresholdPoint,
)
from contextual_retrieval.escalation import is_confident
from contextual_retrieval.evaluation import compute_latency_metrics, evaluate_rankings

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]
Subset = Literal["all", "dev", "test"]

RANDOM_GATE_SEEDS = 1_000
REPEATED_SPLITS = 1_000
_METRICS = (
    "ndcg_at_10",
    "recall_at_1",
    "hit_at_1",
    "recall_at_5",
    "recall_at_10",
    "mrr_at_10",
)


@dataclass(frozen=True)
class ArmData:
    """Per-query outcome of one arm: metrics (n x 6), total latency, and cost beyond V4a."""

    metrics: FloatArray
    latency_ms: FloatArray
    added_cost_usd: FloatArray

    @property
    def ndcg(self) -> FloatArray:
        return self.metrics[:, 0]


def arm_data(
    rows: Sequence[QueryEvaluation],
    latency_ms: Sequence[float],
    added_cost_usd: Sequence[float],
) -> ArmData:
    return ArmData(
        metrics=np.array(
            [[float(getattr(row, name) or 0.0) for name in _METRICS] for row in rows],
            dtype=np.float64,
        ),
        latency_ms=np.array(latency_ms, dtype=np.float64),
        added_cost_usd=np.array(added_cost_usd, dtype=np.float64),
    )


def route(base: ArmData, escalated: ArmData, mask: BoolArray) -> ArmData:
    """Per-query choice between the two paths: escalated where ``mask``, base elsewhere."""
    return ArmData(
        metrics=np.where(mask[:, None], escalated.metrics, base.metrics),
        latency_ms=np.where(mask, escalated.latency_ms, base.latency_ms),
        added_cost_usd=np.where(mask, escalated.added_cost_usd, base.added_cost_usd),
    )


def mean_metrics(data: ArmData, idx: IntArray | None = None) -> RetrievalMetrics:
    rows = data.metrics if idx is None else data.metrics[idx]
    return RetrievalMetrics(**dict(zip(_METRICS, rows.mean(axis=0).tolist(), strict=True)))


def rescued_regressed(
    base: ArmData, escalated: ArmData, mask: BoolArray
) -> tuple[BoolArray, BoolArray]:
    """Rescued/regressed = per-query nDCG@10 strictly above/below the un-escalated result."""
    return mask & (escalated.ndcg > base.ndcg), mask & (escalated.ndcg < base.ndcg)


def escalation_mask(
    signals: Sequence[ConfidenceSignals], thresholds: GateThresholds
) -> BoolArray:
    return np.array([not is_confident(signal, thresholds) for signal in signals], dtype=np.bool_)


def split_indices(query_ids: Sequence[str]) -> tuple[IntArray, IntArray]:
    dev, _ = split_dev_test(query_ids)
    dev_set = set(dev)
    is_dev = np.array([qid in dev_set for qid in query_ids], dtype=np.bool_)
    return np.flatnonzero(is_dev), np.flatnonzero(~is_dev)


# --------------------------------------------------------------------------------------
# Threshold sweep
# --------------------------------------------------------------------------------------


def sweep_thresholds(
    signals: Sequence[ConfidenceSignals],
    base: ArmData,
    escalated: ArmData,
    *,
    top1_grid: Sequence[float],
    margin_grid: Sequence[float],
    dev_idx: IntArray,
    test_idx: IntArray,
) -> tuple[list[ThresholdPoint], list[BoolArray]]:
    """Score every grid point by re-routing already computed per-query outcomes."""
    points: list[ThresholdPoint] = []
    masks: list[BoolArray] = []
    base_mean = float(base.ndcg.mean())
    full_gain = float(escalated.ndcg.mean()) - base_mean
    for top1 in sorted(set(top1_grid)):
        for margin in sorted(set(margin_grid)):
            thresholds = GateThresholds(top1=top1, margin=margin)
            mask = escalation_mask(signals, thresholds)
            gated = route(base, escalated, mask)
            rescued, regressed = rescued_regressed(base, escalated, mask)
            metrics = mean_metrics(gated)
            rate = float(mask.mean())
            masks.append(mask)
            points.append(
                ThresholdPoint(
                    thresholds=thresholds,
                    escalated_queries=int(mask.sum()),
                    escalation_rate=rate,
                    rescued_queries=int(rescued.sum()),
                    regressed_queries=int(regressed.sum()),
                    metrics=metrics,
                    ndcg_lift_vs_base=metrics.ndcg_at_10 - base_mean,
                    random_gate_expected_ndcg=base_mean + rate * full_gain,
                    latency=compute_latency_metrics(gated.latency_ms.tolist()),
                    incremental_cost_per_query_usd=float(gated.added_cost_usd.mean()),
                    dev_ndcg_at_10=float(gated.ndcg[dev_idx].mean()),
                    test_ndcg_at_10=float(gated.ndcg[test_idx].mean()) if test_idx.size else 0.0,
                )
            )
    seen: set[tuple[float, float]] = set()
    for point in points:
        # Many grid points route identically; flag only the first of each outcome.
        outcome = (point.escalation_rate, point.metrics.ndcg_at_10)
        duplicate = outcome in seen
        seen.add(outcome)
        point.pareto_optimal = not duplicate and not any(
            other.escalation_rate <= point.escalation_rate
            and other.metrics.ndcg_at_10 >= point.metrics.ndcg_at_10
            and (
                other.escalation_rate < point.escalation_rate
                or other.metrics.ndcg_at_10 > point.metrics.ndcg_at_10
            )
            for other in points
        )
    return points, masks


def select_point(ndcg: FloatArray, rates: FloatArray) -> int:
    """Highest nDCG@10; ties go to the lower escalation rate, then to the earlier grid point."""
    best = ndcg.max()
    tied = np.flatnonzero(ndcg >= best - 1e-12)
    return int(tied[np.argmin(rates[tied])])


def select_on_dev(
    base: ArmData, escalated: ArmData, masks: Sequence[BoolArray], dev_idx: IntArray
) -> int:
    ndcg = np.array([route(base, escalated, mask).ndcg[dev_idx].mean() for mask in masks])
    rates = np.array([mask[dev_idx].mean() for mask in masks])
    return select_point(ndcg, rates)


# --------------------------------------------------------------------------------------
# Arms, controls, and comparisons
# --------------------------------------------------------------------------------------


def score_arm(
    name: str,
    data: ArmData,
    subset: Subset,
    idx: IntArray,
    *,
    mask: BoolArray | None = None,
    achievable: bool = True,
    with_latency: bool = True,
) -> ArmScore:
    _, low, high = bootstrap_mean_ci(data.ndcg[idx])
    return ArmScore(
        arm=name,
        subset=subset,
        n_queries=int(idx.size),
        escalation_rate=float(mask[idx].mean()) if mask is not None else None,
        metrics=mean_metrics(data, idx),
        ndcg_ci_low=low,
        ndcg_ci_high=high,
        latency=compute_latency_metrics(data.latency_ms[idx].tolist()) if with_latency else None,
        incremental_cost_per_query_usd=float(data.added_cost_usd[idx].mean()),
        achievable=achievable,
    )


def compare(
    a_name: str, a: FloatArray, b_name: str, b: FloatArray, subset: Subset, idx: IntArray
) -> ArmComparison:
    diffs = a[idx] - b[idx]
    diff, low, high = bootstrap_mean_ci(diffs)
    return ArmComparison(
        a=a_name,
        b=b_name,
        subset=subset,
        n_queries=int(idx.size),
        diff=diff,
        ci_low=low,
        ci_high=high,
        p_value=sign_flip_p_value(diffs),
    )


def expected_random_gate(base: ArmData, escalated: ArmData, rate: float) -> ArmData:
    """Exact per-query expectation of a gate that escalates each Query with probability rate."""
    return ArmData(
        metrics=base.metrics + rate * (escalated.metrics - base.metrics),
        latency_ms=base.latency_ms + rate * (escalated.latency_ms - base.latency_ms),
        added_cost_usd=rate * escalated.added_cost_usd,
    )


def random_gate_control(
    base: ArmData,
    escalated: ArmData,
    mask: BoolArray,
    subset: Literal["all", "test"],
    idx: IntArray,
    *,
    seeds: int = RANDOM_GATE_SEEDS,
) -> RandomGateControl:
    """Escalate the same number of Queries as the gate, chosen uniformly at random, per seed."""
    count = int(mask[idx].sum())
    gain = (escalated.ndcg - base.ndcg)[idx]
    base_mean = float(base.ndcg[idx].mean())
    means = np.array(
        [
            base_mean
            + gain[np.random.default_rng(seed).permutation(idx.size)[:count]].sum() / idx.size
            for seed in range(seeds)
        ]
    )
    gate = float(route(base, escalated, mask).ndcg[idx].mean())
    low, high = np.quantile(means, [0.025, 0.975])
    return RandomGateControl(
        subset=subset,
        escalated_queries=count,
        seeds=seeds,
        mean_ndcg_at_10=float(means.mean()),
        p2_5_ndcg_at_10=float(low),
        p97_5_ndcg_at_10=float(high),
        gate_ndcg_at_10=gate,
        share_of_seeds_at_or_above_gate=float((means >= gate - 1e-12).mean()),
    )


def repeated_split_check(
    base: ArmData,
    escalated: ArmData,
    masks: Sequence[BoolArray],
    *,
    repeats: int = REPEATED_SPLITS,
    seed: int = 0,
) -> RepeatedSplitCheck:
    """Repeat "choose thresholds on one half, score on the other" over random halves.

    The single official split decides the operating point; this only shows how much that verdict
    depends on the luck of one split.
    """
    unique = np.unique(np.array(masks), axis=0)
    gated = np.where(unique, escalated.ndcg, base.ndcg)
    n = base.ndcg.size
    half = (n + 1) // 2
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(repeats):
        order = rng.permutation(n)
        dev, test = order[:half], order[half:]
        pick = select_point(gated[:, dev].mean(axis=1), unique[:, dev].mean(axis=1))
        rate = float(unique[pick, test].mean())
        base_mean = float(base.ndcg[test].mean())
        all_mean = float(escalated.ndcg[test].mean())
        rows.append(
            (
                base_mean,
                float(gated[pick, test].mean()),
                base_mean + rate * (all_mean - base_mean),
                all_mean,
                rate,
            )
        )
    table = np.array(rows)
    means = table.mean(axis=0)
    return RepeatedSplitCheck(
        repeats=repeats,
        mean_test_base=float(means[0]),
        mean_test_gated=float(means[1]),
        mean_test_random_gate=float(means[2]),
        mean_test_escalate_all=float(means[3]),
        mean_test_escalation_rate=float(means[4]),
        share_gated_above_base=float((table[:, 1] > table[:, 0] + 1e-12).mean()),
        share_gated_above_random=float((table[:, 1] > table[:, 2] + 1e-12).mean()),
    )


# --------------------------------------------------------------------------------------
# Gate signal and hub diagnostics
# --------------------------------------------------------------------------------------


def _percentiles(values: FloatArray) -> dict[str, float]:
    if values.size == 0:
        return {}
    points = (5, 25, 50, 75, 95)
    return {
        **{f"p{p}": float(np.percentile(values, p)) for p in points},
        "mean": float(values.mean()),
    }


def _spearman(x: FloatArray, y: FloatArray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = float(rx.std()), float(ry.std())
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def _spearman_ci(
    x: FloatArray, y: FloatArray, *, resamples: int = 2_000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, x.size, size=(resamples, x.size))
    low, high = np.quantile([_spearman(x[d], y[d]) for d in draws], [0.025, 0.975])
    return float(low), float(high)


def _auc(positive: FloatArray, negative: FloatArray) -> float:
    """P(signal of an above-median Query > signal of the rest), ties counted half."""
    if positive.size == 0 or negative.size == 0:
        return 0.5
    ranks: Any = rankdata(np.concatenate([positive, negative]))
    u = float(ranks[: positive.size].sum()) - positive.size * (positive.size + 1) / 2.0
    return u / (positive.size * negative.size)


def summarize_signals(
    signals: Sequence[ConfidenceSignals],
    base_ndcg: FloatArray,
    gain: FloatArray | None,
) -> list[GateSignalSummary]:
    median = float(np.median(base_ndcg))
    above = base_ndcg > median
    # When over half the Queries already score the maximum, split "at the median" from "below".
    at_median = not above.any()
    if at_median:
        above = base_ndcg >= median
    columns: list[tuple[Literal["top1_score", "score_margin"], FloatArray]] = [
        ("top1_score", np.array([s.top1_score for s in signals], dtype=np.float64)),
        ("score_margin", np.array([s.score_margin for s in signals], dtype=np.float64)),
    ]
    return [
        GateSignalSummary(
            signal=name,
            percentiles=_percentiles(values),
            percentiles_base_above_median=_percentiles(values[above]),
            percentiles_base_not_above_median=_percentiles(values[~above]),
            n_above_median=int(above.sum()),
            n_not_above_median=int((~above).sum()),
            base_ndcg_median=median,
            at_median_counts_as_above=at_median,
            auc_above_median=_auc(values[above], values[~above]),
            spearman_vs_base_ndcg=_spearman(values, base_ndcg),
            spearman_vs_base_ndcg_ci=_spearman_ci(values, base_ndcg),
            spearman_vs_escalation_gain=_spearman(values, gain) if gain is not None else None,
            spearman_vs_escalation_gain_ci=(
                _spearman_ci(values, gain) if gain is not None else None
            ),
        )
        for name, values in columns
    ]


def resolve_hub(gold: Sequence[Sequence[str]], configured: str | None) -> tuple[str, int]:
    """The configured hub unit, else the most frequent gold unit, with its gold-Query count."""
    counts = Counter(unit for units in gold for unit in set(units))
    if configured is None:
        if not counts:
            return "", 0
        configured = min(counts, key=lambda u: (-counts[u], u))
    return configured, counts[configured]


def hub_free_ndcg(
    rankings: Sequence[Sequence[str]], gold: Sequence[Sequence[str]], hub: str
) -> tuple[FloatArray, IntArray]:
    """Per-query nDCG@10 without the hub, and the indices of Queries that keep a gold unit."""
    kept = [i for i, units in enumerate(gold) if any(unit != hub for unit in units)]
    values = np.zeros(len(gold), dtype=np.float64)
    for i in kept:
        row = QueryRanking(
            query_id=str(i),
            retrieved_relevance_units=tuple(u for u in rankings[i] if u != hub)[:10],
            golden_relevance_units=tuple(u for u in gold[i] if u != hub),
            latency_ms=0.0,
        )
        values[i] = evaluate_rankings([row])[0].ndcg_at_10
    return values, np.array(kept, dtype=np.int64)


def hub_check(
    arm: str,
    rankings: Sequence[Sequence[str]],
    gold: Sequence[Sequence[str]],
    hub: str,
    hub_queries: int,
    subset: Subset,
    idx: IntArray,
) -> HubCheck:
    """Rank-1 share of the hub, and nDCG@10 once it is removed from rankings and gold sets.

    ``rankings`` must be the full reranked pools, so that removal promotes rank 11. Queries whose
    only gold unit is the hub have nothing left to find and are excluded from the second number.
    """
    picked = [int(i) for i in idx]

    def _ndcg(drop: bool) -> tuple[float, int]:
        rows = [
            QueryRanking(
                query_id=str(i),
                retrieved_relevance_units=tuple(
                    u for u in rankings[i] if not (drop and u == hub)
                )[:10],
                golden_relevance_units=tuple(u for u in gold[i] if not (drop and u == hub)),
                latency_ms=0.0,
            )
            for i in picked
        ]
        kept = [row for row in rows if row.golden_relevance_units]
        return (evaluate_rankings(kept)[0].ndcg_at_10 if kept else 0.0), len(kept)

    without, n_without = _ndcg(True)
    return HubCheck(
        hub_unit=hub,
        queries_with_hub_gold=hub_queries,
        arm=arm,
        subset=subset,
        rank1_is_hub_rate=sum(1 for i in picked if rankings[i][:1] and rankings[i][0] == hub)
        / len(picked),
        ndcg_at_10=_ndcg(False)[0],
        ndcg_at_10_without_hub=without,
        n_queries_without_hub=n_without,
    )
