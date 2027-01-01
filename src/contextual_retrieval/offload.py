"""Stage V4c: export Candidate Pools for off-machine scoring and import the scores.

Imported scores land in the Artifact Cache under exactly the key a normal rerank run looks up, so
the run replays them as cache hits with no GPU and no API call. Each device's measurement is also
kept under its own key: importing GPU scores never erases what was measured on CPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    Chunk,
    LatencyMetrics,
    Query,
    RerankOffloadInfo,
    RerankResponse,
    RunResult,
)
from contextual_retrieval.evaluation import compute_latency_metrics
from contextual_retrieval.offload_scorer import (
    BUNDLE_KIND,
    SCHEMA_VERSION,
    BundleError,
    content_sha256,
    passage_id,
    probability,
    validate_bundle,
    validate_scores,
)
from contextual_retrieval.registry import RerankerSpec
from contextual_retrieval.reranker import (
    RERANK_NAMESPACE,
    CachedRerankEntry,
    rerank_cache_payload,
)

MEASUREMENT_NAMESPACE = "rerank_offload_measurements"
DEVICE_LABELS = {"cpu": "CPU", "cuda": "GPU"}

# Two runs of the same model on different hardware or precision should agree at least this well.
# Label-free, and fixed before the float32/float16/bfloat16 CPU comparison in guide 09 was run.
MAX_MEAN_ABS_DIFF = 0.02
MIN_MEAN_SPEARMAN = 0.98
MIN_TOP10_OVERLAP = 0.90


class OffloadScoresMissingError(RuntimeError):
    """The Artifact Cache has no imported scores for a requested Candidate Pool."""


class OffloadedReranker:
    """Cache-only Reranker: scoring happens elsewhere, so a cache miss is an error."""

    def __init__(self, model_spec: RerankerSpec) -> None:
        self._model_spec = model_spec

    @property
    def model_spec(self) -> RerankerSpec:
        return self._model_spec

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        raise OffloadScoresMissingError(
            f"No imported {self._model_spec.model_id} scores for query '{query.query_id}' over "
            f"{len(candidates)} candidates. Export the pools with 'cr2 rerank-export', score the "
            "bundle with notebooks/v4c_colab_reranker.ipynb, then run 'cr2 rerank-import'."
        )


def model_section(spec: RerankerSpec) -> dict[str, Any]:
    if spec.provider != "open_weight":
        raise ValueError(f"{spec.model_id} is not an open-weight reranker")
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "recipe": spec.scoring_recipe,
        "instruction": spec.instruction,
        "max_length": spec.max_tokens_per_pair,
    }


def build_bundle(
    spec: RerankerSpec,
    slice_id: str,
    pool_depths: Sequence[int],
    first_stage: Mapping[str, Any],
    pools: Sequence[tuple[Query, Sequence[Chunk]]],
) -> dict[str, Any]:
    """Bundle queries and deduplicated passages. Gold labels are deliberately left out."""
    depths = sorted(pool_depths)
    passages: dict[str, str] = {}
    queries: list[dict[str, Any]] = []
    for query, candidates in pools:
        kept = list(candidates)[: depths[-1]]
        ids = [passage_id(chunk.content) for chunk in kept]
        for pid, chunk in zip(ids, kept, strict=True):
            if passages.setdefault(pid, chunk.content) != chunk.content:
                raise BundleError(f"Passage id collision on {pid}")
        queries.append(
            {
                "query_id": query.query_id,
                "text": query.text,
                "chunk_ids": [chunk.chunk_id for chunk in kept],
                "passage_ids": ids,
            }
        )
    bundle: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": BUNDLE_KIND,
        "slice_id": slice_id,
        "model": model_section(spec),
        "pool_depths": depths,
        "first_stage": dict(first_stage),
        "passages": passages,
        "queries": queries,
    }
    bundle["bundle_sha256"] = content_sha256(bundle, "bundle_sha256")
    validate_bundle(bundle)
    return bundle


@dataclass(frozen=True)
class ScoreAgreement:
    """How closely two score files for the same bundle agree (no relevance labels involved)."""

    depth: int
    pairs: int
    mean_abs_diff: float
    max_abs_diff: float
    mean_spearman: float
    top1_agreement: float
    mean_top10_overlap: float

    @property
    def consistent(self) -> bool:
        return (
            self.mean_abs_diff <= MAX_MEAN_ABS_DIFF
            and self.mean_spearman >= MIN_MEAN_SPEARMAN
            and self.mean_top10_overlap >= MIN_TOP10_OVERLAP
        )


def score_agreement(first: Mapping[str, Any], second: Mapping[str, Any]) -> ScoreAgreement:
    if first["bundle_sha256"] != second["bundle_sha256"]:
        raise BundleError("Score files belong to different bundles and cannot be compared")
    depth = min(first["pool_depths"][-1], second["pool_depths"][-1])
    other = {row["query_id"]: row["margins"][:depth] for row in second["queries"]}
    diffs: list[float] = []
    spearmans: list[float] = []
    top1: list[bool] = []
    overlaps: list[float] = []
    for row in first["queries"]:
        a = np.asarray(row["margins"][:depth], dtype=np.float64)
        b = np.asarray(other[row["query_id"]], dtype=np.float64)
        if a.size < 2:
            continue
        diffs.extend(
            abs(probability(x) - probability(y)) for x, y in zip(a, b, strict=True)
        )
        rho = float(spearmanr(a, b).statistic)
        spearmans.append(rho if np.isfinite(rho) else 0.0)
        order_a, order_b = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")
        k = min(10, a.size)
        top1.append(bool(order_a[0] == order_b[0]))
        overlaps.append(len(set(order_a[:k].tolist()) & set(order_b[:k].tolist())) / k)
    if not diffs:
        raise BundleError("No query has enough candidates to compare")
    return ScoreAgreement(
        depth=depth,
        pairs=len(diffs),
        mean_abs_diff=float(np.mean(diffs)),
        max_abs_diff=float(np.max(diffs)),
        mean_spearman=float(np.mean(spearmans)),
        top1_agreement=float(np.mean(top1)),
        mean_top10_overlap=float(np.mean(overlaps)),
    )


@dataclass(frozen=True)
class ImportSummary:
    slice_id: str
    model_id: str
    device_type: str
    device_name: str
    pool_depths: tuple[int, ...]
    entries_written: int
    entries_replaced: int


def _measurement_payload(payload: Mapping[str, Any], device_type: str) -> dict[str, Any]:
    return {**payload, "device_type": device_type}


def import_scores(
    cache: ArtifactCache,
    spec: RerankerSpec,
    bundle: dict[str, Any],
    scores: dict[str, Any],
) -> ImportSummary:
    """Validate everything first, then write one cache entry per (query, pool depth)."""
    validate_bundle(bundle)
    validate_scores(scores, bundle)
    if bundle["model"] != model_section(spec):
        raise BundleError(
            f"Bundle model {bundle['model']} does not match the registry {model_section(spec)}"
        )
    environment = scores["environment"]
    device_type = environment["device_type"]
    rows = {row["query_id"]: row for row in scores["queries"]}

    active: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    measured: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for depth in scores["pool_depths"]:
        for query in bundle["queries"]:
            row = rows[query["query_id"]]
            texts = [bundle["passages"][pid] for pid in query["passage_ids"][:depth]]
            if not texts:
                continue
            payload = rerank_cache_payload(spec, query["text"], texts)
            key = cache.make_key(RERANK_NAMESPACE, payload)
            if key in active:  # pool shallower than two depths, or a repeated query text
                continue
            entry = CachedRerankEntry(
                scores=[probability(margin) for margin in row["margins"][:depth]],
                total_tokens=sum(row["tokens"][:depth]),
                latency_ms=sum(s["latency_ms"] for s in row["segments"] if s["start"] < depth),
            )
            value = {
                **entry.model_dump(),
                "offload": {
                    "environment": environment,
                    "bundle_sha256": scores["bundle_sha256"],
                    "scores_sha256": scores["scores_sha256"],
                },
            }
            active[key] = (payload, value)
            measured.append((_measurement_payload(payload, device_type), value))

    previous = cache.get_many(RERANK_NAMESPACE, [payload for payload, _ in active.values()])
    cache.put_many(MEASUREMENT_NAMESPACE, measured)
    cache.put_many(RERANK_NAMESPACE, list(active.values()))
    return ImportSummary(
        slice_id=bundle["slice_id"],
        model_id=spec.model_id,
        device_type=device_type,
        device_name=environment["device_name"],
        pool_depths=tuple(scores["pool_depths"]),
        entries_written=len(active),
        entries_replaced=sum(entry is not None for entry in previous),
    )


def _device_latencies(
    cache: ArtifactCache,
    device_type: str,
    payloads_by_depth: Mapping[int, Sequence[dict[str, Any]]],
) -> tuple[dict[int, LatencyMetrics] | None, dict[str, Any] | None]:
    """Latency per depth for one device; a depth counts only if every query was measured."""
    by_depth: dict[int, LatencyMetrics] = {}
    environment: dict[str, Any] | None = None
    for depth, payloads in payloads_by_depth.items():
        entries = cache.get_many(
            MEASUREMENT_NAMESPACE, [_measurement_payload(p, device_type) for p in payloads]
        )
        if not entries or any(entry is None for entry in entries):
            continue
        by_depth[depth] = compute_latency_metrics([e["latency_ms"] for e in entries if e])
        environment = entries[0]["offload"]["environment"] if entries[0] else None
    return by_depth or None, environment


def attach_offload_info(
    result: RunResult,
    cache_path: Path,
    spec: RerankerSpec,
    requests_by_depth: Mapping[int, Sequence[tuple[str, Sequence[str]]]],
) -> RunResult:
    """Record which device produced the scores, and label every latency with its device."""
    payloads_by_depth = {
        depth: [rerank_cache_payload(spec, query, docs) for query, docs in requests if docs]
        for depth, requests in requests_by_depth.items()
    }
    with ArtifactCache(cache_path) as cache:
        entries = [
            entry
            for payloads in payloads_by_depth.values()
            for entry in cache.get_many(RERANK_NAMESPACE, payloads)
        ]
        sources = [entry["offload"] for entry in entries if entry and "offload" in entry]
        if not sources or len(sources) != len(entries):
            return result  # scored by an injected local Reranker, not by an import
        if len({source["scores_sha256"] for source in sources}) != 1:
            raise BundleError(
                "The requested pool depths mix scores from different score files; "
                "re-import one score file that covers every depth"
            )
        cpu_latency, cpu_environment = _device_latencies(cache, "cpu", payloads_by_depth)
        gpu_latency, gpu_environment = _device_latencies(cache, "cuda", payloads_by_depth)

    source = sources[0]
    device = source["environment"]["device_type"]
    info = RerankOffloadInfo(
        score_device=device,
        model_revision=spec.revision or "",
        scoring_recipe=spec.scoring_recipe or "",
        instruction=spec.instruction or "",
        bundle_sha256=source["bundle_sha256"],
        scores_sha256=source["scores_sha256"],
        cpu_environment=cpu_environment,
        gpu_environment=gpu_environment,
        cpu_latency_by_depth=cpu_latency,
        gpu_latency_by_depth=gpu_latency,
        gpu_latency_status="measured" if gpu_latency else "not measured",
    )
    modes = [
        mode.model_copy(update={"label": f"{mode.label} [{DEVICE_LABELS[device]} latency]"})
        if mode.mode == "rerank"
        else mode
        for mode in result.mode_comparisons or []
    ]
    return result.model_copy(update={"rerank_offload": info, "mode_comparisons": modes})
