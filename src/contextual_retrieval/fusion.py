from __future__ import annotations

from collections.abc import Sequence

from contextual_retrieval.domain import FusionConfig, RetrievedChunk


def _canonicalize_hits(hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate by chunk_id keeping max score and break ties deterministically."""
    best: dict[str, RetrievedChunk] = {}
    for hit in hits:
        prev = best.get(hit.chunk_id)
        if prev is None or hit.score > prev.score:
            best[hit.chunk_id] = hit
    return sorted(best.values(), key=lambda h: (-h.score, h.chunk_id))


def _normalize_canonical(canonical: Sequence[RetrievedChunk]) -> dict[str, float]:
    if not canonical:
        return {}
    hi = canonical[0].score
    lo = canonical[-1].score
    span = hi - lo
    if span == 0.0:
        fill = 1.0 if hi > 0.0 else 0.0
        return {hit.chunk_id: fill for hit in canonical}
    return {hit.chunk_id: (hit.score - lo) / span for hit in canonical}


def min_max_normalize_scores(hits: Sequence[RetrievedChunk]) -> dict[str, float]:
    """Normalize hit scores into [0, 1]; constant positive lists map to 1.0."""
    return _normalize_canonical(_canonicalize_hits(hits))


def rrf_fuse(
    dense_hits: Sequence[RetrievedChunk],
    sparse_hits: Sequence[RetrievedChunk],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    if k <= 0:
        raise ValueError(f"RRF k must be positive, got {k}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    scores: dict[str, float] = {}
    doc_ids: dict[str, str] = {}

    for hits in (dense_hits, sparse_hits):
        for rank, hit in enumerate(_canonicalize_hits(hits), start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            doc_ids[hit.chunk_id] = hit.doc_id

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ranked = ranked[:limit]
    return [
        RetrievedChunk(chunk_id=chunk_id, doc_id=doc_ids[chunk_id], score=score)
        for chunk_id, score in ranked
    ]


def weighted_linear_fuse(
    dense_hits: Sequence[RetrievedChunk],
    sparse_hits: Sequence[RetrievedChunk],
    *,
    dense_weight: float = 0.7,
    sparse_weight: float = 0.3,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    if dense_weight < 0.0 or sparse_weight < 0.0:
        raise ValueError(
            f"Fusion weights must be non-negative, got dense={dense_weight}, sparse={sparse_weight}"
        )
    weight_sum = dense_weight + sparse_weight
    if weight_sum <= 0.0:
        raise ValueError("dense_weight + sparse_weight must be positive")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    w_dense = dense_weight / weight_sum
    w_sparse = sparse_weight / weight_sum

    dense_canon = _canonicalize_hits(dense_hits) if w_dense > 0.0 else []
    sparse_canon = _canonicalize_hits(sparse_hits) if w_sparse > 0.0 else []
    dense_norm = _normalize_canonical(dense_canon)
    sparse_norm = _normalize_canonical(sparse_canon)

    doc_ids: dict[str, str] = {}
    for hit in dense_canon:
        doc_ids[hit.chunk_id] = hit.doc_id
    for hit in sparse_canon:
        doc_ids.setdefault(hit.chunk_id, hit.doc_id)

    fused: list[tuple[str, float]] = [
        (
            chunk_id,
            w_dense * dense_norm.get(chunk_id, 0.0) + w_sparse * sparse_norm.get(chunk_id, 0.0),
        )
        for chunk_id in doc_ids
    ]
    ranked = sorted(fused, key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ranked = ranked[:limit]
    return [
        RetrievedChunk(chunk_id=chunk_id, doc_id=doc_ids[chunk_id], score=score)
        for chunk_id, score in ranked
    ]


def fuse_candidates(
    dense_hits: Sequence[RetrievedChunk],
    sparse_hits: Sequence[RetrievedChunk],
    config: FusionConfig,
    *,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    if config.strategy == "rrf":
        return rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k, limit=limit)
    return weighted_linear_fuse(
        dense_hits,
        sparse_hits,
        dense_weight=config.dense_weight,
        sparse_weight=config.sparse_weight,
        limit=limit,
    )
