from __future__ import annotations

from pathlib import Path

import bm25s
import pytest

from contextual_retrieval.domain import Chunk, FusionConfig, RetrievedChunk, SparseVectorData
from contextual_retrieval.fusion import (
    fuse_candidates,
    min_max_normalize_scores,
    rrf_fuse,
    weighted_linear_fuse,
)
from contextual_retrieval.index import QdrantLocalIndex
from contextual_retrieval.registry import SparseEncoderSpec
from contextual_retrieval.sparse import BM25SSparseEncoder


def test_bm25s_encoder_and_qdrant_sparse_match_native_bm25s_scores(tmp_path: Path) -> None:
    corpus_texts = [
        "def verify_jwt_signature(token, secret): return verify_jwt_signature",
        "invoice settlement billing ledger payment retry",
        "jwt token auth middleware verify header",
        "",
    ]
    queries = [
        "verify jwt token verify",
        "billing ledger",
        "nonexistent_symbol_xyz",
    ]
    spec = SparseEncoderSpec(method="lucene", k1=1.5, b=0.75, stopwords="en")
    encoder = BM25SSparseEncoder(spec)
    doc_sparse = encoder.fit_transform_corpus(corpus_texts)
    query_sparse = encoder.encode_queries(queries)

    assert len(doc_sparse) == len(corpus_texts)
    assert doc_sparse[3] == SparseVectorData(indices=(), values=())
    assert query_sparse[2] == SparseVectorData(indices=(), values=())
    assert encoder.vocab_size > 0

    # Compare against direct bm25s.BM25.retrieve()
    tok = bm25s.tokenize(corpus_texts, stopwords="en", return_ids=True, show_progress=False)
    native = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    native.index(tok, show_progress=False)
    q_tok = bm25s.tokenize(queries, stopwords="en", return_ids=False, show_progress=False)
    native_docs, native_scores = native.retrieve(q_tok, k=len(corpus_texts), show_progress=False)

    chunks = [
        Chunk(chunk_id=f"c{i}", doc_id=f"d{i}", original_index=0, content=text)
        for i, text in enumerate(corpus_texts)
    ]
    dense_vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    with QdrantLocalIndex(tmp_path / "qdrant") as index:
        index.recreate_collection("hybrid_col", 4, enable_sparse=True)
        index.index_chunks("hybrid_col", chunks, dense_vecs, sparse_vectors=doc_sparse)

        # Hybrid collection serves both dense and sparse queries cleanly.
        dense_hits = index.search_dense("hybrid_col", [0.0, 1.0, 0.0, 0.0], limit=2)
        assert dense_hits[0].chunk_id == "c1"

        for qi, q_sv in enumerate(query_sparse):
            qdrant_hits = index.search_sparse("hybrid_col", q_sv, limit=len(corpus_texts))
            qdrant_map = {h.chunk_id: h.score for h in qdrant_hits}
            native_map = {
                f"c{int(doc_i)}": float(sc)
                for doc_i, sc in zip(native_docs[qi], native_scores[qi], strict=True)
                if float(sc) > 0.0
            }
            assert set(qdrant_map) == set(native_map)
            for cid, expected in native_map.items():
                assert qdrant_map[cid] == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_bm25s_encoder_handles_empty_and_stopwords_only_corpora() -> None:
    spec = SparseEncoderSpec(stopwords="en")

    unfitted = BM25SSparseEncoder(spec)
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.encode_queries(["hello"])

    empty_enc = BM25SSparseEncoder(spec)
    assert empty_enc.fit_transform_corpus([]) == []
    assert empty_enc.encode_queries(["hello"]) == [SparseVectorData(indices=(), values=())]

    stop_enc = BM25SSparseEncoder(spec)
    doc_vecs = stop_enc.fit_transform_corpus(["", "the and of", "in to a"])
    assert doc_vecs == [SparseVectorData(indices=(), values=())] * 3
    assert stop_enc.vocab_size == 0
    assert stop_enc.encode_queries(["the and"]) == [SparseVectorData(indices=(), values=())]

    # Disabling stopwords via empty tuple or empty string retains English stopwords.
    for disabled_sw in ((), ""):
        no_stop = BM25SSparseEncoder(SparseEncoderSpec(stopwords=disabled_sw))
        vecs = no_stop.fit_transform_corpus(["the alpha", "beta gamma"])
        assert len(vecs[0].indices) == 2
        assert len(no_stop.encode_queries(["the"])[0].indices) == 1


def test_rrf_fuse_exact_rank_math_and_overlap_promotion() -> None:
    dense = [
        RetrievedChunk(chunk_id="c_dense_only", doc_id="d1", score=0.95),
        RetrievedChunk(chunk_id="c_both", doc_id="d2", score=0.80),
        RetrievedChunk(chunk_id="c_low", doc_id="d3", score=0.50),
    ]
    sparse = [
        RetrievedChunk(chunk_id="c_sparse_only", doc_id="d4", score=15.0),
        RetrievedChunk(chunk_id="c_both", doc_id="d2", score=12.0),
    ]

    fused = rrf_fuse(dense, sparse, k=60)

    # c_both appears at rank 2 in both lists -> 2 / 62 > 1 / 61 for single-list rank-1 hits.
    assert [h.chunk_id for h in fused] == [
        "c_both",
        "c_dense_only",
        "c_sparse_only",
        "c_low",
    ]
    assert fused[0].score == pytest.approx(1.0 / 62.0 + 1.0 / 62.0)
    assert fused[1].score == pytest.approx(1.0 / 61.0)
    assert fused[2].score == pytest.approx(1.0 / 61.0)
    assert fused[3].score == pytest.approx(1.0 / 63.0)

    limited = rrf_fuse(dense, sparse, k=10, limit=2)
    assert len(limited) == 2
    assert limited[0].chunk_id == "c_both"
    assert limited[0].score == pytest.approx(2.0 / 12.0)


def test_rrf_fuse_deterministic_tie_breaking_across_input_permutations() -> None:
    # c_a: rank 2 dense + rank 1 sparse; c_b: rank 1 dense + rank 2 sparse -> exact score tie.
    dense = [
        RetrievedChunk(chunk_id="c_b", doc_id="d1", score=0.9),
        RetrievedChunk(chunk_id="c_a", doc_id="d2", score=0.8),
    ]
    sparse = [
        RetrievedChunk(chunk_id="c_a", doc_id="d2", score=10.0),
        RetrievedChunk(chunk_id="c_b", doc_id="d1", score=8.0),
    ]
    fused_1 = rrf_fuse(dense, sparse, k=60)
    fused_2 = rrf_fuse(sparse, dense, k=60)

    assert [h.chunk_id for h in fused_1] == ["c_a", "c_b"]
    assert [h.chunk_id for h in fused_2] == ["c_a", "c_b"]
    assert fused_1[0].score == pytest.approx(fused_1[1].score)

    # Equal raw scores in input list still assign canonical lexicographical ranks.
    tied_dense_1 = [
        RetrievedChunk(chunk_id="c_z", doc_id="dz", score=0.7),
        RetrievedChunk(chunk_id="c_a", doc_id="da", score=0.7),
    ]
    tied_dense_2 = list(reversed(tied_dense_1))
    assert rrf_fuse(tied_dense_1, [], k=60) == rrf_fuse(tied_dense_2, [], k=60)
    assert [h.chunk_id for h in rrf_fuse(tied_dense_1, [], k=60)] == ["c_a", "c_z"]


def test_min_max_normalize_scores_edge_cases() -> None:
    assert min_max_normalize_scores([]) == {}

    # Negative-to-positive range normalizes cleanly into [0, 1].
    norm = min_max_normalize_scores(
        [
            RetrievedChunk(chunk_id="c1", doc_id="d1", score=-0.2),
            RetrievedChunk(chunk_id="c2", doc_id="d2", score=0.3),
            RetrievedChunk(chunk_id="c3", doc_id="d3", score=0.8),
        ]
    )
    assert norm == {
        "c3": pytest.approx(1.0),
        "c2": pytest.approx(0.5),
        "c1": pytest.approx(0.0),
    }

    # Single-hit and constant positive lists map to 1.0 (not 0.0).
    single = min_max_normalize_scores([RetrievedChunk(chunk_id="c1", doc_id="d1", score=7.5)])
    assert single == {"c1": pytest.approx(1.0)}

    const_pos = min_max_normalize_scores(
        [
            RetrievedChunk(chunk_id="c2", doc_id="d2", score=3.0),
            RetrievedChunk(chunk_id="c1", doc_id="d1", score=3.0),
        ]
    )
    assert const_pos == {"c1": pytest.approx(1.0), "c2": pytest.approx(1.0)}

    # Constant zero or negative scores map to 0.0.
    const_zero = min_max_normalize_scores([RetrievedChunk(chunk_id="c1", doc_id="d1", score=0.0)])
    assert const_zero == {"c1": pytest.approx(0.0)}


def test_weighted_linear_fuse_math_weight_normalization_and_tie_breaking() -> None:
    dense = [
        RetrievedChunk(chunk_id="c1", doc_id="d1", score=0.9),  # norm = 1.0
        RetrievedChunk(chunk_id="c2", doc_id="d2", score=0.7),  # norm = 0.5
        RetrievedChunk(chunk_id="c3", doc_id="d3", score=0.5),  # norm = 0.0
    ]
    sparse = [
        RetrievedChunk(chunk_id="c2", doc_id="d2", score=20.0),  # norm = 1.0
        RetrievedChunk(chunk_id="c4", doc_id="d4", score=10.0),  # norm = 0.0
    ]

    # Unnormalized weights (3.0, 1.0) normalize to (0.75, 0.25).
    fused = weighted_linear_fuse(dense, sparse, dense_weight=3.0, sparse_weight=1.0)
    score_by_id = {h.chunk_id: h.score for h in fused}
    assert score_by_id["c1"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.0)
    assert score_by_id["c2"] == pytest.approx(0.75 * 0.5 + 0.25 * 1.0)
    assert score_by_id["c3"] == pytest.approx(0.0)
    assert score_by_id["c4"] == pytest.approx(0.0)
    # c3 and c4 tie at 0.0 -> deterministic lexicographical order c3 before c4.
    assert [h.chunk_id for h in fused] == ["c1", "c2", "c3", "c4"]

    # Sparse-heavy weights flip c2 ahead of c1.
    sparse_heavy = weighted_linear_fuse(dense, sparse, dense_weight=0.2, sparse_weight=0.8)
    assert [h.chunk_id for h in sparse_heavy[:2]] == ["c2", "c1"]

    # Empty sparse list gracefully preserves dense ranking.
    dense_only = weighted_linear_fuse(dense, [], dense_weight=0.7, sparse_weight=0.3, limit=2)
    assert [h.chunk_id for h in dense_only] == ["c1", "c2"]
    assert dense_only[0].score == pytest.approx(0.7)

    # Extreme weights (1.0/0.0 and 0.0/1.0) exclude zero-weighted source from tie-breaking.
    pure_dense_lin = weighted_linear_fuse(dense, sparse, dense_weight=1.0, sparse_weight=0.0)
    assert [h.chunk_id for h in pure_dense_lin] == ["c1", "c2", "c3"]
    pure_sparse_lin = weighted_linear_fuse(dense, sparse, dense_weight=0.0, sparse_weight=1.0)
    assert [h.chunk_id for h in pure_sparse_lin] == ["c2", "c4"]

    # Exact symmetric tie breaks deterministically by chunk_id.
    tie_dense = [RetrievedChunk(chunk_id="c_b", doc_id="d1", score=0.9)]
    tie_sparse = [RetrievedChunk(chunk_id="c_a", doc_id="d2", score=12.0)]
    tied = weighted_linear_fuse(tie_dense, tie_sparse, dense_weight=0.5, sparse_weight=0.5)
    assert [h.chunk_id for h in tied] == ["c_a", "c_b"]
    assert tied[0].score == pytest.approx(0.5)
    assert tied[1].score == pytest.approx(0.5)


def test_fusion_validation_and_dispatch() -> None:
    dense = [RetrievedChunk(chunk_id="c1", doc_id="d1", score=0.9)]
    sparse = [RetrievedChunk(chunk_id="c2", doc_id="d2", score=5.0)]

    rrf_out = fuse_candidates(dense, sparse, FusionConfig(strategy="rrf", rrf_k=30), limit=2)
    lin_out = fuse_candidates(
        dense,
        sparse,
        FusionConfig(strategy="linear", dense_weight=0.8, sparse_weight=0.2),
        limit=2,
    )
    assert rrf_out[0].score == pytest.approx(1.0 / 31.0)
    assert [h.chunk_id for h in lin_out] == ["c1", "c2"]
    assert lin_out[0].score == pytest.approx(0.8)

    with pytest.raises(ValueError, match="RRF k"):
        rrf_fuse(dense, sparse, k=0)
    with pytest.raises(ValueError, match="non-negative"):
        weighted_linear_fuse(dense, sparse, dense_weight=-0.1, sparse_weight=0.5)
    with pytest.raises(ValueError, match="positive"):
        weighted_linear_fuse(dense, sparse, dense_weight=0.0, sparse_weight=0.0)
    with pytest.raises(ValueError, match="positive"):
        rrf_fuse(dense, sparse, limit=0)
