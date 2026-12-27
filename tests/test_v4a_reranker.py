from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import pytrec_eval
from typer.testing import CliRunner
from voyageai.error import RateLimitError

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.cli import app
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    ContextualizedEmbeddingBatch,
    Corpus,
    Document,
    EmbeddingBatch,
    InputType,
    Query,
    RerankResponse,
    RetrievedChunk,
    RunResult,
    SparseVectorData,
)
from contextual_retrieval.evaluation import project_to_relevance_units
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v4a_cost,
    run_stage_v4a,
)
from contextual_retrieval.registry import (
    ModelSpec,
    RegistryConfig,
    RerankerSpec,
    SparseEncoderSpec,
    load_registry,
)
from contextual_retrieval.reranker import (
    RERANK_NAMESPACE,
    CachedReranker,
    VoyageReranker,
    estimate_rerank_tokens,
    rerank_cache_payload,
)


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


@dataclass
class _FakeVoyageItem:
    index: int
    relevance_score: float


@dataclass
class _FakeVoyageRerankResponse:
    results: list[_FakeVoyageItem]
    total_tokens: int


class _FakeVoyageClient:
    def __init__(
        self,
        scores_by_text: dict[str, float],
        *,
        fail_times: int = 0,
        override_results: list[_FakeVoyageItem] | None = None,
    ) -> None:
        self._scores_by_text = scores_by_text
        self._remaining_failures = fail_times
        self._override_results = override_results
        self.calls: list[dict[str, Any]] = []

    def rerank(
        self,
        *,
        query: str,
        documents: list[str],
        model: str,
        top_k: int | None = None,
        truncation: bool = True,
    ) -> _FakeVoyageRerankResponse:
        self.calls.append(
            {
                "query": query,
                "documents": list(documents),
                "model": model,
                "top_k": top_k,
                "truncation": truncation,
            }
        )
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RateLimitError("transient 429")  # type: ignore[no-untyped-call]

        if self._override_results is not None:
            return _FakeVoyageRerankResponse(results=self._override_results, total_tokens=100)

        items = [
            _FakeVoyageItem(index=idx, relevance_score=self._scores_by_text.get(doc, 0.1))
            for idx, doc in enumerate(documents)
        ]
        # Return out-of-order (sorted descending like Voyage API) to test index remapping.
        items.sort(key=lambda it: -it.relevance_score)
        q_tok = _word_counter(query)
        total_tokens = sum(q_tok + _word_counter(doc) for doc in documents)
        return _FakeVoyageRerankResponse(results=items, total_tokens=total_tokens)


class _CountingFakeReranker:
    """Deterministic local Reranker that scores chunks matching GOLDEN_EVIDENCE highest."""

    def __init__(
        self,
        model_spec: RerankerSpec,
        *,
        latency_per_candidate_ms: float = 2.0,
    ) -> None:
        self._spec = model_spec
        self._latency_per_candidate_ms = latency_per_candidate_ms
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_spec(self) -> RerankerSpec:
        return self._spec

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        self.calls.append((query.query_id, [c.chunk_id for c in candidates]))
        q_tok = _word_counter(query.text)
        scored: list[tuple[Chunk, float]] = []
        total_tokens = 0
        for chunk in candidates:
            total_tokens += q_tok + _word_counter(chunk.content)
            if "GOLDEN_EVIDENCE" in chunk.content:
                score = 0.96
            elif "SECONDARY_GOLD" in chunk.content:
                score = 0.88
            elif "NEAR_MISS" in chunk.content:
                score = 0.45
            else:
                score = 0.12
            scored.append((chunk, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        if top_k is not None:
            scored = scored[:top_k]
        hits = tuple(
            RetrievedChunk(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, score=score)
            for chunk, score in scored
        )
        chunks = tuple(chunk for chunk, _ in scored)
        return RerankResponse(
            hits=hits,
            chunks=chunks,
            total_tokens=total_tokens,
            latency_ms=self._latency_per_candidate_ms * len(candidates),
        )


class _FakeContextualizedEmbedder:
    """Ranks DISTRACTOR chunks above GOLDEN_EVIDENCE so first-stage hybrid needs reranking."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.doc_calls = 0
        self.query_calls = 0

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch:
        self.doc_calls += 1
        doc_vectors: list[list[list[float]]] = []
        for doc in documents:
            vecs: list[list[float]] = []
            for chunk in doc:
                if "HIGH_FIRST_STAGE" in chunk:
                    vecs.append([0.99, 0.14, 0.0, 0.0])
                elif "MID_FIRST_STAGE" in chunk:
                    vecs.append([0.85, 0.52, 0.0, 0.0])
                elif "DEEP_GOLDEN" in chunk:
                    # Ranked outside top-10 by dense alone, rescued at N=20.
                    vecs.append([0.55, 0.83, 0.0, 0.0])
                elif "GOLDEN_EVIDENCE" in chunk or "SECONDARY_GOLD" in chunk:
                    vecs.append([0.75, 0.66, 0.0, 0.0])
                else:
                    vecs.append([0.1, 0.99, 0.0, 0.0])
            doc_vectors.append(vecs)
        tokens = sum(_word_counter(c) for doc in documents for c in doc)
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=tokens)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        self.query_calls += 1
        return EmbeddingBatch(
            vectors=[[1.0, 0.0, 0.0, 0.0] for _ in queries],
            total_tokens=sum(_word_counter(q) for q in queries),
        )


class _FakeLearnedSparseEncoder:
    def __init__(self, spec: SparseEncoderSpec) -> None:
        self._spec = spec
        self.calls: int = 0

    @property
    def encoder_spec(self) -> SparseEncoderSpec:
        return self._spec

    def encode(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> list[SparseVectorData]:
        self.calls += 1
        vectors: list[SparseVectorData] = []
        for text in texts:
            weights: dict[int, float] = {}
            if input_type == "query":
                weights[1] = 1.0
                weights[2] = 0.5
            else:
                if "HIGH_FIRST_STAGE" in text:
                    weights[1] = 2.5
                elif "MID_FIRST_STAGE" in text:
                    weights[1] = 1.6
                elif "DEEP_GOLDEN" in text:
                    weights[2] = 0.9
                elif "GOLDEN_EVIDENCE" in text or "SECONDARY_GOLD" in text:
                    weights[1] = 1.2
                else:
                    weights[3] = 0.2
            ordered = sorted(weights.items())
            vectors.append(
                SparseVectorData(
                    indices=tuple(k for k, _ in ordered),
                    values=tuple(v for _, v in ordered),
                )
            )
        return vectors


def _write_test_registry(tmp_path: Path, *, top_k: int = 10) -> Path:
    cfg = tmp_path / "registry.toml"
    cfg.write_text(
        f"""
[paths]
raw_data_dir = "raw"
cache_dir = "cache"
qdrant_dir = "qdrant"
results_dir = "results"

[defaults]
stage = "v4a"
slice = "direct-codebase"
top_k = {top_k}
candidate_pool_size = {top_k}

[index]
distance = "cosine"
upsert_batch_size = 16

[stages.v0]
description = "V0 baseline"
embedding_model = "fake-4"

[stages.v2]
description = "V2 native"
embedding_model = "fake-ctx-4"

[stages.v3b]
description = "V3b learned sparse"
dense_stage = "v2"
sparse_encoder = "splade-pp"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 20

[stages.v4a]
description = "V4a hosted reranker"
dense_stage = "v2"
sparse_encoder = "splade-pp"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 20
reranker_model = "rerank-3"
rerank_pool_depths = [10, 20]

[sparse_encoders."bm25s"]
provider = "bm25s"
method = "lucene"
k1 = 1.5
b = 0.75
stopwords = "en"

[sparse_encoders."splade-pp"]
provider = "fastembed"
model_id = "fake/splade-pp"
batch_size = 8
requires_idf = false

[models."fake-4"]
provider = "voyage"
model_id = "fake-4"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 16
max_retries = 0

[models."fake-ctx-4"]
provider = "voyage"
model_id = "fake-ctx-4"
dimensions = 4
cost_per_million_tokens_usd = 0.12
max_batch_size = 16
max_retries = 0
contextualized = true

[rerankers."rerank-3"]
provider = "voyage"
model_id = "rerank-3"
cost_per_million_tokens_usd = 0.05
max_documents = 100
max_tokens_per_request = 600000
max_tokens_per_pair = 32000
max_query_tokens = 8000
truncation = true
max_retries = 2

[rerankers."rerank-3-lite"]
provider = "voyage"
model_id = "rerank-3-lite"
cost_per_million_tokens_usd = 0.02
max_documents = 100
max_tokens_per_request = 600000
max_tokens_per_pair = 32000
max_query_tokens = 8000
truncation = true
max_retries = 2

[slices."direct-codebase"]
name = "Direct Codebase"
format = "anthropic_prechunked"
relevance_unit = "chunk"
corpus_file = "codebase.json"
queries_file = "queries.jsonl"

[slices."reasoning"]
name = "Reasoning — BRIGHT/pony (long_documents)"
format = "raw_documents"
relevance_unit = "document"
corpus_file = "docs.jsonl"
queries_file = "queries_doc.jsonl"
chunk_size = 1600
chunk_overlap = 200
candidate_pool_size = 20
""".strip(),
        encoding="utf-8",
    )
    return cfg


def _make_depth_sweep_chunk_slice() -> BenchmarkSlice:
    # 12 HIGH_FIRST_STAGE distractors push DEEP_GOLDEN below rank 10 so N=10 misses it
    # while N=20 captures it and lets the Reranker promote it to rank 1.
    docs: list[Document] = []
    for i in range(12):
        cid = f"distractor_{i:02d}::0"
        text = f"HIGH_FIRST_STAGE distractor code module {i}"
        docs.append(
            Document(
                doc_id=f"distractor_{i:02d}",
                content=text,
                chunks=(
                    Chunk(
                        chunk_id=cid,
                        doc_id=f"distractor_{i:02d}",
                        original_index=0,
                        content=text,
                    ),
                ),
            )
        )
    gold_text = "DEEP_GOLDEN GOLDEN_EVIDENCE exact implementation detail"
    docs.append(
        Document(
            doc_id="gold_doc",
            content=gold_text,
            chunks=(
                Chunk(
                    chunk_id="gold_doc::0",
                    doc_id="gold_doc",
                    original_index=0,
                    content=gold_text,
                ),
            ),
        )
    )
    for i in range(7):
        cid = f"tail_{i:02d}::0"
        text = f"filler utility helper {i}"
        docs.append(
            Document(
                doc_id=f"tail_{i:02d}",
                content=text,
                chunks=(
                    Chunk(
                        chunk_id=cid,
                        doc_id=f"tail_{i:02d}",
                        original_index=0,
                        content=text,
                    ),
                ),
            )
        )

    return BenchmarkSlice(
        slice_id="direct-codebase",
        name="Direct Codebase",
        relevance_unit="chunk",
        corpus=Corpus(slice_id="direct-codebase", documents=tuple(docs)),
        queries=(
            Query(
                query_id="q0",
                text="find exact implementation detail",
                golden_relevance_units=("gold_doc::0",),
            ),
            Query(
                query_id="q1",
                text="locate core handler logic",
                golden_relevance_units=("gold_doc::0",),
            ),
        ),
    )


def _make_reasoning_document_slice() -> BenchmarkSlice:
    # Multi-chunk parent documents to test MaxP parent-document deduplication after reranking.
    docs: list[Document] = []
    # 3 high-first-stage distractor docs (2 chunks each = 6 chunks)
    for i in range(3):
        c0 = Chunk(
            chunk_id=f"dist_{i}::0",
            doc_id=f"dist_{i}",
            original_index=0,
            content=f"HIGH_FIRST_STAGE distractor header {i}",
        )
        c1 = Chunk(
            chunk_id=f"dist_{i}::1",
            doc_id=f"dist_{i}",
            original_index=1,
            content=f"HIGH_FIRST_STAGE NEAR_MISS distractor body {i}",
        )
        docs.append(Document(doc_id=f"dist_{i}", content="dist", chunks=(c0, c1)))

    # Gold doc A has a weak first chunk and a GOLDEN_EVIDENCE second chunk.
    gold_a = Document(
        doc_id="gold_a",
        content="gold_a",
        chunks=(
            Chunk(
                chunk_id="gold_a::0",
                doc_id="gold_a",
                original_index=0,
                content="MID_FIRST_STAGE introduction overview",
            ),
            Chunk(
                chunk_id="gold_a::1",
                doc_id="gold_a",
                original_index=1,
                content="MID_FIRST_STAGE GOLDEN_EVIDENCE deep reasoning proof",
            ),
            Chunk(
                chunk_id="gold_a::2",
                doc_id="gold_a",
                original_index=2,
                content="MID_FIRST_STAGE NEAR_MISS appendix notes",
            ),
        ),
    )
    # Gold doc B sits deeper in first-stage hybrid so N=20 captures it.
    gold_b = Document(
        doc_id="gold_b",
        content="gold_b",
        chunks=(
            Chunk(
                chunk_id="gold_b::0",
                doc_id="gold_b",
                original_index=0,
                content="DEEP_GOLDEN SECONDARY_GOLD supporting theorem",
            ),
        ),
    )
    docs.extend([gold_a, gold_b])

    for i in range(6):
        c = Chunk(
            chunk_id=f"bg_{i}::0",
            doc_id=f"bg_{i}",
            original_index=0,
            content=f"MID_FIRST_STAGE background doc {i}",
        )
        docs.append(Document(doc_id=f"bg_{i}", content="bg", chunks=(c,)))

    return BenchmarkSlice(
        slice_id="reasoning",
        name="Reasoning — BRIGHT/pony (long_documents)",
        relevance_unit="document",
        corpus=Corpus(slice_id="reasoning", documents=tuple(docs)),
        queries=(
            Query(
                query_id="rq0",
                text="prove capability safety with reference capabilities",
                golden_relevance_units=("gold_a", "gold_b"),
            ),
            Query(
                query_id="rq1",
                text="explain actor memory isolation rules",
                golden_relevance_units=("gold_a",),
            ),
        ),
    )


def test_voyage_reranker_orders_scores_breaks_ties_and_retries() -> None:
    spec = RerankerSpec(
        provider="voyage",
        model_id="rerank-3",
        cost_per_million_tokens_usd=0.05,
        max_retries=2,
    )
    sleeps: list[float] = []
    client = _FakeVoyageClient(
        {
            "chunk low": 0.10,
            "chunk tie b": 0.75,
            "chunk tie a": 0.75,
            "chunk best": 0.95,
        },
        fail_times=2,
    )
    reranker = VoyageReranker(spec, client=client, sleep_fn=sleeps.append)
    query = Query(query_id="q0", text="find best chunk", golden_relevance_units=("c_best",))
    candidates = [
        Chunk(chunk_id="c_low", doc_id="d1", original_index=0, content="chunk low"),
        Chunk(chunk_id="c_tie_b", doc_id="d2", original_index=0, content="chunk tie b"),
        Chunk(chunk_id="c_tie_a", doc_id="d3", original_index=0, content="chunk tie a"),
        Chunk(chunk_id="c_best", doc_id="d4", original_index=0, content="chunk best"),
        # Duplicate chunk_id should be ignored.
        Chunk(chunk_id="c_best", doc_id="d4", original_index=0, content="chunk best"),
    ]

    response = reranker.rerank(query, candidates, top_k=3)

    assert sleeps == [1.0, 2.0]
    assert len(client.calls) == 3
    assert client.calls[-1]["top_k"] is None
    assert client.calls[-1]["model"] == "rerank-3"
    assert [h.chunk_id for h in response.hits] == ["c_best", "c_tie_a", "c_tie_b"]
    assert [c.chunk_id for c in response.chunks] == ["c_best", "c_tie_a", "c_tie_b"]
    assert [h.score for h in response.hits] == pytest.approx([0.95, 0.75, 0.75])
    assert response.total_tokens > 0


def test_voyage_reranker_validates_empty_limits_and_bad_indices() -> None:
    spec = RerankerSpec(
        provider="voyage",
        model_id="rerank-3",
        cost_per_million_tokens_usd=0.05,
        max_documents=2,
    )
    query = Query(query_id="q0", text="hello", golden_relevance_units=("c0",))
    c0 = Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="a")
    c1 = Chunk(chunk_id="c1", doc_id="d1", original_index=0, content="b")
    c2 = Chunk(chunk_id="c2", doc_id="d2", original_index=0, content="c")

    client = _FakeVoyageClient({})
    reranker = VoyageReranker(spec, client=client)

    empty = reranker.rerank(query, [])
    assert empty.hits == ()
    assert empty.chunks == ()
    assert empty.total_tokens == 0
    assert client.calls == []

    with pytest.raises(ValueError, match="max_documents"):
        reranker.rerank(query, [c0, c1, c2])

    bad_client = _FakeVoyageClient(
        {},
        override_results=[_FakeVoyageItem(index=0, relevance_score=0.5)],
    )
    with pytest.raises(RuntimeError, match="returned 1 scores for 2 candidates"):
        VoyageReranker(spec, client=bad_client).rerank(query, [c0, c1])


def test_cached_reranker_determinism_and_content_hash_isolation(tmp_path: Path) -> None:
    spec_v3 = RerankerSpec(
        provider="voyage",
        model_id="rerank-3",
        cost_per_million_tokens_usd=0.05,
    )
    spec_lite = RerankerSpec(
        provider="voyage",
        model_id="rerank-3-lite",
        cost_per_million_tokens_usd=0.02,
    )
    query = Query(query_id="q0", text="search query", golden_relevance_units=("c1",))
    candidates = [
        Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="NEAR_MISS alpha"),
        Chunk(chunk_id="c1", doc_id="d1", original_index=0, content="GOLDEN_EVIDENCE beta"),
        Chunk(chunk_id="c2", doc_id="d2", original_index=0, content="SECONDARY_GOLD gamma"),
    ]

    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        backend_v3 = _CountingFakeReranker(spec_v3, latency_per_candidate_ms=5.0)
        cached_v3 = CachedReranker(backend_v3, cache)

        # First call: cold miss, scores all 3 candidates and slices to top_k=2.
        resp1, stats1 = cached_v3.rerank_with_stats(query, candidates, top_k=2)
        assert len(backend_v3.calls) == 1
        assert stats1.cache_misses == 1
        assert stats1.cache_hits == 0
        assert stats1.external_calls == 1
        assert stats1.actual_run_cost_usd > 0.0
        assert [h.chunk_id for h in resp1.hits] == ["c1", "c2"]

        # Second call with full top_k=None replays from the exact same cache entry.
        resp2, stats2 = cached_v3.rerank_with_stats(query, candidates, top_k=None)
        assert len(backend_v3.calls) == 1
        assert stats2.cache_hits == 1
        assert stats2.cache_misses == 0
        assert stats2.external_calls == 0
        assert stats2.actual_run_cost_usd == 0.0
        assert stats2.estimated_cost_usd == pytest.approx(stats1.estimated_cost_usd)
        assert [h.chunk_id for h in resp2.hits] == ["c1", "c2", "c0"]
        assert resp2.hits[0].score == pytest.approx(resp1.hits[0].score)
        assert resp2.latency_ms == pytest.approx(resp1.latency_ms)

        # Verify cache key uses RERANK_NAMESPACE and changes when model_id changes.
        key_v3 = cache.make_key(
            RERANK_NAMESPACE,
            rerank_cache_payload(spec_v3, query.text, [c.content for c in candidates]),
        )
        key_lite = cache.make_key(
            RERANK_NAMESPACE,
            rerank_cache_payload(spec_lite, query.text, [c.content for c in candidates]),
        )
        assert key_v3 != key_lite

        backend_lite = _CountingFakeReranker(spec_lite)
        _, stats_lite = CachedReranker(backend_lite, cache).rerank_with_stats(query, candidates)
        assert len(backend_lite.calls) == 1
        assert stats_lite.cache_misses == 1
        assert stats_lite.estimated_cost_usd < stats1.estimated_cost_usd


def test_estimate_rerank_tokens_respects_formula_and_truncation() -> None:
    spec = RerankerSpec(
        provider="voyage",
        model_id="rerank-3",
        cost_per_million_tokens_usd=0.05,
        max_query_tokens=4,
        max_tokens_per_pair=6,
        truncation=True,
    )
    # Query: 5 words -> capped at 4; docs: 1 and 5 words -> pairs min(4+1,6)=5 and min(4+5,6)=6.
    tok = estimate_rerank_tokens("one two three four five", ["a", "b c d e f"], spec, _word_counter)
    assert tok == 11

    no_trunc = spec.model_copy(update={"truncation": False})
    tok_untruncated = estimate_rerank_tokens(
        "one two three four five",
        ["a", "b c d e f"],
        no_trunc,
        _word_counter,
    )
    assert tok_untruncated == (5 + 1) + (5 + 5)


def test_reranker_compatible_with_slice2_parent_dedup_and_pytrec_eval(tmp_path: Path) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    reasoning_slice = _make_reasoning_document_slice()

    embedder = _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4"))
    sparse = _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))
    reranker = _CountingFakeReranker(registry.get_reranker("rerank-3"))

    result, out_path = run_stage_v4a(
        registry,
        slice_id="reasoning",
        benchmark_slice=reasoning_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
        auto_approve=True,
    )

    assert out_path.exists()
    assert result.stage == "v4a"
    assert result.relevance_unit == "document"
    assert result.reranker_model == "rerank-3"
    assert result.rerank_pool_depths == [10, 20]
    assert result.mode_comparisons is not None
    assert [m.label for m in result.mode_comparisons] == [
        "splade-pp Hybrid RRF (k=60)",
        "rerank-3 (N=10)",
        "rerank-3 (N=20)",
    ]

    # Parent-document deduplication keeps gold_a once even though it has 3 chunks.
    for q_eval in result.per_query:
        assert len(q_eval.retrieved_relevance_units) == len(set(q_eval.retrieved_relevance_units))
        assert q_eval.retrieved_relevance_units[0] == "gold_a"

    # N=20 rescues gold_b into rank 2 while gold_a sits at rank 1 -> perfect NDCG@10 & Recall@10.
    baseline = result.mode_comparisons[0]
    depth_20 = result.mode_comparisons[2]
    assert depth_20.metrics.ndcg_at_10 > baseline.metrics.ndcg_at_10
    assert depth_20.metrics.hit_at_1 == pytest.approx(1.0)
    # rq0 has 2 gold docs -> Recall@1 = 0.5; rq1 has 1 gold doc -> Recall@1 = 1.0 -> macro 0.75.
    assert depth_20.metrics.recall_at_1 == pytest.approx(0.75)
    assert depth_20.lift_vs_first_stage is not None
    assert depth_20.lift_vs_first_stage.ndcg_at_10_delta > 0.0

    # Verify exact parity with official pytrec_eval across every ModeEvaluation.
    for mode_eval in result.mode_comparisons:
        qrels = {
            row.query_id: {gid: 1 for gid in row.golden_relevance_units}
            for row in mode_eval.per_query
        }
        run = {
            row.query_id: {
                doc_id: float(10 - idx)
                for idx, doc_id in enumerate(row.retrieved_relevance_units[:10])
            }
            for row in mode_eval.per_query
        }
        scores = pytrec_eval.RelevanceEvaluator(
            qrels,
            {"ndcg_cut.10", "recall.1,5,10", "P.1", "success.1", "recip_rank"},
        ).evaluate(run)
        n = len(scores)
        assert mode_eval.metrics.ndcg_at_10 == pytest.approx(
            sum(s["ndcg_cut_10"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.recall_at_1 == pytest.approx(
            sum(s["recall_1"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.hit_at_1 == pytest.approx(
            sum(s["P_1"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.hit_at_1 == pytest.approx(
            sum(s["success_1"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.recall_at_5 == pytest.approx(
            sum(s["recall_5"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.recall_at_10 == pytest.approx(
            sum(s["recall_10"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.mrr_at_10 == pytest.approx(
            sum(s["recip_rank"] for s in scores.values()) / n
        )


def test_stage_v4a_depth_sweep_lift_latency_cost_and_warm_replay(tmp_path: Path) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    chunk_slice = _make_depth_sweep_chunk_slice()

    embedder = _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4"))
    sparse = _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))
    reranker = _CountingFakeReranker(
        registry.get_reranker("rerank-3"),
        latency_per_candidate_ms=4.0,
    )

    # Dry-run before dense ingestion reports projected cost without making paid calls.
    cold_est = estimate_stage_v4a_cost(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=chunk_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )
    assert cold_est.has_paid_work
    assert not cold_est.rerank_cache_checked
    assert cold_est.projected_rerank_cost_usd > 0.0
    assert embedder.doc_calls == 0
    assert reranker.calls == []

    # Confirmation guard blocks unapproved paid run.
    with pytest.raises(IngestionAbortedError):
        run_stage_v4a(
            registry,
            slice_id="direct-codebase",
            benchmark_slice=chunk_slice,
            contextualized_embedder=embedder,
            sparse_encoder=sparse,
            reranker=reranker,
            token_counter=_word_counter,
            rerank_pool_depths=(10, 20),
            confirm_fn=lambda _: False,
        )

    # Cold run sweeping N=10 vs N=20.
    result_cold, _ = run_stage_v4a(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=chunk_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
        auto_approve=True,
    )
    assert result_cold.mode_comparisons is not None
    base_eval, n10_eval, n20_eval = result_cold.mode_comparisons

    # N=10 misses rank-13 gold chunk; N=20 rescues it to rank 1.
    assert base_eval.metrics.recall_at_10 == pytest.approx(0.0)
    assert n10_eval.metrics.recall_at_10 == pytest.approx(0.0)
    assert n20_eval.metrics.recall_at_10 == pytest.approx(1.0)
    assert n20_eval.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert n20_eval.metrics.mrr_at_10 == pytest.approx(1.0)
    assert n20_eval.lift_vs_first_stage is not None
    assert n20_eval.lift_vs_first_stage.ndcg_at_10_delta == pytest.approx(1.0)

    # Added latency and per-query cost scale strictly with pool depth.
    assert n10_eval.added_latency is not None and n20_eval.added_latency is not None
    assert n20_eval.added_latency.p50_ms > n10_eval.added_latency.p50_ms
    assert n10_eval.per_query_cost_usd is not None and n20_eval.per_query_cost_usd is not None
    assert n20_eval.per_query_cost_usd > n10_eval.per_query_cost_usd > 0.0
    assert result_cold.rerank_stats is not None
    assert result_cold.rerank_stats.cache_misses == 4
    assert result_cold.rerank_stats.external_calls == 4

    # Dry-run after warm cache shows 0 misses and $0 projected spend.
    warm_est = estimate_stage_v4a_cost(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=chunk_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )
    assert warm_est.rerank_cache_checked
    assert not warm_est.has_paid_work
    assert warm_est.projected_total_cost_usd == pytest.approx(0.0)
    assert all(d.cache_hits == 2 and d.cache_misses == 0 for d in warm_est.depth_estimates)

    # Warm replay runs offline without even needing auto_approve.
    prior_calls = len(reranker.calls)
    result_warm, out_path = run_stage_v4a(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=chunk_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )
    assert len(reranker.calls) == prior_calls
    assert result_warm.actual_run_cost_usd == pytest.approx(0.0)
    assert result_warm.estimated_api_cost_usd == pytest.approx(result_cold.estimated_api_cost_usd)
    assert result_warm.metrics == result_cold.metrics
    assert result_warm.rerank_stats is not None
    assert result_warm.rerank_stats.cache_hits == 4
    assert result_warm.rerank_stats.cache_misses == 0

    # Serialized JSON round-trips cleanly through RunResult.
    loaded = RunResult.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded.stage == "v4a"
    assert loaded.reranker_model == "rerank-3"


def test_stage_v4a_supports_rerank_3_lite_and_bm25s_override(tmp_path: Path) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    chunk_slice = _make_depth_sweep_chunk_slice()

    embedder = _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4"))
    lite_reranker = _CountingFakeReranker(registry.get_reranker("rerank-3-lite"))

    result, out_path = run_stage_v4a(
        registry,
        slice_id="direct-codebase",
        sparse_encoder_name="bm25s",
        reranker_name="rerank-3-lite",
        rerank_pool_depths=(20,),
        benchmark_slice=chunk_slice,
        contextualized_embedder=embedder,
        reranker=lite_reranker,
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert result.reranker_model == "rerank-3-lite"
    assert result.sparse_encoder == "bm25s"
    assert result.rerank_pool_depths == [20]
    assert "rerank-3-lite" in out_path.name
    assert "bm25s" in out_path.name


def test_cli_v4a_dry_run_and_flag_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.setattr(
        "contextual_retrieval.pipeline.make_tiktoken_counter",
        lambda *_args, **_kwargs: _word_counter,
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "codebase.json").write_text(
        json.dumps(
            [
                {
                    "doc_id": "d0",
                    "original_uuid": "u0",
                    "content": "hello world",
                    "chunks": [{"chunk_id": "c0", "original_index": 0, "content": "hello world"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "queries.jsonl").write_text(
        json.dumps({"query": "hello", "golden_chunk_uuids": [["u0", 0]]}) + "\n",
        encoding="utf-8",
    )

    runner = CliRunner()

    # Dry-run succeeds with --reranker rerank-3-lite and custom --pool-depths.
    dry = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v4a",
            "--slice",
            "direct-codebase",
            "--reranker",
            "rerank-3-lite",
            "--pool-depths",
            "10,20",
            "--dry-run",
            "--no-auto-download",
            "--registry",
            str(reg_path),
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert "rerank-3-lite" in dry.output
    assert "Pool N=10" in dry.output
    assert "Pool N=20" in dry.output

    # Invalid flags fail cleanly before execution.
    bad_stage_flag = runner.invoke(
        app,
        ["run", "--stage", "v3b", "--reranker", "rerank-3", "--registry", str(reg_path)],
    )
    assert bad_stage_flag.exit_code != 0

    bad_depths = runner.invoke(
        app,
        ["run", "--stage", "v4a", "--pool-depths", "abc", "--registry", str(reg_path)],
    )
    assert bad_depths.exit_code != 0

    too_small_depth = runner.invoke(
        app,
        ["run", "--stage", "v4a", "--pool-depths", "5,20", "--registry", str(reg_path)],
    )
    assert too_small_depth.exit_code != 0


def test_project_reranked_hits_maxp_dedup_on_multi_chunk_parent() -> None:
    hits = [
        RetrievedChunk(chunk_id="doc_x::0", doc_id="doc_x", score=0.72),
        RetrievedChunk(chunk_id="doc_x::1", doc_id="doc_x", score=0.71),
        RetrievedChunk(chunk_id="doc_gold::0", doc_id="doc_gold", score=0.20),
        RetrievedChunk(chunk_id="doc_gold::1", doc_id="doc_gold", score=0.94),
    ]
    assert project_to_relevance_units(hits, "document", top_k=2) == ("doc_gold", "doc_x")


def test_production_registry_configures_stage_v4a_and_voyage_rerankers() -> None:
    registry: RegistryConfig = load_registry()
    v4a = registry.get_stage("v4a")
    assert v4a.dense_stage == "v2"
    assert v4a.sparse_encoder == "splade-pp"
    assert v4a.reranker_model == "rerank-3"
    assert v4a.rerank_pool_depths == (20, 50)

    r3 = registry.get_reranker("rerank-3")
    r3_lite = registry.get_reranker("rerank-3-lite")
    assert r3.provider == "voyage"
    assert r3.cost_per_million_tokens_usd == pytest.approx(0.05)
    assert r3_lite.provider == "voyage"
    assert r3_lite.cost_per_million_tokens_usd == pytest.approx(0.02)


class _FailingDenseEmbedder:
    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.calls = 0

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        self.calls += 1
        raise AssertionError("Dry-run must never invoke live dense embeddings")


def test_v4a_dry_run_never_calls_embedder_when_v0_uncached(tmp_path: Path) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    chunk_slice = _make_depth_sweep_chunk_slice()
    embedder = _FailingDenseEmbedder(registry.get_model("fake-4"))

    est = estimate_stage_v4a_cost(
        registry,
        slice_id="direct-codebase",
        dense_stage="v0",
        sparse_encoder_name="bm25s",
        benchmark_slice=chunk_slice,
        embedder=embedder,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )

    assert embedder.calls == 0
    assert est.dense_has_paid_work
    assert est.has_paid_work
    assert not est.rerank_cache_checked
    assert est.projected_dense_cost_usd > 0.0
    assert est.projected_rerank_cost_usd > 0.0


def test_v4a_dry_run_deduplicates_identical_queries_and_enforces_token_cap(
    tmp_path: Path,
) -> None:
    reg_path = _write_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    base_slice = _make_depth_sweep_chunk_slice()
    dup_query_slice = base_slice.model_copy(
        update={
            "queries": (
                base_slice.queries[0],
                base_slice.queries[0].model_copy(update={"query_id": "q_dup"}),
            )
        }
    )

    embedder = _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4"))
    sparse = _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))
    reranker = _CountingFakeReranker(registry.get_reranker("rerank-3"))

    # Warm dense cache first via a single-depth run at N=10, then inspect N=20 dry-run.
    run_stage_v4a(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=dup_query_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10,),
        auto_approve=True,
    )
    est = estimate_stage_v4a_cost(
        registry,
        slice_id="direct-codebase",
        benchmark_slice=dup_query_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(20,),
    )
    assert est.rerank_cache_checked
    # 2 identical queries -> 1 miss + 1 in-batch hit.
    assert est.depth_estimates[0].cache_misses == 1
    assert est.depth_estimates[0].cache_hits == 1

    # Injected reranker with tight max_documents fails fast before execution.
    tiny_doc_reranker = _CountingFakeReranker(
        registry.get_reranker("rerank-3").model_copy(update={"max_documents": 12})
    )
    with pytest.raises(ValueError, match="max_documents"):
        run_stage_v4a(
            registry,
            slice_id="direct-codebase",
            benchmark_slice=dup_query_slice,
            contextualized_embedder=embedder,
            sparse_encoder=sparse,
            reranker=tiny_doc_reranker,
            token_counter=_word_counter,
            rerank_pool_depths=(20,),
            auto_approve=True,
        )

    # Tight max_tokens_per_request fails fast during dry-run estimation.
    tiny_tok_reranker = _CountingFakeReranker(
        registry.get_reranker("rerank-3").model_copy(update={"max_tokens_per_request": 5})
    )
    with pytest.raises(ValueError, match="max_tokens_per_request"):
        estimate_stage_v4a_cost(
            registry,
            slice_id="direct-codebase",
            benchmark_slice=dup_query_slice,
            contextualized_embedder=embedder,
            sparse_encoder=sparse,
            reranker=tiny_tok_reranker,
            token_counter=_word_counter,
            rerank_pool_depths=(20,),
        )


def test_voyage_reranker_excludes_retry_backoff_from_latency() -> None:
    import time as _time

    spec = RerankerSpec(
        provider="voyage",
        model_id="rerank-3",
        cost_per_million_tokens_usd=0.05,
        max_retries=1,
    )
    client = _FakeVoyageClient({"doc": 0.9}, fail_times=1)
    reranker = VoyageReranker(spec, client=client, sleep_fn=lambda _: _time.sleep(0.05))
    query = Query(query_id="q0", text="q", golden_relevance_units=("c0",))
    chunk = Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="doc")

    resp = reranker.rerank(query, [chunk])
    # Retry sleep took >=50ms, but recorded latency must reflect only the fast final call.
    assert resp.latency_ms < 25.0

