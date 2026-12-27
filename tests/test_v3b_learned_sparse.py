from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pytrec_eval
from typer.testing import CliRunner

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
    RunResult,
    SparseVectorData,
    StageV1CostEstimate,
    StageV2CostEstimate,
)
from contextual_retrieval.index import QdrantLocalIndex
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v3b_cost,
    run_stage_v3b,
)
from contextual_retrieval.registry import (
    ModelSpec,
    RegistryConfig,
    SparseEncoderSpec,
    load_registry,
)
from contextual_retrieval.sparse import (
    SPARSE_EMBEDDINGS_NAMESPACE,
    CachedSparseEncoder,
    FastEmbedSparseEncoder,
    sparse_embedding_cache_payload,
)


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


class _CountingFakeLearnedSparseEncoder:
    """Fake learned sparse encoder that expands semantic synonyms BM25 misses."""

    def __init__(self, spec: SparseEncoderSpec) -> None:
        self._spec = spec
        self.calls: list[tuple[list[str], InputType]] = []

    @property
    def encoder_spec(self) -> SparseEncoderSpec:
        return self._spec

    def encode(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> list[SparseVectorData]:
        batch = list(texts)
        self.calls.append((batch, input_type))
        vectors: list[SparseVectorData] = []
        for text in batch:
            low = text.lower()
            weights: dict[int, float] = {}
            # Term 10: learned synonym expansion bridging timeout/expiration <-> expiry/ttl.
            synonyms = ("expiry", "timeout", "expiration", "ttl", "semantic_target")
            if any(tok in low for tok in synonyms):
                weights[10] = 2.4 if input_type == "document" else 1.8
            # Term 20: exact error symbol.
            if "zx9_err_code_4091" in low or "iso_consume_recover_token" in low:
                weights[20] = 3.0
            # Term 30: generic distractor token (uses a negative dimension when IDF/miniCOIL mode).
            if "distractor_a" in low:
                weights[30] = -0.5 if self._spec.requires_idf else 0.4
            ordered = sorted(weights.items())
            vectors.append(
                SparseVectorData(
                    indices=tuple(k for k, _ in ordered),
                    values=tuple(v for _, v in ordered),
                )
            )
        return vectors


class _FakeContextualizedEmbedder:
    """Strong on semantic_target, ranks distractor ahead of lexical_target."""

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
                if "SEMANTIC_TARGET" in chunk:
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                elif "DISTRACTOR_A" in chunk:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
                elif "LEXICAL_TARGET" in chunk:
                    vecs.append([0.0, 0.2, 0.98, 0.0])
                else:
                    vecs.append([0.0, 0.0, 0.0, 1.0])
            doc_vectors.append(vecs)
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=100)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        self.query_calls += 1
        vectors: list[list[float]] = []
        for q in queries:
            if "timeout" in q or "capability" in q:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0, 0.0])
        return EmbeddingBatch(vectors=vectors, total_tokens=40)


def _fixture_registry_and_files(tmp_path: Path) -> RegistryConfig:
    registry_file = tmp_path / "registry.toml"
    registry_file.write_text(
        """
[paths]
raw_data_dir = "raw"
cache_dir = "cache"
qdrant_dir = "qdrant"
results_dir = "results"

[defaults]
stage = "v0"
slice = "direct-codebase"
top_k = 10
candidate_pool_size = 10

[index]
distance = "cosine"
upsert_batch_size = 128

[stages.v0]
description = "Fixture V0"
embedding_model = "fixture-v0"

[stages.v2]
description = "Fixture V2"
embedding_model = "fixture-v2"

[stages.v3a]
description = "Fixture V3a"
dense_stage = "v2"
sparse_encoder = "bm25s"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 10

[stages.v3b]
description = "Fixture V3b"
dense_stage = "v2"
sparse_encoder = "splade-pp"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 10

[sparse_encoders."bm25s"]
provider = "bm25s"
method = "lucene"
k1 = 1.5
b = 0.75
stopwords = "en"
token_pattern = '(?u)\\b\\w\\w+\\b'

[sparse_encoders."splade-pp"]
provider = "fastembed"
model_id = "prithivida/Splade_PP_en_v1"
batch_size = 2
requires_idf = false

[sparse_encoders."minicoil-v1"]
provider = "fastembed"
model_id = "Qdrant/minicoil-v1"
batch_size = 2
requires_idf = true
k1 = 1.2
b = 0.75
avg_len = 150.0

[models."fixture-v0"]
provider = "voyage"
model_id = "voyage-4"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[models."fixture-v2"]
provider = "voyage"
model_id = "voyage-context-4"
dimensions = 4
cost_per_million_tokens_usd = 0.12
max_batch_size = 8
contextualized = true

[slices."direct-codebase"]
name = "Direct Codebase"
format = "anthropic_prechunked"
relevance_unit = "chunk"
corpus_file = "codebase_chunks.json"
queries_file = "evaluation_set.jsonl"
""".strip(),
        encoding="utf-8",
    )
    registry = load_registry(registry_file)
    raw_dir = registry.resolve_path(registry.paths.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "codebase_chunks.json").write_text(
        json.dumps(
            [
                {
                    "doc_id": "doc_semantic",
                    "original_uuid": "uuid-sem",
                    "content": "SEMANTIC_TARGET session expiry rotation flow",
                    "chunks": [
                        {
                            "chunk_id": "c_sem",
                            "original_index": 0,
                            "content": "SEMANTIC_TARGET session expiry rotation flow",
                        }
                    ],
                },
                {
                    "doc_id": "doc_distractor",
                    "original_uuid": "uuid-dist",
                    "content": "DISTRACTOR_A generic helper utility module",
                    "chunks": [
                        {
                            "chunk_id": "c_dist",
                            "original_index": 0,
                            "content": "DISTRACTOR_A generic helper utility module",
                        }
                    ],
                },
                {
                    "doc_id": "doc_lexical",
                    "original_uuid": "uuid-lex",
                    "content": "LEXICAL_TARGET zx9_err_code_4091 retry handler",
                    "chunks": [
                        {
                            "chunk_id": "c_lex",
                            "original_index": 0,
                            "content": "LEXICAL_TARGET zx9_err_code_4091 retry handler",
                        }
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "evaluation_set.jsonl").write_text(
        "\n".join(
            [
                # Zero lexical overlap with c_sem -> BM25S misses; learned sparse expands synonym.
                json.dumps(
                    {
                        "query": "conceptual authentication timeout design",
                        "golden_chunk_uuids": [["uuid-sem", 0]],
                    }
                ),
                # Exact symbol match -> both BM25S and learned sparse hit c_lex #1.
                json.dumps(
                    {
                        "query": "where is zx9_err_code_4091 handled",
                        "golden_chunk_uuids": [["uuid-lex", 0]],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return registry


def test_sparse_vector_serialization_and_artifact_cache_roundtrip(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache" / "artifact_cache.sqlite3"
    splade_spec = SparseEncoderSpec(
        provider="fastembed",
        model_id="prithivida/Splade_PP_en_v1",
        batch_size=2,
        requires_idf=False,
    )
    minicoil_spec = SparseEncoderSpec(
        provider="fastembed",
        model_id="Qdrant/minicoil-v1",
        batch_size=2,
        requires_idf=True,
        k1=1.2,
        b=0.75,
        avg_len=150.0,
    )

    # Validate SparseVectorData JSON round-trip including negative weights (miniCOIL).
    sv = SparseVectorData(indices=(3, 17, 42), values=(-0.25, 1.5, 0.75))
    raw_json = sv.model_dump_json()
    assert SparseVectorData.model_validate_json(raw_json) == sv

    with pytest.raises(ValueError, match="indices"):
        SparseVectorData(indices=(1, 2), values=(0.5,))

    texts = [
        "SEMANTIC_TARGET session expiry",
        "LEXICAL_TARGET zx9_err_code_4091",
        "SEMANTIC_TARGET session expiry",  # duplicate text deduplicated before inference
    ]
    with ArtifactCache(cache_path) as cache:
        cold_backend = _CountingFakeLearnedSparseEncoder(splade_spec)
        cold_vecs, cold_stats = CachedSparseEncoder(cold_backend, cache).encode_texts(
            texts, "document"
        )
        assert len(cold_vecs) == 3
        assert cold_vecs[0] == cold_vecs[2]
        assert cold_stats.cache_hits == 0
        assert cold_stats.cache_misses == 2
        assert cold_stats.inference_batches == 1
        assert len(cold_backend.calls) == 1

        # Raw SQLite record stores indices/values cleanly under SPARSE_EMBEDDINGS_NAMESPACE.
        payload = sparse_embedding_cache_payload(splade_spec, texts[0], "document")
        stored = cache.get(SPARSE_EMBEDDINGS_NAMESPACE, payload)
        assert stored == {"indices": [10], "values": [2.4]}

    # Reopen SQLite database: warm replay must make 0 encoder calls and match vectors exactly.
    with ArtifactCache(cache_path) as reopened:
        warm_backend = _CountingFakeLearnedSparseEncoder(splade_spec)
        warm_vecs, warm_stats = CachedSparseEncoder(warm_backend, reopened).encode_texts(
            texts, "document"
        )
        assert warm_vecs == cold_vecs
        assert warm_backend.calls == []
        assert warm_stats.cache_hits == 2
        assert warm_stats.cache_misses == 0
        assert warm_stats.inference_batches == 0

        # Query input_type and different model_id (miniCOIL) must miss cache independently.
        q_backend = _CountingFakeLearnedSparseEncoder(splade_spec)
        _, q_stats = CachedSparseEncoder(q_backend, reopened).encode_texts(
            [texts[0]], "query"
        )
        assert q_stats.cache_misses == 1
        assert len(q_backend.calls) == 1

        mc_backend = _CountingFakeLearnedSparseEncoder(minicoil_spec)
        mc_vecs, mc_stats = CachedSparseEncoder(mc_backend, reopened).encode_texts(
            ["DISTRACTOR_A sample"], "document"
        )
        assert mc_stats.cache_misses == 1
        assert mc_vecs[0] == SparseVectorData(indices=(30,), values=(-0.5,))


def test_fastembed_sparse_encoder_lazy_init_and_canonicalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls: list[dict[str, Any]] = []
    passage_calls: list[tuple[list[str], int]] = []
    query_calls: list[tuple[list[str], int]] = []

    @dataclass
    class _FakeFastEmbedSparse:
        indices: Any
        values: Any

    class _FakeSparseTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)

        def passage_embed(
            self, texts: Iterable[str], batch_size: int = 256
        ) -> list[_FakeFastEmbedSparse]:
            items = list(texts)
            passage_calls.append((items, batch_size))
            return [
                _FakeFastEmbedSparse(
                    indices=np.array([20, 5, 10, 5], dtype=np.int64),
                    values=np.array([0.0, 0.5, -0.25, 0.25], dtype=np.float32),
                )
                for _ in items
            ]

        def query_embed(
            self, query: Iterable[str], batch_size: int = 256
        ) -> list[_FakeFastEmbedSparse]:
            items = list(query)
            query_calls.append((items, batch_size))
            return [
                _FakeFastEmbedSparse(
                    indices=np.array([10, 5], dtype=np.int64),
                    values=np.array([1.2, 0.8], dtype=np.float32),
                )
                for _ in items
            ]

    fake_mod = types.ModuleType("fastembed")
    fake_mod.SparseTextEmbedding = _FakeSparseTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)

    # miniCOIL spec passes k, b, avg_len, cache_dir, and threads; lazy init skips construction.
    mc_spec = SparseEncoderSpec(
        provider="fastembed",
        model_id="Qdrant/minicoil-v1",
        batch_size=16,
        requires_idf=True,
        k1=1.2,
        b=0.75,
        avg_len=150.0,
        threads=4,
    )
    encoder = FastEmbedSparseEncoder(mc_spec, cache_dir=tmp_path / "fe_cache")
    assert init_calls == []
    assert encoder.encode([], "document") == []
    assert init_calls == []

    doc_vecs = encoder.encode(["hello world"], "document")
    q_vecs = encoder.encode(["hello"], "query")

    assert len(init_calls) == 1
    assert init_calls[0]["model_name"] == "Qdrant/minicoil-v1"
    assert init_calls[0]["k"] == pytest.approx(1.2)
    assert init_calls[0]["b"] == pytest.approx(0.75)
    assert init_calls[0]["avg_len"] == pytest.approx(150.0)
    assert init_calls[0]["threads"] == 4
    assert passage_calls == [(["hello world"], 16)]
    assert query_calls == [(["hello"], 16)]
    # Zero dropped, duplicate index 5 summed (0.5 + 0.25), negative preserved, sorted ascending.
    assert doc_vecs == [SparseVectorData(indices=(5, 10), values=(0.75, -0.25))]
    assert len(q_vecs) == 1
    assert q_vecs[0].indices == (5, 10)
    assert q_vecs[0].values == pytest.approx((0.8, 1.2))


def test_qdrant_local_index_applies_idf_modifier_for_minicoil(tmp_path: Path) -> None:
    chunks = [
        Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="common rare"),
        Chunk(chunk_id="c1", doc_id="d1", original_index=0, content="common"),
    ]
    sparse_vecs = [
        SparseVectorData(indices=(1, 2), values=(1.0, 1.0)),
        SparseVectorData(indices=(1,), values=(1.0,)),
    ]
    query_sv = SparseVectorData(indices=(1, 2), values=(1.0, 1.0))

    with QdrantLocalIndex(tmp_path / "qdrant") as index:
        index.recreate_collection("no_idf", enable_sparse=True, sparse_idf=False)
        index.index_chunks("no_idf", chunks, sparse_vectors=sparse_vecs)
        plain_hits = {h.chunk_id: h.score for h in index.search_sparse("no_idf", query_sv, limit=2)}

        index.recreate_collection("with_idf", enable_sparse=True, sparse_idf=True)
        index.index_chunks("with_idf", chunks, sparse_vectors=sparse_vecs)
        idf_hits = {h.chunk_id: h.score for h in index.search_sparse("with_idf", query_sv, limit=2)}

    # Without IDF, plain dot product scores c0=2.0, c1=1.0.
    assert plain_hits["c0"] == pytest.approx(2.0)
    assert plain_hits["c1"] == pytest.approx(1.0)
    # With Modifier.IDF, rare term 2 outweighs common term 1 -> ratio c0/c1 > 2.0.
    assert idf_hits["c0"] / idf_hits["c1"] > 2.0


def test_stage_v3b_head_to_head_comparison_and_warm_cache_replay(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embedder = _FakeContextualizedEmbedder(registry.get_model("fixture-v2"))
    cold_sparse = _CountingFakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))

    result, out_path = run_stage_v3b(
        registry,
        contextualized_embedder=embedder,
        sparse_encoder=cold_sparse,
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert out_path.exists()
    assert RunResult.model_validate_json(out_path.read_text(encoding="utf-8")) == result
    assert result.stage == "v3b"
    assert result.dense_stage == "v2"
    assert result.sparse_encoder == "splade-pp"
    assert result.retrieval_mode == "rrf"
    assert result.sparse_stats is not None
    assert result.sparse_stats.cache_hits == 0
    assert result.sparse_stats.cache_misses == 5  # 3 chunks + 2 queries
    assert result.sparse_stats.inference_batches == 3  # ceil(3/2)=2 doc + ceil(2/2)=1 query

    assert result.mode_comparisons is not None
    assert [m.mode for m in result.mode_comparisons] == [
        "dense",
        "bm25s",
        "bm25s_rrf",
        "bm25s_linear",
        "learned_sparse",
        "rrf",
        "linear",
    ]
    by_mode = {m.mode: m for m in result.mode_comparisons}
    assert all(m.index_memory_mb > 0.0 for m in result.mode_comparisons)
    assert all(m.candidate_pool_size == 10 for m in result.mode_comparisons)

    # Learned sparse bridges the synonym gap on q0 where lexical BM25S scores 0.
    assert by_mode["bm25s"].metrics.ndcg_at_10 == pytest.approx(0.5)
    assert by_mode["learned_sparse"].metrics.ndcg_at_10 == pytest.approx(1.0)
    assert by_mode["learned_sparse"].lift_vs_bm25s is not None
    assert by_mode["learned_sparse"].lift_vs_bm25s.ndcg_at_10_delta == pytest.approx(0.5)
    assert by_mode["rrf"].lift_vs_bm25s is not None
    assert by_mode["linear"].lift_vs_bm25s is not None
    assert by_mode["rrf"].metrics.ndcg_at_10 == pytest.approx(1.0)
    assert result.metrics == by_mode["rrf"].metrics

    # Warm replay uses Artifact Cache for both dense and learned sparse (0 ONNX batches, $0).
    warm_sparse = _CountingFakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))
    warm_result, _ = run_stage_v3b(
        registry,
        contextualized_embedder=embedder,
        sparse_encoder=warm_sparse,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert warm_sparse.calls == []
    assert warm_result.sparse_stats is not None
    assert warm_result.sparse_stats.cache_hits == 5
    assert warm_result.sparse_stats.cache_misses == 0
    assert warm_result.sparse_stats.inference_batches == 0
    assert warm_result.actual_run_cost_usd == pytest.approx(0.0)
    assert warm_result.metrics == result.metrics

    # Selecting minicoil-v1 writes a distinct suffixed run record and exercises requires_idf=True.
    mc_sparse = _CountingFakeLearnedSparseEncoder(registry.get_sparse_encoder("minicoil-v1"))
    mc_result, mc_path = run_stage_v3b(
        registry,
        sparse_encoder_name="minicoil-v1",
        contextualized_embedder=embedder,
        sparse_encoder=mc_sparse,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert mc_path != out_path
    assert "minicoil-v1" in mc_path.name
    assert mc_result.sparse_encoder == "minicoil-v1"

    # Injecting a custom sparse_encoder without sparse_encoder_name still keeps metadata synced.
    injected_res, injected_path = run_stage_v3b(
        registry,
        contextualized_embedder=embedder,
        sparse_encoder=mc_sparse,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert injected_res.sparse_encoder == "Qdrant/minicoil-v1"
    assert injected_path != out_path
    assert "minicoil-v1" in injected_path.name

    # miniCOIL custom k1/b are forwarded to cache payload even when avg_len is omitted.
    mc_no_avglen = SparseEncoderSpec(
        provider="fastembed",
        model_id="Qdrant/minicoil-v1",
        requires_idf=True,
        k1=1.8,
        b=0.6,
    )
    mc_payload = sparse_embedding_cache_payload(mc_no_avglen, "sample", "document")
    assert mc_payload["k1"] == pytest.approx(1.8)
    assert mc_payload["b"] == pytest.approx(0.6)
    assert "avg_len" not in mc_payload


def test_stage_v3b_document_slice_pytrec_eval_parity_and_cost_guard(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    doc_slice = BenchmarkSlice(
        slice_id="reasoning",
        name="Fixture Reasoning",
        relevance_unit="document",
        corpus=Corpus(
            slice_id="reasoning",
            documents=(
                Document(
                    doc_id="Pony/a.txt",
                    content="doc a",
                    chunks=(
                        Chunk(
                            chunk_id="a::0",
                            doc_id="Pony/a.txt",
                            original_index=0,
                            content="SEMANTIC_TARGET session expiry pony capability",
                        ),
                        Chunk(
                            chunk_id="a::1",
                            doc_id="Pony/a.txt",
                            original_index=1,
                            content="DISTRACTOR_A helper text",
                        ),
                    ),
                ),
                Document(
                    doc_id="Pony/b.txt",
                    content="doc b",
                    chunks=(
                        Chunk(
                            chunk_id="b::0",
                            doc_id="Pony/b.txt",
                            original_index=0,
                            content="LEXICAL_TARGET iso_consume_recover_token",
                        ),
                    ),
                ),
                Document(
                    doc_id="Pony/c.txt",
                    content="doc c",
                    chunks=(
                        Chunk(
                            chunk_id="c::0",
                            doc_id="Pony/c.txt",
                            original_index=0,
                            content="DISTRACTOR_A unrelated notes",
                        ),
                    ),
                ),
            ),
        ),
        queries=(
            Query(
                query_id="0",
                text="conceptual pony capability timeout",
                golden_relevance_units=("Pony/a.txt", "Pony/b.txt"),
            ),
            Query(
                query_id="1",
                text="iso_consume_recover_token usage",
                golden_relevance_units=("Pony/b.txt",),
            ),
        ),
    )

    # Dry-run cost guard rejects cold dense stage when declined.
    cold_embedder = _FakeContextualizedEmbedder(registry.get_model("fixture-v2"))
    seen_est: list[StageV1CostEstimate | StageV2CostEstimate] = []

    def _reject(est: StageV1CostEstimate | StageV2CostEstimate) -> bool:
        seen_est.append(est)
        return False

    with pytest.raises(IngestionAbortedError):
        run_stage_v3b(
            registry,
            benchmark_slice=doc_slice,
            contextualized_embedder=cold_embedder,
            sparse_encoder=_CountingFakeLearnedSparseEncoder(
                registry.get_sparse_encoder("splade-pp")
            ),
            token_counter=_word_counter,
            confirm_fn=_reject,
        )
    assert len(seen_est) == 1
    assert cold_embedder.doc_calls == 0

    result, _ = run_stage_v3b(
        registry,
        benchmark_slice=doc_slice,
        contextualized_embedder=cold_embedder,
        sparse_encoder=_CountingFakeLearnedSparseEncoder(
            registry.get_sparse_encoder("splade-pp")
        ),
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert result.mode_comparisons is not None
    assert len(result.mode_comparisons) == 7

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
        m = mode_eval.metrics
        assert m.ndcg_at_10 == pytest.approx(sum(s["ndcg_cut_10"] for s in scores.values()) / n)
        assert m.recall_at_1 == pytest.approx(sum(s["recall_1"] for s in scores.values()) / n)
        assert m.hit_at_1 == pytest.approx(sum(s["P_1"] for s in scores.values()) / n)
        assert m.hit_at_1 == pytest.approx(sum(s["success_1"] for s in scores.values()) / n)
        assert m.recall_at_5 == pytest.approx(sum(s["recall_5"] for s in scores.values()) / n)
        assert m.recall_at_10 == pytest.approx(sum(s["recall_10"] for s in scores.values()) / n)
        assert m.mrr_at_10 == pytest.approx(sum(s["recip_rank"] for s in scores.values()) / n)

    rrf_eval = next(m for m in result.mode_comparisons if m.mode == "rrf")
    assert rrf_eval.per_query[0].recall_at_1 == pytest.approx(0.5)
    assert rrf_eval.per_query[0].hit_at_1 == pytest.approx(1.0)


def test_cli_stage_v3b_warm_offline_run_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    reg_file = tmp_path / "registry.toml"

    # Pre-warm both dense and learned sparse Artifact Cache entries offline.
    run_stage_v3b(
        registry,
        contextualized_embedder=_FakeContextualizedEmbedder(registry.get_model("fixture-v2")),
        sparse_encoder=_CountingFakeLearnedSparseEncoder(
            registry.get_sparse_encoder("splade-pp")
        ),
        token_counter=_word_counter,
        auto_approve=True,
    )
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setenv("COLUMNS", "180")

    runner = CliRunner()
    out_file = tmp_path / "cli_v3b.json"
    resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3b",
            "--slice",
            "direct-codebase",
            "--sparse-encoder",
            "splade-pp",
            "--fusion",
            "linear",
            "--registry",
            str(reg_file),
            "--output",
            str(out_file),
        ],
    )
    assert resp.exit_code == 0, resp.output
    assert "Pure BM25S" in resp.output
    assert "Pure splade-pp" in resp.output
    assert "dBM25S" in resp.output
    assert "Sparse Cache" in resp.output
    parsed = RunResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.stage == "v3b"
    assert parsed.retrieval_mode == "linear"
    assert parsed.mode_comparisons is not None
    assert len(parsed.mode_comparisons) == 7

    # Dry-run succeeds on V3b.
    dry_resp = runner.invoke(
        app,
        ["run", "--stage", "v3b", "--dry-run", "--registry", str(reg_file)],
    )
    assert dry_resp.exit_code == 0, dry_resp.output
    assert estimate_stage_v3b_cost(registry, dense_stage="v0") is None

    # Invalid encoder/flag combinations fail cleanly.
    bad_enc = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3b",
            "--sparse-encoder",
            "bm25s",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_enc.exit_code != 0

    bad_unknown = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3b",
            "--sparse-encoder",
            "nonexistent",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_unknown.exit_code != 0

    bad_stage = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3a",
            "--sparse-encoder",
            "splade-pp",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_stage.exit_code != 0


def test_default_registry_configures_stage_v3b_splade_and_minicoil() -> None:
    registry = load_registry()
    v3b = registry.get_stage("v3b")
    assert v3b.dense_stage == "v2"
    assert v3b.sparse_encoder == "splade-pp"
    assert v3b.fusion_strategy == "rrf"
    assert v3b.candidate_pool_size == 50

    splade = registry.get_sparse_encoder("splade-pp")
    assert splade.provider == "fastembed"
    assert splade.model_id == "prithivida/Splade_PP_en_v1"
    assert splade.requires_idf is False

    minicoil = registry.get_sparse_encoder("minicoil-v1")
    assert minicoil.provider == "fastembed"
    assert minicoil.model_id == "Qdrant/minicoil-v1"
    assert minicoil.requires_idf is True
    assert minicoil.avg_len == pytest.approx(150.0)
