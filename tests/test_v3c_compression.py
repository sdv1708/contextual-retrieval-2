from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import pytrec_eval
from pydantic import ValidationError
from typer.testing import CliRunner

from contextual_retrieval.cli import app
from contextual_retrieval.compression import (
    COMPRESSED_VECTORS_FILE,
    RESCORE_VECTORS_FILE,
    CompressedDenseStore,
    fit_scalar_quantizer,
    slice_matryoshka_vector,
    slice_matryoshka_vectors,
)
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    CompressionConfig,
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
from contextual_retrieval.index import QdrantLocalIndex, measure_collection_storage
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v3c_cost,
    run_stage_v3a,
    run_stage_v3b,
    run_stage_v3c,
)
from contextual_retrieval.registry import (
    ModelSpec,
    RegistryConfig,
    SparseEncoderSpec,
    load_registry,
)


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


class _MatryoshkaFakeEmbedder:
    """Deterministic 16d embedder packing primary semantics into early Matryoshka dims."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.doc_calls = 0
        self.query_calls = 0

    def _encode_one(self, text: str) -> list[float]:
        dim = self.model_spec.dimensions
        vec = np.zeros(dim, dtype=np.float64)
        low = text.lower()
        if "pony" in low or "capability" in low or "semantic_target" in low:
            vec[0] = 0.90
            vec[1] = 0.25
            vec[4 % dim] = 0.20
            vec[8 % dim] = 0.15
        elif "iso_consume" in low or "zx9_err_code" in low or "lexical_target" in low:
            vec[1] = 0.85
            vec[2] = 0.35
            vec[5 % dim] = 0.20
            vec[9 % dim] = 0.15
        elif "distractor" in low:
            vec[2] = 0.80
            vec[3] = 0.45
            vec[6 % dim] = 0.20
        else:
            vec[3] = 0.90
            vec[7 % dim] = 0.25
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0.0 else vec.tolist()

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch:
        self.doc_calls += 1
        doc_vectors = [[self._encode_one(chunk) for chunk in doc] for doc in documents]
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=120)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        self.query_calls += 1
        vectors = [self._encode_one(q) for q in queries]
        return EmbeddingBatch(vectors=vectors, total_tokens=40)


class _FakeLearnedSparseEncoder:
    def __init__(self, spec: SparseEncoderSpec) -> None:
        self._spec = spec

    @property
    def encoder_spec(self) -> SparseEncoderSpec:
        return self._spec

    def encode(
        self,
        texts: Sequence[str],
        input_type: InputType,
    ) -> list[SparseVectorData]:
        out: list[SparseVectorData] = []
        for text in texts:
            low = text.lower()
            weights: dict[int, float] = {}
            if "pony" in low or "capability" in low or "semantic_target" in low:
                weights[10] = 2.0
            if "zx9_err_code" in low or "iso_consume" in low or "lexical_target" in low:
                weights[20] = 3.0
            if "distractor" in low:
                weights[30] = -0.3 if self._spec.requires_idf else 0.3
            ordered = sorted(weights.items())
            out.append(
                SparseVectorData(
                    indices=tuple(k for k, _ in ordered),
                    values=tuple(v for _, v in ordered),
                )
            )
        return out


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
embedding_model = "fixture-v2-8"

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

[stages.v3c]
description = "Fixture V3c"
dense_stage = "v2"
embedding_model = "fixture-v2-16"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 10
matryoshka_dimensions = [16, 8, 4]
precisions = ["float32", "int8", "binary"]
rescore_modes = [false, true]
oversampling = 3.0
scalar_quantile = 0.99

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
dimensions = 8
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[models."fixture-v2-8"]
provider = "voyage"
model_id = "voyage-context-4"
dimensions = 8
cost_per_million_tokens_usd = 0.12
max_batch_size = 8
contextualized = true

[models."fixture-v2-16"]
provider = "voyage"
model_id = "voyage-context-4"
dimensions = 16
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
                    "doc_id": "doc_sem",
                    "original_uuid": "u-sem",
                    "content": "SEMANTIC_TARGET pony capability design",
                    "chunks": [
                        {
                            "chunk_id": "c_sem",
                            "original_index": 0,
                            "content": "SEMANTIC_TARGET pony capability design",
                        }
                    ],
                },
                {
                    "doc_id": "doc_lex",
                    "original_uuid": "u-lex",
                    "content": "LEXICAL_TARGET zx9_err_code handler",
                    "chunks": [
                        {
                            "chunk_id": "c_lex",
                            "original_index": 0,
                            "content": "LEXICAL_TARGET zx9_err_code handler",
                        }
                    ],
                },
                {
                    "doc_id": "doc_dist",
                    "original_uuid": "u-dist",
                    "content": "DISTRACTOR helper utility",
                    "chunks": [
                        {
                            "chunk_id": "c_dist",
                            "original_index": 0,
                            "content": "DISTRACTOR helper utility",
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
                json.dumps(
                    {
                        "query": "pony capability architecture",
                        "golden_chunk_uuids": [["u-sem", 0]],
                    }
                ),
                json.dumps(
                    {
                        "query": "zx9_err_code error handler",
                        "golden_chunk_uuids": [["u-lex", 0]],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return registry


def test_matryoshka_slicing_and_renormalization() -> None:
    raw = [
        [3.0, 4.0, 12.0, 0.0, 5.0, 6.0, 7.0, 8.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0],  # prefix is all-zero -> stays zero safely
    ]

    sliced_4 = slice_matryoshka_vectors(raw, 4)
    assert sliced_4.shape == (2, 4)
    assert sliced_4.dtype == np.float32
    assert np.linalg.norm(sliced_4[0]) == pytest.approx(1.0, abs=1e-6)
    assert sliced_4[0].tolist() == pytest.approx([3.0 / 13.0, 4.0 / 13.0, 12.0 / 13.0, 0.0])
    assert sliced_4[1].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])

    sliced_2 = slice_matryoshka_vectors(raw, 2)
    assert sliced_2.shape == (2, 2)
    assert sliced_2[0].tolist() == pytest.approx([0.6, 0.8], abs=1e-6)
    assert np.linalg.norm(sliced_2[0]) == pytest.approx(1.0, abs=1e-6)

    single_2 = slice_matryoshka_vector(raw[0], 2)
    assert single_2.tolist() == pytest.approx(sliced_2[0].tolist(), abs=1e-6)
    assert slice_matryoshka_vector(raw[1], 2).tolist() == pytest.approx([0.0, 0.0])

    with pytest.raises(ValueError, match="Cannot slice"):
        slice_matryoshka_vectors(raw, 16)
    with pytest.raises(ValueError, match="positive"):
        slice_matryoshka_vectors(raw, 0)
    with pytest.raises(ValueError, match="Cannot slice query"):
        slice_matryoshka_vector(raw[0], 12)


def test_quantized_storage_physical_byte_savings_and_persistence(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, dim = 256, 256
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    vectors = mat.tolist()
    chunks = [
        Chunk(chunk_id=f"c_{i:03d}", doc_id=f"d_{i:03d}", original_index=0, content=f"chunk {i}")
        for i in range(n)
    ]

    storage_dir = tmp_path / "qdrant"
    configs = {
        "f32_256": CompressionConfig(dimensions=256, precision="float32", rescore=False),
        "f32_128": CompressionConfig(dimensions=128, precision="float32", rescore=False),
        "f32_64": CompressionConfig(dimensions=64, precision="float32", rescore=False),
        "i8_raw": CompressionConfig(dimensions=256, precision="int8", rescore=False),
        "i8_rescore": CompressionConfig(dimensions=256, precision="int8", rescore=True),
        "bin_raw": CompressionConfig(dimensions=256, precision="binary", rescore=False),
        "bin_rescore": CompressionConfig(dimensions=256, precision="binary", rescore=True),
    }

    with QdrantLocalIndex(storage_dir) as index:
        for name, cfg in configs.items():
            index.recreate_collection(name, cfg.dimensions, compression=cfg)
            index.index_chunks(name, chunks, vectors)
        initial_hits = index.search_dense("bin_rescore", vectors[0], limit=5)

    # Verify exact physical binary vector file sizes on disk.
    def _vec_file_bytes(col: str) -> int:
        return (storage_dir / "collection" / col / COMPRESSED_VECTORS_FILE).stat().st_size

    assert _vec_file_bytes("f32_256") == n * 256 * 4
    assert _vec_file_bytes("f32_128") == n * 128 * 4
    assert _vec_file_bytes("f32_64") == n * 64 * 4
    assert _vec_file_bytes("i8_raw") == n * 256 * 1
    assert _vec_file_bytes("i8_rescore") == n * 256 * 1
    assert _vec_file_bytes("bin_raw") == n * (256 // 8)
    assert _vec_file_bytes("bin_rescore") == n * (256 // 8)

    # Rescore file exists ONLY when rescore=True.
    assert not (storage_dir / "collection" / "i8_raw" / RESCORE_VECTORS_FILE).exists()
    assert not (storage_dir / "collection" / "bin_raw" / RESCORE_VECTORS_FILE).exists()
    assert (storage_dir / "collection" / "i8_rescore" / RESCORE_VECTORS_FILE).stat().st_size == (
        n * 256 * 4
    )
    assert (storage_dir / "collection" / "bin_rescore" / RESCORE_VECTORS_FILE).stat().st_size == (
        n * 256 * 4
    )

    f32_256 = measure_collection_storage(storage_dir, "f32_256")
    f32_128 = measure_collection_storage(storage_dir, "f32_128")
    f32_64 = measure_collection_storage(storage_dir, "f32_64")
    i8_raw = measure_collection_storage(storage_dir, "i8_raw")
    i8_rescore = measure_collection_storage(storage_dir, "i8_rescore")
    bin_raw = measure_collection_storage(storage_dir, "bin_raw")
    bin_rescore = measure_collection_storage(storage_dir, "bin_rescore")

    assert f32_256.index_bytes > f32_128.index_bytes > f32_64.index_bytes
    assert f32_256.index_bytes > i8_raw.index_bytes > bin_raw.index_bytes
    assert i8_raw.rescore_bytes == 0
    assert bin_raw.rescore_bytes == 0
    assert i8_rescore.rescore_bytes == n * 256 * 4
    assert bin_rescore.rescore_bytes == n * 256 * 4
    assert bin_rescore.index_bytes < f32_256.index_bytes / 10

    # Reopening QdrantLocalIndex reloads the persisted CompressedDenseStore identically.
    with QdrantLocalIndex(storage_dir) as reopened:
        reloaded_hits = reopened.search_dense("bin_rescore", vectors[0], limit=5)
    assert reloaded_hits == initial_hits
    assert reloaded_hits[0].chunk_id == "c_000"


def test_quantization_rescoring_recovers_exact_ranking(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="rescore"):
        CompressionConfig(dimensions=8, precision="float32", rescore=True)

    # Query has all positive coordinates, heavily concentrated on dim 0.
    query = [0.99, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
    # True best match has tiny negative noise on dims 2..7 (Hamming mismatch on 6/8 bits!)
    # yet cosine ~ 0.99 with query.
    v_best = [0.995, 0.05, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01]
    # Distractor matches EVERY sign bit of query (Hamming = 0!) yet points mostly along dim 1.
    v_distractor = [0.05, 0.99, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
    # Unrelated vector has all negative signs (Hamming = 8).
    v_far = [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]

    chunks = [
        Chunk(chunk_id="c_best", doc_id="d_best", original_index=0, content="best"),
        Chunk(chunk_id="c_dist", doc_id="d_dist", original_index=0, content="dist"),
        Chunk(chunk_id="c_far", doc_id="d_far", original_index=0, content="far"),
    ]
    vectors = [v_best, v_distractor, v_far]

    with QdrantLocalIndex(tmp_path / "qdrant") as index:
        cfg_f32 = CompressionConfig(dimensions=8, precision="float32", rescore=False)
        cfg_bin_raw = CompressionConfig(dimensions=8, precision="binary", rescore=False)
        cfg_bin_rescore = CompressionConfig(
            dimensions=8,
            precision="binary",
            rescore=True,
            oversampling=3.0,
        )
        cfg_i8_rescore = CompressionConfig(
            dimensions=8,
            precision="int8",
            rescore=True,
            oversampling=3.0,
        )

        for name, cfg in (
            ("f32", cfg_f32),
            ("bin_raw", cfg_bin_raw),
            ("bin_rescore", cfg_bin_rescore),
            ("i8_rescore", cfg_i8_rescore),
        ):
            index.recreate_collection(name, 8, compression=cfg)
            index.index_chunks(name, chunks, vectors)

        f32_hits = index.search_dense("f32", query, limit=1)
        bin_raw_hits = index.search_dense("bin_raw", query, limit=1)
        bin_rescore_hits = index.search_dense("bin_rescore", query, limit=1)
        i8_rescore_hits = index.search_dense("i8_rescore", query, limit=1)

    # Without rescoring, 1-bit binary ranks the sign-aligned distractor #1 (Hamming=0 -> score=1.0).
    assert bin_raw_hits[0].chunk_id == "c_dist"
    assert bin_raw_hits[0].score == pytest.approx(1.0)

    # With 3x oversampling + full-precision rescoring, binary and int8 recover exact float32 #1.
    assert f32_hits[0].chunk_id == "c_best"
    assert bin_rescore_hits[0].chunk_id == "c_best"
    assert bin_rescore_hits[0].score == pytest.approx(f32_hits[0].score, abs=1e-6)
    assert i8_rescore_hits[0].chunk_id == "c_best"
    assert i8_rescore_hits[0].score == pytest.approx(f32_hits[0].score, abs=1e-6)


def test_scalar_int8_rescoring_recovery_quantile_fallback_and_tie_breaking(tmp_path: Path) -> None:
    # 1. Quantile clipping fallback on sparse one-hot matrix (>99.5% zeros).
    sparse_mat = np.eye(256, dtype=np.float32)
    offset, scale = fit_scalar_quantizer(sparse_mat, quantile=0.99)
    assert offset == pytest.approx(0.0)
    assert scale == pytest.approx(1.0 / 255.0)

    # 2. Scalar int8 rescoring recovers exact float32 ordering when 8-bit bins quantize apart.
    # Tight 0.80 quantile clips extreme dim 0 values so int8 collapses c_true and c_close;
    # rescoring restores exact float32 cosine #1 (c_true).
    q = [0.999, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    v_true = [0.999, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    v_close = [0.995, 0.09, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    v_noise = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    # Place c_close BEFORE c_true so raw int8 tie/clipping favors c_close ("a_close" < "z_true").
    chunks = [
        Chunk(chunk_id="a_close", doc_id="d0", original_index=0, content="close"),
        Chunk(chunk_id="z_true", doc_id="d1", original_index=0, content="true"),
        Chunk(chunk_id="m_noise", doc_id="d2", original_index=0, content="noise"),
    ]
    vecs = [v_close, v_true, v_noise]

    cfg_i8_raw = CompressionConfig(
        dimensions=8, precision="int8", rescore=False, scalar_quantile=0.80
    )
    cfg_i8_res = CompressionConfig(
        dimensions=8, precision="int8", rescore=True, oversampling=3.0, scalar_quantile=0.80
    )
    with (
        CompressedDenseStore.build(tmp_path / "i8_raw", chunks, vecs, cfg_i8_raw) as s_raw,
        CompressedDenseStore.build(tmp_path / "i8_res", chunks, vecs, cfg_i8_res) as s_res,
    ):
        raw_top = s_raw.search(q, limit=1)
        res_top = s_res.search(q, limit=1)
    assert raw_top[0].chunk_id != "z_true"
    assert res_top[0].chunk_id == "z_true"
    assert res_top[0].score == pytest.approx(1.0, abs=1e-5)

    # 3. Binary boundary tie-breaking is strictly (-score, chunk_id), independent of corpus order.
    tie_chunks = [
        Chunk(chunk_id="c_03", doc_id="d3", original_index=0, content="3"),
        Chunk(chunk_id="c_01", doc_id="d1", original_index=0, content="1"),
        Chunk(chunk_id="c_02", doc_id="d2", original_index=0, content="2"),
    ]
    tie_vecs = [[0.5, 0.5, 0.5, 0.5]] * 3
    tie_cfg = CompressionConfig(dimensions=4, precision="binary", rescore=False)
    with (
        CompressedDenseStore.build(tmp_path / "t1", tie_chunks, tie_vecs, tie_cfg) as s1,
        CompressedDenseStore.build(
            tmp_path / "t2", list(reversed(tie_chunks)), tie_vecs, tie_cfg
        ) as s2,
    ):
        hits_1 = [h.chunk_id for h in s1.search([1.0, 1.0, 1.0, 1.0], limit=2)]
        hits_2 = [h.chunk_id for h in s2.search([1.0, 1.0, 1.0, 1.0], limit=2)]
    assert hits_1 == ["c_01", "c_02"]
    assert hits_2 == ["c_01", "c_02"]


def test_compressed_dense_composes_with_hybrid_pipelines(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embedder_8 = _MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-8"))
    embedder_16 = _MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-16"))
    sparse_enc = _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))

    comp = CompressionConfig(dimensions=4, precision="binary", rescore=True, oversampling=3.0)
    v3a_res, v3a_path = run_stage_v3a(
        registry,
        compression=comp,
        contextualized_embedder=embedder_8,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert v3a_path.exists()
    assert v3a_res.compression_config == comp
    assert v3a_res.dimensions == 4
    assert v3a_res.mode_comparisons is not None
    assert v3a_res.metrics.ndcg_at_10 == pytest.approx(1.0)

    v3b_res, v3b_path = run_stage_v3b(
        registry,
        compression=CompressionConfig(dimensions=4, precision="int8", rescore=True),
        contextualized_embedder=embedder_8,
        sparse_encoder=sparse_enc,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert v3b_path.exists()
    assert v3b_res.compression_config is not None
    assert v3b_res.compression_config.precision == "int8"
    assert v3b_res.dimensions == 4
    assert v3b_res.metrics.ndcg_at_10 == pytest.approx(1.0)

    # Stage V3c hybrid sweeps compose compressed dense vectors with both bm25s and learned sparse.
    v3c_bm25, v3c_bm25_path = run_stage_v3c(
        registry,
        dimensions=[16, 8],
        precisions=["float32", "binary"],
        rescore_modes=[False, True],
        sparse_encoder_name="bm25s",
        fusion_strategy="rrf",
        contextualized_embedder=embedder_16,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert v3c_bm25_path.exists()
    assert "hybrid_bm25s" in v3c_bm25_path.name
    assert v3c_bm25.retrieval_mode == "rrf"
    assert v3c_bm25.sparse_encoder == "bm25s"
    assert v3c_bm25.compression_sweeps is not None
    assert len(v3c_bm25.compression_sweeps) == 6  # 2 dims * (float32 + binary raw + binary rescore)
    assert all(e.retrieval_mode == "rrf" for e in v3c_bm25.compression_sweeps)
    assert all(e.sparse_encoder == "bm25s" for e in v3c_bm25.compression_sweeps)

    v3c_splade, _ = run_stage_v3c(
        registry,
        dimensions=[16, 8],
        precisions=["float32", "int8"],
        rescore_modes=[True],
        sparse_encoder_name="splade-pp",
        fusion_strategy="linear",
        contextualized_embedder=embedder_16,
        sparse_encoder=sparse_enc,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert v3c_splade.retrieval_mode == "linear"
    assert v3c_splade.sparse_stats is not None
    assert v3c_splade.compression_sweeps is not None
    assert len(v3c_splade.compression_sweeps) == 4


def test_stage_v3c_sweep_document_slice_pytrec_eval_and_cost_guard(tmp_path: Path) -> None:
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
                            content="SEMANTIC_TARGET pony capability rules",
                        ),
                        Chunk(
                            chunk_id="a::1",
                            doc_id="Pony/a.txt",
                            original_index=1,
                            content="DISTRACTOR filler",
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
                            content="LEXICAL_TARGET iso_consume semantics",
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
                            content="unrelated notes",
                        ),
                    ),
                ),
            ),
        ),
        queries=(
            Query(
                query_id="0",
                text="pony capability reasoning",
                golden_relevance_units=("Pony/a.txt", "Pony/b.txt"),
            ),
            Query(
                query_id="1",
                text="iso_consume reference",
                golden_relevance_units=("Pony/b.txt",),
            ),
        ),
    )

    cold_embedder = _MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-16"))
    seen_est: list[StageV1CostEstimate | StageV2CostEstimate] = []

    def _reject(est: StageV1CostEstimate | StageV2CostEstimate) -> bool:
        seen_est.append(est)
        return False

    with pytest.raises(IngestionAbortedError):
        run_stage_v3c(
            registry,
            benchmark_slice=doc_slice,
            contextualized_embedder=cold_embedder,
            token_counter=_word_counter,
            confirm_fn=_reject,
        )
    assert len(seen_est) == 1
    assert cold_embedder.doc_calls == 0

    result, out_path = run_stage_v3c(
        registry,
        benchmark_slice=doc_slice,
        contextualized_embedder=cold_embedder,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert out_path.exists()
    assert RunResult.model_validate_json(out_path.read_text(encoding="utf-8")) == result
    assert result.stage == "v3c"
    assert result.compression_sweeps is not None
    assert len(result.compression_sweeps) == 15  # 3 dims * (1 float32 + 2 int8 + 2 binary)

    by_id = {e.config.config_id(): e for e in result.compression_sweeps}
    assert by_id["16d_float32"].storage.index_bytes > by_id["8d_float32"].storage.index_bytes
    assert by_id["8d_float32"].storage.index_bytes > by_id["4d_float32"].storage.index_bytes
    assert by_id["16d_float32"].storage.index_bytes > by_id["16d_int8_raw"].storage.index_bytes
    assert by_id["16d_int8_raw"].storage.index_bytes > by_id["16d_binary_raw"].storage.index_bytes
    assert by_id["16d_int8_raw"].storage.rescore_bytes == 0
    assert by_id["16d_int8_rescore"].storage.rescore_bytes > 0
    assert by_id["16d_float32"].memory_savings_ratio == pytest.approx(1.0)
    assert by_id["4d_binary_raw"].memory_savings_ratio > 1.0

    # Verify every single sweep entry against official pytrec_eval including Recall@1 & Hit@1.
    for entry in result.compression_sweeps:
        qrels = {
            row.query_id: {gid: 1 for gid in row.golden_relevance_units}
            for row in entry.per_query
        }
        run = {
            row.query_id: {
                doc_id: float(10 - idx)
                for idx, doc_id in enumerate(row.retrieved_relevance_units[:10])
            }
            for row in entry.per_query
        }
        scores = pytrec_eval.RelevanceEvaluator(
            qrels,
            {"ndcg_cut.10", "recall.1,5,10", "P.1", "success.1", "recip_rank"},
        ).evaluate(run)
        n = len(scores)
        m = entry.metrics
        assert m.ndcg_at_10 == pytest.approx(sum(s["ndcg_cut_10"] for s in scores.values()) / n)
        assert m.recall_at_1 == pytest.approx(sum(s["recall_1"] for s in scores.values()) / n)
        assert m.hit_at_1 == pytest.approx(sum(s["P_1"] for s in scores.values()) / n)
        assert m.hit_at_1 == pytest.approx(sum(s["success_1"] for s in scores.values()) / n)
        assert m.recall_at_5 == pytest.approx(sum(s["recall_5"] for s in scores.values()) / n)
        assert m.recall_at_10 == pytest.approx(sum(s["recall_10"] for s in scores.values()) / n)
        assert m.mrr_at_10 == pytest.approx(sum(s["recip_rank"] for s in scores.values()) / n)

    # Multi-gold query 0 has 2 gold docs -> Recall@1 = 0.5 while Hit@1 = 1.0.
    base = by_id["16d_float32"]
    assert base.per_query[0].recall_at_1 == pytest.approx(0.5)
    assert base.per_query[0].hit_at_1 == pytest.approx(1.0)


def test_cli_stage_v3c_sweep_hybrid_dry_run_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    reg_file = tmp_path / "registry.toml"

    # Pre-warm 16d cache offline so CLI runs completely offline at $0.
    run_stage_v3c(
        registry,
        dimensions=[16],
        precisions=["float32"],
        contextualized_embedder=_MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-16")),
        token_counter=_word_counter,
        auto_approve=True,
    )
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setenv("COLUMNS", "180")

    runner = CliRunner()
    out_file = tmp_path / "cli_v3c.json"
    resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3c",
            "--slice",
            "direct-codebase",
            "--dimensions",
            "16,8",
            "--precision",
            "float32,int8,binary",
            "--rescore",
            "both",
            "--oversampling",
            "3.0",
            "--registry",
            str(reg_file),
            "--output",
            str(out_file),
        ],
    )
    assert resp.exit_code == 0, resp.output
    assert "Compression Sweep" in resp.output
    assert "16d float32" in resp.output
    assert "8d binary +rescore" in resp.output
    parsed = RunResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.stage == "v3c"
    assert parsed.compression_sweeps is not None
    assert len(parsed.compression_sweeps) == 10

    # Hybrid V3c CLI run.
    hybrid_out = tmp_path / "cli_v3c_hybrid.json"
    hyb_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3c",
            "--slice",
            "direct-codebase",
            "--dimensions",
            "16,8",
            "--precision",
            "float32,binary",
            "--rescore",
            "on",
            "--sparse-encoder",
            "bm25s",
            "--fusion",
            "rrf",
            "--registry",
            str(reg_file),
            "--output",
            str(hybrid_out),
        ],
    )
    assert hyb_resp.exit_code == 0, hyb_resp.output
    hyb_parsed = RunResult.model_validate_json(hybrid_out.read_text(encoding="utf-8"))
    assert hyb_parsed.sparse_encoder == "bm25s"
    assert hyb_parsed.retrieval_mode == "rrf"

    # Partial sweeps write distinct suffixed files instead of overwriting canonical results.
    full_path = run_stage_v3c(
        registry,
        contextualized_embedder=_MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-16")),
        token_counter=_word_counter,
        auto_approve=True,
    )[1]
    partial_path = run_stage_v3c(
        registry,
        dimensions=[8],
        precisions=["binary"],
        rescore_modes=[False],
        contextualized_embedder=_MatryoshkaFakeEmbedder(registry.get_model("fixture-v2-16")),
        token_counter=_word_counter,
        auto_approve=True,
    )[1]
    assert partial_path != full_path
    assert "d8" in partial_path.name
    assert "binary" in partial_path.name
    assert "rescore_off" in partial_path.name

    # Dry-run succeeds.
    dry_resp = runner.invoke(
        app,
        ["run", "--stage", "v3c", "--dry-run", "--registry", str(reg_file)],
    )
    assert dry_resp.exit_code == 0, dry_resp.output
    assert estimate_stage_v3c_cost(registry, dense_stage="v0") is None

    # Invalid options fail cleanly.
    bad_dim = runner.invoke(
        app,
        ["run", "--stage", "v3c", "--dimensions", "32", "--registry", str(reg_file)],
    )
    assert bad_dim.exit_code != 0

    bad_prec = runner.invoke(
        app,
        ["run", "--stage", "v3c", "--precision", "fp16", "--registry", str(reg_file)],
    )
    assert bad_prec.exit_code != 0

    bad_rescore = runner.invoke(
        app,
        ["run", "--stage", "v3c", "--rescore", "maybe", "--registry", str(reg_file)],
    )
    assert bad_rescore.exit_code != 0

    bad_fusion_no_sparse = runner.invoke(
        app,
        ["run", "--stage", "v3c", "--fusion", "linear", "--registry", str(reg_file)],
    )
    assert bad_fusion_no_sparse.exit_code != 0

    bad_stage_flag = runner.invoke(
        app,
        ["run", "--stage", "v0", "--precision", "int8", "--registry", str(reg_file)],
    )
    assert bad_stage_flag.exit_code != 0
