import json
import math
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from contextual_retrieval.cli import app
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    Corpus,
    Document,
    EmbeddingBatch,
    InputType,
    Query,
    RunResult,
)
from contextual_retrieval.pipeline import run_stage_v0
from contextual_retrieval.registry import ModelSpec, RegistryConfig, load_registry


class OrthogonalFakeEmbedder:
    _VECTORS: dict[str, list[float]] = {
        "chunk_alpha": [1.0, 0.0, 0.0, 0.0],
        "chunk_beta": [0.0, 1.0, 0.0, 0.0],
        "chunk_gamma": [0.0, 0.0, 1.0, 0.0],
        "chunk_delta": [0.0, 0.0, 0.0, 1.0],
        "query_alpha": [1.0, 0.0, 0.0, 0.0],
        "query_gamma": [0.0, 0.0, 1.0, 0.0],
        "query_beta_delta": [0.0, 0.8, 0.0, 0.6],
    }

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.calls: list[tuple[list[str], InputType]] = []

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        batch = list(texts)
        self.calls.append((batch, input_type))
        vectors = [self._VECTORS[text] for text in batch]
        return EmbeddingBatch(vectors=vectors, total_tokens=len(batch) * 100)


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
embedding_model = "fixture-embed"

[models."fixture-embed"]
provider = "voyage"
model_id = "fixture-embed-v1"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[slices."direct-codebase"]
name = "Direct Codebase"
format = "anthropic_prechunked"
relevance_unit = "chunk"
corpus_file = "codebase_chunks.json"
queries_file = "evaluation_set.jsonl"
corpus_url = "https://example.invalid/corpus.json"
queries_url = "https://example.invalid/queries.jsonl"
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
                    "doc_id": "doc_1",
                    "original_uuid": "uuid-1",
                    "content": "chunk_alpha chunk_beta",
                    "chunks": [
                        {
                            "chunk_id": "doc_1_chunk_0",
                            "original_index": 0,
                            "content": "chunk_alpha",
                        },
                        {
                            "chunk_id": "doc_1_chunk_1",
                            "original_index": 1,
                            "content": "chunk_beta",
                        },
                    ],
                },
                {
                    "doc_id": "doc_2",
                    "original_uuid": "uuid-2",
                    "content": "chunk_gamma chunk_delta",
                    "chunks": [
                        {
                            "chunk_id": "doc_2_chunk_0",
                            "original_index": 0,
                            "content": "chunk_gamma",
                        },
                        {
                            "chunk_id": "doc_2_chunk_1",
                            "original_index": 1,
                            "content": "chunk_delta",
                        },
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "evaluation_set.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"query": "query_alpha", "golden_chunk_uuids": [["uuid-1", 0]]}),
                json.dumps({"query": "query_gamma", "golden_chunk_uuids": [["uuid-2", 0]]}),
                json.dumps(
                    {
                        "query": "query_beta_delta",
                        "golden_chunk_uuids": [["uuid-1", 1], ["uuid-2", 1]],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return registry


def test_stage_v0_end_to_end_and_cached_repeat_run(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    model_spec = registry.get_model("fixture-embed")

    embedder_run_1 = OrthogonalFakeEmbedder(model_spec)
    result_1, output_path_1 = run_stage_v0(registry, embedder=embedder_run_1)

    assert output_path_1.exists()
    loaded_from_disk = RunResult.model_validate_json(output_path_1.read_text(encoding="utf-8"))
    assert loaded_from_disk == result_1

    assert result_1.stage == "v0"
    assert result_1.slice_id == "direct-codebase"
    assert result_1.embedding_model == "fixture-embed-v1"
    assert result_1.corpus_documents == 2
    assert result_1.corpus_chunks == 4
    assert result_1.query_count == 3
    assert result_1.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert result_1.metrics.recall_at_5 == pytest.approx(1.0)
    assert result_1.metrics.recall_at_10 == pytest.approx(1.0)
    assert result_1.metrics.mrr_at_10 == pytest.approx(1.0)
    assert result_1.latency.p50_ms >= 0.0
    assert result_1.latency.p95_ms >= result_1.latency.p50_ms
    assert result_1.index_memory_mb > 0.0
    assert result_1.embedding_stats.cache_misses == 7
    assert result_1.embedding_stats.cache_hits == 0
    assert result_1.embedding_stats.external_calls == 2
    assert result_1.estimated_api_cost_usd == pytest.approx((700 / 1_000_000) * 0.06)
    assert result_1.actual_run_cost_usd == pytest.approx(result_1.estimated_api_cost_usd)

    embedder_run_2 = OrthogonalFakeEmbedder(model_spec)
    result_2, _ = run_stage_v0(registry, embedder=embedder_run_2)

    assert len(embedder_run_2.calls) == 0
    assert result_2.embedding_stats.external_calls == 0
    assert result_2.embedding_stats.cache_hits == 7
    assert result_2.embedding_stats.cache_misses == 0
    assert result_2.actual_run_cost_usd == pytest.approx(0.0)
    assert result_2.estimated_api_cost_usd == pytest.approx(result_1.estimated_api_cost_usd)
    assert result_2.metrics == result_1.metrics


def test_cli_runs_cached_stage_v0_end_to_end_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    run_stage_v0(
        registry,
        embedder=OrthogonalFakeEmbedder(registry.get_model("fixture-embed")),
    )
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    output_file = tmp_path / "cli_result.json"
    runner = CliRunner()
    response = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v0",
            "--slice",
            "direct-codebase",
            "--registry",
            str(tmp_path / "registry.toml"),
            "--output",
            str(output_file),
        ],
    )

    assert response.exit_code == 0, response.output
    assert output_file.exists()
    parsed = RunResult.model_validate_json(output_file.read_text(encoding="utf-8"))
    assert parsed.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert parsed.embedding_stats.external_calls == 0


def test_default_project_registry_loads_configured_models_and_slices() -> None:
    registry = load_registry()
    stage = registry.get_stage("v0")
    model = registry.get_model(stage.embedding_model)
    direct_slice = registry.get_slice(registry.defaults.slice)
    reasoning_slice = registry.get_slice("reasoning")

    assert model.model_id == "voyage-4"
    assert model.provider == "voyage"
    assert model.dimensions == 1024
    assert direct_slice.relevance_unit == "chunk"
    assert reasoning_slice.format == "raw_documents"
    assert reasoning_slice.relevance_unit == "document"
    assert reasoning_slice.chunk_size == 1600
    assert reasoning_slice.chunk_overlap == 200
    assert reasoning_slice.candidate_pool_size == 50

    with pytest.raises(KeyError):
        registry.get_model("nonexistent-model")


class MappingFakeEmbedder:
    def __init__(self, model_spec: ModelSpec, vectors: dict[str, list[float]]) -> None:
        self.model_spec = model_spec
        self._vectors = vectors
        self.calls: list[tuple[list[str], InputType]] = []

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        batch = list(texts)
        self.calls.append((batch, input_type))
        return EmbeddingBatch(
            vectors=[self._vectors[text] for text in batch],
            total_tokens=len(batch) * 50,
        )


def test_stage_v0_document_slice_dedups_and_expands_fetch_for_ten_unique_docs(
    tmp_path: Path,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    # Configure candidate_pool_size=12 so initial fetch of 12 chunks from doc_00 (18 chunks)
    # must adaptively expand to guarantee 10 distinct parent Documents.
    registry = registry.model_copy(
        update={
            "slices": {
                **registry.slices,
                "reasoning": registry.slices["direct-codebase"].model_copy(
                    update={
                        "name": "Reasoning — Fixture",
                        "format": "raw_documents",
                        "relevance_unit": "document",
                        "candidate_pool_size": 12,
                    }
                ),
            }
        }
    )
    model_spec = registry.get_model("fixture-embed")

    # doc_00 has 18 chunks scoring higher than all other docs so an initial limit of 10-12
    # chunks cannot yield 10 unique documents without adaptive expansion.
    vectors: dict[str, list[float]] = {"q_reasoning": [1.0, 0.0, 0.0, 0.0]}
    documents: list[Document] = []

    dominant_chunks: list[Chunk] = []
    for i in range(18):
        text = f"dominant_chunk_{i}"
        angle = 0.01 * (i + 1)
        vectors[text] = [math.cos(angle), math.sin(angle), 0.0, 0.0]
        dominant_chunks.append(
            Chunk(
                chunk_id=f"doc_00::chunk_{i:04d}",
                doc_id="doc_00",
                original_index=i,
                content=text,
            )
        )
    documents.append(Document(doc_id="doc_00", content="dominant", chunks=tuple(dominant_chunks)))

    for doc_idx in range(1, 12):
        text = f"other_doc_{doc_idx}"
        angle = 0.25 + 0.08 * doc_idx
        vectors[text] = [math.cos(angle), math.sin(angle), 0.0, 0.0]
        documents.append(
            Document(
                doc_id=f"doc_{doc_idx:02d}",
                content=text,
                chunks=(
                    Chunk(
                        chunk_id=f"doc_{doc_idx:02d}::chunk_0000",
                        doc_id=f"doc_{doc_idx:02d}",
                        original_index=0,
                        content=text,
                    ),
                ),
            )
        )

    doc_slice = BenchmarkSlice(
        slice_id="reasoning",
        name="Reasoning — Fixture",
        relevance_unit="document",
        corpus=Corpus(slice_id="reasoning", documents=tuple(documents)),
        queries=(
            Query(
                query_id="q0",
                text="q_reasoning",
                golden_relevance_units=("doc_00", "doc_05", "doc_09"),
            ),
        ),
    )

    embedder_1 = MappingFakeEmbedder(model_spec, vectors)
    result_1, output_1 = run_stage_v0(
        registry,
        benchmark_slice=doc_slice,
        embedder=embedder_1,
    )

    assert output_1.name == "v0_reasoning.json"
    assert result_1.relevance_unit == "document"
    assert result_1.corpus_documents == 12
    assert result_1.corpus_chunks == 29
    retrieved = result_1.per_query[0].retrieved_relevance_units
    assert len(retrieved) == 10
    assert len(set(retrieved)) == 10
    assert retrieved == [f"doc_{i:02d}" for i in range(10)]
    assert result_1.metrics.recall_at_10 == pytest.approx(1.0)
    assert result_1.metrics.recall_at_5 == pytest.approx(1.0 / 3.0)
    assert result_1.metrics.mrr_at_10 == pytest.approx(1.0)

    embedder_2 = MappingFakeEmbedder(model_spec, vectors)
    result_2, _ = run_stage_v0(
        registry,
        benchmark_slice=doc_slice,
        embedder=embedder_2,
    )
    assert embedder_2.calls == []
    assert result_2.actual_run_cost_usd == pytest.approx(0.0)
    assert result_2.metrics == result_1.metrics


def test_cli_runs_reasoning_slice_and_all_slices_separately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
embedding_model = "fixture-embed"

[models."fixture-embed"]
provider = "voyage"
model_id = "fixture-embed-v1"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[slices."direct-codebase"]
name = "Direct Codebase"
format = "anthropic_prechunked"
relevance_unit = "chunk"
corpus_file = "codebase_chunks.json"
queries_file = "evaluation_set.jsonl"

[slices."reasoning"]
name = "Reasoning — BRIGHT/pony (long_documents)"
format = "raw_documents"
relevance_unit = "document"
corpus_file = "bright_docs.parquet"
queries_file = "bright_queries.parquet"
chunk_size = 500
chunk_overlap = 50
candidate_pool_size = 12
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
                    "doc_id": "doc_1",
                    "original_uuid": "uuid-1",
                    "content": "chunk_alpha",
                    "chunks": [
                        {"chunk_id": "doc_1_chunk_0", "original_index": 0, "content": "chunk_alpha"}
                    ],
                },
                {
                    "doc_id": "doc_2",
                    "original_uuid": "uuid-2",
                    "content": "chunk_gamma",
                    "chunks": [
                        {"chunk_id": "doc_2_chunk_0", "original_index": 0, "content": "chunk_gamma"}
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "evaluation_set.jsonl").write_text(
        json.dumps({"query": "query_alpha", "golden_chunk_uuids": [["uuid-1", 0]]}) + "\n",
        encoding="utf-8",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "Pony/a.txt", "content": "pony_doc_a"},
                {"id": "Pony/b.txt", "content": "pony_doc_b"},
            ]
        ),
        raw_dir / "bright_docs.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "0",
                    "query": "pony_query_b",
                    "gold_ids_long": ["Pony/b.txt"],
                    "excluded_ids": ["N/A"],
                }
            ]
        ),
        raw_dir / "bright_queries.parquet",
    )

    model_spec = registry.get_model("fixture-embed")
    embedder = MappingFakeEmbedder(
        model_spec,
        {
            "chunk_alpha": [1.0, 0.0, 0.0, 0.0],
            "chunk_gamma": [0.0, 0.0, 1.0, 0.0],
            "query_alpha": [1.0, 0.0, 0.0, 0.0],
            "pony_doc_a": [1.0, 0.0, 0.0, 0.0],
            "pony_doc_b": [0.0, 1.0, 0.0, 0.0],
            "pony_query_b": [0.0, 1.0, 0.0, 0.0],
        },
    )
    run_stage_v0(registry, slice_id="direct-codebase", embedder=embedder)
    run_stage_v0(registry, slice_id="reasoning", embedder=embedder)

    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    runner = CliRunner()
    single_resp = runner.invoke(
        app,
        ["run", "--stage", "v0", "--slice", "reasoning", "--registry", str(registry_file)],
    )
    assert single_resp.exit_code == 0, single_resp.output
    assert "Reasoning" in single_resp.output

    all_resp = runner.invoke(
        app,
        ["run", "--stage", "v0", "--slice", "all", "--registry", str(registry_file)],
    )
    assert all_resp.exit_code == 0, all_resp.output
    assert "Direct Codebase" in all_resp.output
    assert "Reasoning" in all_resp.output

    results_dir = registry.resolve_path(registry.paths.results_dir)
    direct_res = RunResult.model_validate_json(
        (results_dir / "v0_direct-codebase.json").read_text(encoding="utf-8")
    )
    reasoning_res = RunResult.model_validate_json(
        (results_dir / "v0_reasoning.json").read_text(encoding="utf-8")
    )
    assert direct_res.relevance_unit == "chunk"
    assert reasoning_res.relevance_unit == "document"
    assert reasoning_res.metrics.ndcg_at_10 == pytest.approx(1.0)

    bad_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v0",
            "--slice",
            "all",
            "--output",
            str(tmp_path / "single.json"),
            "--registry",
            str(registry_file),
        ],
    )
    assert bad_resp.exit_code != 0
