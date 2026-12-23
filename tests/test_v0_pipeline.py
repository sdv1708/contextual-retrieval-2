import json
from collections.abc import Sequence
from pathlib import Path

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
    """Maps fixture texts to known orthogonal unit vectors so expected ranks are exact."""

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


def _fixture_registry(tmp_path: Path) -> RegistryConfig:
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
relevance_unit = "chunk"
corpus_file = "codebase_chunks.json"
queries_file = "evaluation_set.jsonl"
corpus_url = "https://example.invalid/corpus.json"
queries_url = "https://example.invalid/queries.jsonl"
""".strip(),
        encoding="utf-8",
    )
    return load_registry(registry_file)


def _fixture_slice() -> BenchmarkSlice:
    doc1 = Document(
        doc_id="doc_1",
        doc_uuid="uuid-1",
        content="chunk_alpha chunk_beta",
        chunks=(
            Chunk(
                chunk_id="doc_1_chunk_0",
                doc_id="doc_1",
                doc_uuid="uuid-1",
                original_index=0,
                content="chunk_alpha",
            ),
            Chunk(
                chunk_id="doc_1_chunk_1",
                doc_id="doc_1",
                doc_uuid="uuid-1",
                original_index=1,
                content="chunk_beta",
            ),
        ),
    )
    doc2 = Document(
        doc_id="doc_2",
        doc_uuid="uuid-2",
        content="chunk_gamma chunk_delta",
        chunks=(
            Chunk(
                chunk_id="doc_2_chunk_0",
                doc_id="doc_2",
                doc_uuid="uuid-2",
                original_index=0,
                content="chunk_gamma",
            ),
            Chunk(
                chunk_id="doc_2_chunk_1",
                doc_id="doc_2",
                doc_uuid="uuid-2",
                original_index=1,
                content="chunk_delta",
            ),
        ),
    )
    queries = (
        Query(query_id="q_0000", text="query_alpha", golden_relevance_units=("doc_1_chunk_0",)),
        Query(query_id="q_0001", text="query_gamma", golden_relevance_units=("doc_2_chunk_0",)),
        Query(
            query_id="q_0002",
            text="query_beta_delta",
            golden_relevance_units=("doc_1_chunk_1", "doc_2_chunk_1"),
        ),
    )
    return BenchmarkSlice(
        slice_id="direct-codebase",
        name="Direct Codebase",
        relevance_unit="chunk",
        corpus=Corpus(slice_id="direct-codebase", documents=(doc1, doc2)),
        queries=queries,
    )


def test_stage_v0_end_to_end_and_cached_repeat_run(tmp_path: Path) -> None:
    registry = _fixture_registry(tmp_path)
    benchmark_slice = _fixture_slice()
    model_spec = registry.get_model("fixture-embed")

    embedder_run_1 = OrthogonalFakeEmbedder(model_spec)
    result_1, output_path_1 = run_stage_v0(
        registry,
        benchmark_slice=benchmark_slice,
        embedder=embedder_run_1,
    )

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
    assert result_1.index_vector_bytes == 4 * 4 * 4
    assert result_1.embedding_stats.cache_misses == 7
    assert result_1.embedding_stats.cache_hits == 0
    assert result_1.embedding_stats.external_calls == 2
    assert result_1.estimated_api_cost_usd == pytest.approx((700 / 1_000_000) * 0.06)
    assert result_1.actual_run_cost_usd == pytest.approx(result_1.estimated_api_cost_usd)

    # Repeat run must hit Artifact Cache and make zero external calls.
    embedder_run_2 = OrthogonalFakeEmbedder(model_spec)
    result_2, _ = run_stage_v0(
        registry,
        benchmark_slice=benchmark_slice,
        embedder=embedder_run_2,
    )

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
    registry = _fixture_registry(tmp_path)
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

    # Warm the cache using the fake embedder first, then run the real CLI with no API key set.
    run_stage_v0(
        registry,
        embedder=OrthogonalFakeEmbedder(registry.get_model("fixture-embed")),
    )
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
    slice_spec = registry.get_slice(registry.defaults.slice)

    assert model.model_id == "voyage-4"
    assert model.provider == "voyage"
    assert model.dimensions == 1024
    assert slice_spec.relevance_unit == "chunk"

    with pytest.raises(KeyError):
        registry.get_model("nonexistent-model")
