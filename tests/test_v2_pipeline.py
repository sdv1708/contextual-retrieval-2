from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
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
    StageV2CostEstimate,
)
from contextual_retrieval.embeddings import (
    CONTEXTUALIZED_EMBEDDINGS_NAMESPACE,
    DENSE_EMBEDDINGS_NAMESPACE,
    CachedDenseVector,
    CachedDocumentVectors,
    contextualized_doc_cache_payload,
    dense_embedding_cache_payload,
    tokens_to_usd,
)
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v2_cost,
    run_stage_v0,
    run_stage_v2,
)
from contextual_retrieval.registry import ModelSpec, RegistryConfig, load_registry


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


class _UncontextualizedFlatEmbedder:
    """V0 baseline where raw chunks collapse to a neutral vector."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        vectors: list[list[float]] = []
        for text in texts:
            if input_type == "query" and text == "query_auth":
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif input_type == "query" and text == "query_billing":
                vectors.append([0.0, 1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return EmbeddingBatch(vectors=vectors, total_tokens=len(texts) * 50)


class _SiblingAwareContextualizedEmbedder:
    """Resolves chunk ambiguity using sibling chunks within the same Document."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.doc_calls: list[list[list[str]]] = []
        self.query_calls: list[list[str]] = []

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch:
        payload = [list(doc) for doc in documents]
        self.doc_calls.append(payload)

        doc_vectors: list[list[list[float]]] = []
        total_tokens = 0
        for doc in payload:
            joined = " ".join(doc)
            vecs: list[list[float]] = []
            for chunk in doc:
                total_tokens += _word_counter(chunk) * 20
                if "AUTH_HEADER" in joined:
                    if "def handle" in chunk or "c0" in chunk:
                        vecs.append([1.0, 0.0, 0.0, 0.0])
                    else:
                        vecs.append([0.6, 0.0, 0.0, 0.8])
                elif "BILLING_HEADER" in joined:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
                elif "STORAGE_HEADER" in joined:
                    vecs.append([0.0, 0.0, 1.0, 0.0])
                else:
                    vecs.append([0.0, 0.0, 0.0, 1.0])
            doc_vectors.append(vecs)
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=total_tokens)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        batch = list(queries)
        self.query_calls.append(batch)
        vectors: list[list[float]] = []
        for q in batch:
            if q == "query_auth":
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif q == "query_billing":
                vectors.append([0.0, 1.0, 0.0, 0.0])
            elif q == "query_storage":
                vectors.append([0.0, 0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return EmbeddingBatch(vectors=vectors, total_tokens=len(batch) * 25)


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
embedding_model = "fixture-context"

[models."fixture-v0"]
provider = "voyage"
model_id = "voyage-4"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[models."fixture-context"]
provider = "voyage"
model_id = "voyage-context-4"
dimensions = 4
cost_per_million_tokens_usd = 0.12
max_batch_size = 8
contextualized = true
max_tokens_per_document = 28000
max_tokens_per_batch = 96000
max_chunks_per_batch = 16000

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
                    "doc_id": "auth_doc",
                    "original_uuid": "uuid-auth",
                    "content": "AUTH_HEADER full auth service",
                    "chunks": [
                        {
                            "chunk_id": "auth_0",
                            "original_index": 0,
                            "content": "AUTH_HEADER def handle(req): return check(req)",
                        },
                        {
                            "chunk_id": "auth_1",
                            "original_index": 1,
                            "content": "def refresh(tok): return issue(tok)",
                        },
                    ],
                },
                {
                    "doc_id": "billing_doc",
                    "original_uuid": "uuid-billing",
                    "content": "BILLING_HEADER invoice engine",
                    "chunks": [
                        {
                            "chunk_id": "billing_0",
                            "original_index": 0,
                            "content": "BILLING_HEADER def settle(inv): return charge(inv)",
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
                json.dumps({"query": "query_auth", "golden_chunk_uuids": [["uuid-auth", 0]]}),
                json.dumps({"query": "query_billing", "golden_chunk_uuids": [["uuid-billing", 0]]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return registry


def test_stage_v2_confirmation_guard_blocks_paid_calls_when_declined(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embedder = _SiblingAwareContextualizedEmbedder(registry.get_model("fixture-context"))

    seen_estimates: list[StageV2CostEstimate] = []

    def reject(est: StageV2CostEstimate) -> bool:
        seen_estimates.append(est)
        return False

    with pytest.raises(IngestionAbortedError):
        run_stage_v2(
            registry,
            embedder=embedder,
            token_counter=_word_counter,
            confirm_fn=reject,
        )

    assert len(seen_estimates) == 1
    assert seen_estimates[0].projected_total_cost_usd > 0.0
    assert embedder.doc_calls == []
    assert embedder.query_calls == []


def test_stage_v2_end_to_end_lift_vs_v0_and_zero_cost_warm_replay(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    v0_spec = registry.get_model("fixture-v0")
    v2_spec = registry.get_model("fixture-context")

    v0_result, _ = run_stage_v0(registry, embedder=_UncontextualizedFlatEmbedder(v0_spec))

    est = estimate_stage_v2_cost(registry, token_counter=_word_counter)
    assert est.total_documents == 2
    assert est.total_chunks == 3
    assert est.document_cache_hits == 0
    assert est.document_cache_misses == 2
    assert est.chunk_cache_hits == 0
    assert est.chunk_cache_misses == 3
    assert est.query_cache_hits == 0
    assert est.query_cache_misses == 2
    assert est.has_paid_work is True
    assert est.projected_total_cost_usd == pytest.approx(
        tokens_to_usd(est.total_uncached_tokens, v2_spec.cost_per_million_tokens_usd)
    )

    cold_embedder = _SiblingAwareContextualizedEmbedder(v2_spec)
    v2_result, v2_path = run_stage_v2(
        registry,
        embedder=cold_embedder,
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert v2_path.exists()
    assert RunResult.model_validate_json(v2_path.read_text(encoding="utf-8")) == v2_result
    assert v2_result.stage == "v2"
    assert v2_result.embedding_model == "voyage-context-4"
    assert v2_result.context_model is None
    assert v2_result.context_stats is None
    assert v2_result.ingestion is not None
    assert v2_result.ingestion.context_latency_s == pytest.approx(0.0)
    assert v2_result.ingestion.total_latency_s >= 0.0
    assert v2_result.ingestion.actual_run_cost_usd > 0.0
    assert v2_result.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert v2_result.metrics.recall_at_1 == pytest.approx(1.0)
    assert v2_result.metrics.hit_at_1 == pytest.approx(1.0)
    assert v2_result.lift_vs_baseline is not None
    assert v2_result.lift_vs_baseline.baseline_stage == "v0"
    assert v2_result.lift_vs_baseline.ndcg_at_10_delta == pytest.approx(
        v2_result.metrics.ndcg_at_10 - v0_result.metrics.ndcg_at_10
    )
    assert v2_result.lift_vs_baseline.ndcg_at_10_delta > 0.0

    # Warm replay: zero confirmation, zero external calls, $0 actual cost, identical metrics.
    confirm_called = False

    def should_not_prompt(_: StageV2CostEstimate) -> bool:
        nonlocal confirm_called
        confirm_called = True
        return False

    warm_embedder = _SiblingAwareContextualizedEmbedder(v2_spec)
    warm_result, _ = run_stage_v2(
        registry,
        embedder=warm_embedder,
        token_counter=_word_counter,
        auto_approve=False,
        confirm_fn=should_not_prompt,
    )

    assert confirm_called is False
    assert warm_embedder.doc_calls == []
    assert warm_embedder.query_calls == []
    assert warm_result.actual_run_cost_usd == pytest.approx(0.0)
    assert warm_result.estimated_api_cost_usd == pytest.approx(v2_result.estimated_api_cost_usd)
    assert warm_result.metrics == v2_result.metrics


def test_estimate_stage_v2_cost_accounts_for_partial_cache(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    v2_spec = registry.get_model("fixture-context")
    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"

    billing_chunk = "BILLING_HEADER def settle(inv): return charge(inv)"
    with ArtifactCache(cache_path) as cache:
        cache.put(
            CONTEXTUALIZED_EMBEDDINGS_NAMESPACE,
            contextualized_doc_cache_payload(v2_spec, [billing_chunk]),
            CachedDocumentVectors(vectors=[[0.0, 1.0, 0.0, 0.0]], tokens=40).model_dump(),
        )
        cache.put(
            DENSE_EMBEDDINGS_NAMESPACE,
            dense_embedding_cache_payload(v2_spec, "query_auth", "query"),
            CachedDenseVector(vector=[1.0, 0.0, 0.0, 0.0], tokens=10).model_dump(),
        )

    est = estimate_stage_v2_cost(registry, token_counter=_word_counter)
    expected_doc_tokens = _word_counter("AUTH_HEADER def handle(req): return check(req)") + (
        _word_counter("def refresh(tok): return issue(tok)")
    )
    expected_query_tokens = _word_counter("query_billing")

    assert est.document_cache_hits == 1
    assert est.document_cache_misses == 1
    assert est.chunk_cache_hits == 1
    assert est.chunk_cache_misses == 2
    assert est.query_cache_hits == 1
    assert est.query_cache_misses == 1
    assert est.document_uncached_tokens == expected_doc_tokens
    assert est.query_uncached_tokens == expected_query_tokens
    assert est.projected_total_cost_usd == pytest.approx(
        tokens_to_usd(
            expected_doc_tokens + expected_query_tokens,
            v2_spec.cost_per_million_tokens_usd,
        )
    )


def test_stage_v2_document_slice_records_separate_recall_at_1_and_hit_at_1(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    v2_spec = registry.get_model("fixture-context")

    doc_slice = BenchmarkSlice(
        slice_id="reasoning",
        name="Fixture Reasoning",
        relevance_unit="document",
        corpus=Corpus(
            slice_id="reasoning",
            documents=(
                Document(
                    doc_id="doc_auth",
                    content="AUTH_HEADER doc",
                    chunks=(
                        Chunk(
                            chunk_id="a0",
                            doc_id="doc_auth",
                            original_index=0,
                            content="AUTH_HEADER c0",
                        ),
                        Chunk(chunk_id="a1", doc_id="doc_auth", original_index=1, content="c1"),
                    ),
                ),
                Document(
                    doc_id="doc_storage",
                    content="STORAGE_HEADER doc",
                    chunks=(
                        Chunk(
                            chunk_id="s0",
                            doc_id="doc_storage",
                            original_index=0,
                            content="STORAGE_HEADER c2",
                        ),
                    ),
                ),
            ),
        ),
        queries=(
            # 2 gold docs; doc_auth lands at rank 1 => Recall@1 = 0.5, Hit@1 = 1.0.
            Query(
                query_id="q0",
                text="query_auth",
                golden_relevance_units=("doc_auth", "doc_storage"),
            ),
        ),
    )

    result, _ = run_stage_v2(
        registry,
        benchmark_slice=doc_slice,
        embedder=_SiblingAwareContextualizedEmbedder(v2_spec),
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert result.relevance_unit == "document"
    assert result.per_query[0].retrieved_relevance_units == ["doc_auth", "doc_storage"]
    assert result.metrics.recall_at_1 == pytest.approx(0.5)
    assert result.metrics.hit_at_1 == pytest.approx(1.0)
    assert result.metrics.ndcg_at_10 == pytest.approx(1.0)


def test_cli_v2_dry_run_decline_and_warm_offline_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    reg_file = tmp_path / "registry.toml"
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.setattr(
        "contextual_retrieval.pipeline.make_tiktoken_counter",
        lambda *_args, **_kwargs: _word_counter,
    )
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    runner = CliRunner()

    dry_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v2",
            "--slice",
            "direct-codebase",
            "--dry-run",
            "--registry",
            str(reg_file),
        ],
    )
    assert dry_resp.exit_code == 0, dry_resp.output
    assert "Stage V2 Dry-Run Estimate" in dry_resp.output
    assert "Projected Total Spend" in dry_resp.output
    assert not (tmp_path / "results" / "v2_direct-codebase.json").exists()

    decline_resp = runner.invoke(
        app,
        ["run", "--stage", "v2", "--slice", "direct-codebase", "--registry", str(reg_file)],
        input="n\n",
    )
    assert decline_resp.exit_code == 1, decline_resp.output
    assert "aborted" in decline_resp.output.lower()

    # Populate cache via fake embedder, then replay offline with tiktoken forbidden.
    run_stage_v2(
        registry,
        embedder=_SiblingAwareContextualizedEmbedder(registry.get_model("fixture-context")),
        token_counter=_word_counter,
        auto_approve=True,
    )

    def _forbid_tiktoken(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("tiktoken should not initialize on a 100%-warm replay")

    monkeypatch.undo()
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setattr(
        "contextual_retrieval.contextualize.tiktoken.get_encoding",
        _forbid_tiktoken,
    )

    output_file = tmp_path / "cli_v2.json"
    warm_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v2",
            "--slice",
            "direct-codebase",
            "--registry",
            str(reg_file),
            "--output",
            str(output_file),
        ],
    )
    assert warm_resp.exit_code == 0, warm_resp.output
    assert output_file.exists()
    parsed = RunResult.model_validate_json(output_file.read_text(encoding="utf-8"))
    assert parsed.stage == "v2"
    assert parsed.actual_run_cost_usd == pytest.approx(0.0)

    bad_ctx = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v2",
            "--context-model",
            "gpt-6-luna",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_ctx.exit_code != 0


def test_default_registry_configures_stage_v2_with_voyage_context_4() -> None:
    registry = load_registry()
    v2 = registry.get_stage("v2")
    assert v2.embedding_model == "voyage-context-4"
    assert v2.context_model is None

    model = registry.get_model(v2.embedding_model)
    assert model.provider == "voyage"
    assert model.model_id == "voyage-context-4"
    assert model.dimensions == 1024
    assert model.contextualized is True
    assert model.cost_per_million_tokens_usd == pytest.approx(0.12)


def test_stage_v2_rejects_non_contextualized_model_before_dry_run(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    with pytest.raises(ValueError, match="contextualized"):
        estimate_stage_v2_cost(registry, model_name="fixture-v0", token_counter=_word_counter)

    runner = CliRunner()
    resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v2",
            "--model",
            "fixture-v0",
            "--dry-run",
            "--registry",
            str(tmp_path / "registry.toml"),
        ],
    )
    assert resp.exit_code != 0

