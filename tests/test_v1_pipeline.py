from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.cli import app
from contextual_retrieval.contextualize import (
    CHUNK_CONTEXTS_NAMESPACE,
    ChunkContextPair,
    assemble_contextualized_chunk,
    context_cache_payload,
)
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    ContextGenerationResult,
    Corpus,
    Document,
    EmbeddingBatch,
    InputType,
    Query,
    RunResult,
    StageV1CostEstimate,
)
from contextual_retrieval.embeddings import (
    DENSE_EMBEDDINGS_NAMESPACE,
    CachedDenseVector,
    dense_embedding_cache_payload,
    tokens_to_usd,
)
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v1_cost,
    run_stage_v0,
    run_stage_v1,
)
from contextual_retrieval.registry import LLMModelSpec, ModelSpec, RegistryConfig, load_registry


def _word_counter(text: str) -> int:
    return len(text.split())


class AmbiguityResolvingEmbedder:
    """Raw chunks are ambiguous; contextualized chunks become orthogonal to their queries."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.calls: list[tuple[list[str], InputType]] = []

    def _vector_for(self, text: str) -> list[float]:
        if "CTX_AUTH" in text:
            if "def handle" in text or "c0" in text:
                return [1.0, 0.0, 0.0, 0.0]
            return [0.6, 0.0, 0.0, 0.8]
        if text == "query_auth":
            return [1.0, 0.0, 0.0, 0.0]
        if "CTX_BILLING" in text or text == "query_billing":
            return [0.0, 1.0, 0.0, 0.0]
        if "CTX_STORAGE" in text or text == "query_storage":
            return [0.0, 0.0, 1.0, 0.0]
        # Raw uncontextualized chunks collapse to a neutral vector orthogonal to all queries.
        return [0.0, 0.0, 0.0, 1.0]

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        batch = list(texts)
        self.calls.append((batch, input_type))
        vectors = [self._vector_for(text) for text in batch]
        return EmbeddingBatch(vectors=vectors, total_tokens=len(batch) * 100)


class DisambiguatingContextGenerator:
    def __init__(self, model_spec: LLMModelSpec) -> None:
        self.model_spec = model_spec
        self.calls: list[tuple[str, str, str]] = []
        self._seen_keys: set[str] = set()

    def generate(
        self,
        doc_content: str,
        chunk_content: str,
        *,
        prompt_cache_key: str,
    ) -> ContextGenerationResult:
        is_warm = prompt_cache_key in self._seen_keys
        self._seen_keys.add(prompt_cache_key)
        self.calls.append((doc_content, chunk_content, prompt_cache_key))

        tag = "CTX_AUTH" if "AUTH_DOC" in doc_content else "CTX_BILLING"
        if "STORAGE_DOC" in doc_content:
            tag = "CTX_STORAGE"
        return ContextGenerationResult(
            context=f"{tag}: situates {chunk_content}",
            input_tokens=1200,
            cached_input_tokens=1024 if is_warm else 0,
            output_tokens=40,
        )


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

[stages.v1]
description = "Fixture V1"
embedding_model = "fixture-embed"
context_model = "fixture-llm"

[models."fixture-embed"]
provider = "voyage"
model_id = "fixture-embed-v1"
dimensions = 4
cost_per_million_tokens_usd = 0.06
max_batch_size = 8

[llm_models."fixture-llm"]
provider = "openai"
model_id = "gpt-6-luna"
input_cost_per_million_tokens_usd = 0.10
cached_input_cost_per_million_tokens_usd = 0.01
output_cost_per_million_tokens_usd = 0.50
max_output_tokens = 256
expected_output_tokens = 75
reasoning_effort = "none"
prompt_cache_min_tokens = 1024
prompt_cache_granularity_tokens = 128
max_concurrency = 2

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
                    "content": "AUTH_DOC full authentication service implementation",
                    "chunks": [
                        {
                            "chunk_id": "auth_0",
                            "original_index": 0,
                            "content": "def handle(req): return check(req)",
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
                    "content": "BILLING_DOC invoice settlement engine",
                    "chunks": [
                        {
                            "chunk_id": "billing_0",
                            "original_index": 0,
                            "content": "def settle(inv): return charge(inv)",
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


def test_stage_v1_confirmation_guard_blocks_paid_calls_when_declined(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embedder = AmbiguityResolvingEmbedder(registry.get_model("fixture-embed"))
    ctx_gen = DisambiguatingContextGenerator(registry.get_llm_model("fixture-llm"))

    seen_estimates: list[float] = []

    def reject(est: StageV1CostEstimate) -> bool:
        seen_estimates.append(est.projected_total_cost_usd)
        return False

    with pytest.raises(IngestionAbortedError):
        run_stage_v1(
            registry,
            embedder=embedder,
            context_generator=ctx_gen,
            token_counter=_word_counter,
            confirm_fn=reject,
        )

    assert len(seen_estimates) == 1
    assert seen_estimates[0] > 0.0
    assert len(ctx_gen.calls) == 0
    assert len(embedder.calls) == 0


def test_stage_v1_end_to_end_lift_vs_v0_and_zero_cost_warm_replay(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embed_spec = registry.get_model("fixture-embed")
    llm_spec = registry.get_llm_model("fixture-llm")

    # Run Stage V0 baseline first so results/v0_direct-codebase.json exists for lift comparison.
    v0_result, _ = run_stage_v0(registry, embedder=AmbiguityResolvingEmbedder(embed_spec))

    # Dry-run estimate sees cached queries from V0 and 3 uncached LLM context pairs.
    estimate = estimate_stage_v1_cost(registry, token_counter=_word_counter)
    assert estimate.llm_cache_hits == 0
    assert estimate.llm_cache_misses == 3
    assert estimate.embedding_cache_hits == 2  # queries already cached by V0
    assert estimate.embedding_cache_misses == 3
    assert estimate.projected_total_cost_usd > 0.0
    assert estimate.has_paid_work is True

    # Run Stage V1 cold with auto_approve=True.
    v1_embedder = AmbiguityResolvingEmbedder(embed_spec)
    v1_ctx_gen = DisambiguatingContextGenerator(llm_spec)
    v1_result, v1_path = run_stage_v1(
        registry,
        embedder=v1_embedder,
        context_generator=v1_ctx_gen,
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert v1_path.exists()
    assert RunResult.model_validate_json(v1_path.read_text(encoding="utf-8")) == v1_result
    assert v1_result.stage == "v1"
    assert v1_result.context_model == "gpt-6-luna"
    assert v1_result.context_stats is not None
    assert v1_result.context_stats.external_calls == 3
    assert v1_result.context_stats.prompt_cache_hit_calls == 1
    assert v1_result.context_stats.cached_input_tokens == 1024
    assert v1_result.ingestion is not None
    assert v1_result.ingestion.total_latency_s >= 0.0
    assert v1_result.ingestion.estimated_cost_usd > 0.0
    assert v1_result.ingestion.actual_run_cost_usd == pytest.approx(
        v1_result.ingestion.estimated_cost_usd
    )
    assert v1_result.lift_vs_baseline is not None
    assert v1_result.lift_vs_baseline.baseline_stage == "v0"
    assert v1_result.lift_vs_baseline.ndcg_at_10_delta == pytest.approx(
        v1_result.metrics.ndcg_at_10 - v0_result.metrics.ndcg_at_10
    )
    assert v1_result.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert v1_result.lift_vs_baseline.ndcg_at_10_delta > 0.0

    # Warm replay requires zero confirmation, zero LLM calls, zero embedding calls, and $0 cost.
    confirm_called = False

    def should_not_prompt(_: object) -> bool:
        nonlocal confirm_called
        confirm_called = True
        return False

    warm_embedder = AmbiguityResolvingEmbedder(embed_spec)
    warm_ctx_gen = DisambiguatingContextGenerator(llm_spec)
    warm_result, _ = run_stage_v1(
        registry,
        embedder=warm_embedder,
        context_generator=warm_ctx_gen,
        token_counter=_word_counter,
        auto_approve=False,
        confirm_fn=should_not_prompt,
    )

    assert confirm_called is False
    assert len(warm_ctx_gen.calls) == 0
    assert len(warm_embedder.calls) == 0
    assert warm_result.actual_run_cost_usd == pytest.approx(0.0)
    assert warm_result.estimated_api_cost_usd == pytest.approx(v1_result.estimated_api_cost_usd)
    assert warm_result.metrics == v1_result.metrics
    assert warm_result.context_stats is not None
    assert warm_result.context_stats.cache_hits == 3
    assert warm_result.context_stats.external_calls == 0


def test_stage_v1_supports_document_level_slice_with_parent_dedup(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embed_spec = registry.get_model("fixture-embed")
    llm_spec = registry.get_llm_model("fixture-llm")

    doc_slice = BenchmarkSlice(
        slice_id="reasoning",
        name="Fixture Reasoning",
        relevance_unit="document",
        corpus=Corpus(
            slice_id="reasoning",
            documents=(
                Document(
                    doc_id="doc_auth",
                    content="AUTH_DOC content",
                    chunks=(
                        Chunk(chunk_id="a0", doc_id="doc_auth", original_index=0, content="c0"),
                        Chunk(chunk_id="a1", doc_id="doc_auth", original_index=1, content="c1"),
                    ),
                ),
                Document(
                    doc_id="doc_storage",
                    content="STORAGE_DOC content",
                    chunks=(
                        Chunk(chunk_id="s0", doc_id="doc_storage", original_index=0, content="c2"),
                    ),
                ),
            ),
        ),
        queries=(
            Query(query_id="q0", text="query_auth", golden_relevance_units=("doc_auth",)),
            Query(query_id="q1", text="query_storage", golden_relevance_units=("doc_storage",)),
        ),
    )

    result, _ = run_stage_v1(
        registry,
        benchmark_slice=doc_slice,
        embedder=AmbiguityResolvingEmbedder(embed_spec),
        context_generator=DisambiguatingContextGenerator(llm_spec),
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert result.relevance_unit == "document"
    assert result.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert result.per_query[0].retrieved_relevance_units == ["doc_auth", "doc_storage"]


def test_cli_v1_dry_run_decline_and_warm_offline_replay(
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
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    runner = CliRunner()

    # 1. Dry-run prints projected cost and exits 0 without touching external APIs.
    dry_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v1",
            "--slice",
            "direct-codebase",
            "--dry-run",
            "--registry",
            str(reg_file),
        ],
    )
    assert dry_resp.exit_code == 0, dry_resp.output
    assert "Dry-Run Estimate" in dry_resp.output
    assert "Projected Total Spend" in dry_resp.output
    assert not (tmp_path / "results" / "v1_direct-codebase.json").exists()

    # 2. Declining interactive confirmation aborts cleanly with exit code 1.
    decline_resp = runner.invoke(
        app,
        ["run", "--stage", "v1", "--slice", "direct-codebase", "--registry", str(reg_file)],
        input="n\n",
    )
    assert decline_resp.exit_code == 1, decline_resp.output
    assert "aborted" in decline_resp.output.lower()

    # 3. Populate cache via test adapters, then run CLI warm replay completely offline without
    #    keys or monkeypatching tiktoken (proves lazy tiktoken never loads on warm replay).
    run_stage_v1(
        registry,
        embedder=AmbiguityResolvingEmbedder(registry.get_model("fixture-embed")),
        context_generator=DisambiguatingContextGenerator(registry.get_llm_model("fixture-llm")),
        token_counter=_word_counter,
        auto_approve=True,
    )

    def _forbid_tiktoken(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("tiktoken should not be initialized on a 100%-warm replay")

    monkeypatch.undo()
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setattr(
        "contextual_retrieval.contextualize.tiktoken.get_encoding",
        _forbid_tiktoken,
    )

    output_file = tmp_path / "cli_v1.json"
    warm_resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v1",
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
    assert parsed.stage == "v1"
    assert parsed.actual_run_cost_usd == pytest.approx(0.0)

    # 4. --context-model on --stage v0 is rejected cleanly.
    bad_opt = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v0",
            "--context-model",
            "fixture-llm",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_opt.exit_code != 0


def test_estimate_stage_v1_cost_exact_embedding_math_with_partial_cache(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    embed_spec = registry.get_model("fixture-embed")
    llm_spec = registry.get_llm_model("fixture-llm")
    cache_path = registry.resolve_path(registry.paths.cache_dir) / "artifact_cache.sqlite3"

    auth_doc = "AUTH_DOC full authentication service implementation"
    c0 = "def handle(req): return check(req)"
    c1 = "def refresh(tok): return issue(tok)"
    c2 = "def settle(inv): return charge(inv)"

    # Cache 2 contexts (c0 also has cached Dense Vector; c1 does not) + 1 cached query.
    ctx0 = "auth handler context"
    ctx1 = "auth refresh context"
    with ArtifactCache(cache_path) as cache:
        for chunk, ctx in [(c0, ctx0), (c1, ctx1)]:
            cache.put(
                CHUNK_CONTEXTS_NAMESPACE,
                context_cache_payload(llm_spec, ChunkContextPair(auth_doc, chunk)),
                ContextGenerationResult(
                    context=ctx,
                    input_tokens=100,
                    cached_input_tokens=0,
                    output_tokens=10,
                ).model_dump(),
            )
        cache.put(
            DENSE_EMBEDDINGS_NAMESPACE,
            dense_embedding_cache_payload(
                embed_spec,
                assemble_contextualized_chunk(ctx0, c0),
                "document",
            ),
            CachedDenseVector(vector=[1.0, 0.0, 0.0, 0.0], tokens=10).model_dump(),
        )
        cache.put(
            DENSE_EMBEDDINGS_NAMESPACE,
            dense_embedding_cache_payload(embed_spec, "query_auth", "query"),
            CachedDenseVector(vector=[1.0, 0.0, 0.0, 0.0], tokens=5).model_dump(),
        )

    est = estimate_stage_v1_cost(registry, token_counter=_word_counter)
    expected_embed_tokens = (
        _word_counter(assemble_contextualized_chunk(ctx1, c1))
        + (_word_counter(c2) + llm_spec.expected_output_tokens)
        + _word_counter("query_billing")
    )
    assert est.llm_cache_hits == 2
    assert est.llm_cache_misses == 1
    assert est.embedding_cache_hits == 2  # c0 + query_auth
    assert est.embedding_cache_misses == 3  # c1 + c2 + query_billing
    assert est.embedding_uncached_tokens == expected_embed_tokens
    assert est.projected_embedding_cost_usd == pytest.approx(
        tokens_to_usd(expected_embed_tokens, embed_spec.cost_per_million_tokens_usd)
    )
    assert est.projected_total_cost_usd == pytest.approx(
        est.projected_llm_cost_usd + est.projected_embedding_cost_usd
    )


def test_stage_v1_skips_lift_when_baseline_embedding_model_differs(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    run_stage_v0(registry, embedder=AmbiguityResolvingEmbedder(registry.get_model("fixture-embed")))

    alt_embed_spec = ModelSpec(
        provider="voyage",
        model_id="other-embed-v2",
        dimensions=4,
        cost_per_million_tokens_usd=0.06,
        max_batch_size=8,
    )
    result, _ = run_stage_v1(
        registry,
        embedder=AmbiguityResolvingEmbedder(alt_embed_spec),
        context_generator=DisambiguatingContextGenerator(registry.get_llm_model("fixture-llm")),
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert result.lift_vs_baseline is None


def test_default_registry_configures_stage_v1_with_gpt_6_luna() -> None:
    registry = load_registry()
    v1 = registry.get_stage("v1")
    assert v1.embedding_model == "voyage-4"
    assert v1.context_model == "gpt-6-luna"

    llm = registry.get_llm_model(v1.context_model)
    assert llm.provider == "openai"
    assert llm.model_id == "gpt-6-luna"
    assert llm.input_cost_per_million_tokens_usd == pytest.approx(0.10)
    assert llm.cached_input_cost_per_million_tokens_usd == pytest.approx(0.01)
    assert llm.output_cost_per_million_tokens_usd == pytest.approx(0.50)
    assert llm.reasoning_effort == "none"
