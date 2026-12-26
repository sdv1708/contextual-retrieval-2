from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import pytrec_eval
from typer.testing import CliRunner

from contextual_retrieval.cli import app
from contextual_retrieval.domain import (
    BenchmarkSlice,
    Chunk,
    ContextGenerationResult,
    ContextualizedEmbeddingBatch,
    Corpus,
    Document,
    EmbeddingBatch,
    InputType,
    Query,
    RunResult,
    StageV1CostEstimate,
    StageV2CostEstimate,
)
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v3a_cost,
    run_stage_v0,
    run_stage_v3a,
)
from contextual_retrieval.registry import LLMModelSpec, ModelSpec, RegistryConfig, load_registry


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


class _SemanticOnlyContextualizedEmbedder:
    """Strong semantic match on Q_SEMANTIC, but completely blind to rare exact symbol Q_LEXICAL."""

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
                    # Low dense cosine vs q_lexical (0.2) so Pure Dense ranks DISTRACTOR_A higher.
                    vecs.append([0.0, 0.2, 0.98, 0.0])
                else:
                    vecs.append([0.0, 0.0, 0.0, 1.0])
            doc_vectors.append(vecs)
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=100)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        self.query_calls += 1
        vectors: list[list[float]] = []
        for q in queries:
            if "conceptual" in q:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0, 0.0])
        return EmbeddingBatch(vectors=vectors, total_tokens=40)


class _FlatFakeEmbedder:
    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.calls = 0

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        self.calls += 1
        vectors: list[list[float]] = []
        for text in texts:
            if input_type == "query":
                vec = [1.0, 0.0, 0.0, 0.0] if "conceptual" in text else [0.0, 1.0, 0.0, 0.0]
                vectors.append(vec)
            elif "SEMANTIC_TARGET" in text:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "DISTRACTOR_A" in text:
                vectors.append([0.0, 1.0, 0.0, 0.0])
            elif "LEXICAL_TARGET" in text:
                vectors.append([0.0, 0.2, 0.98, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return EmbeddingBatch(vectors=vectors, total_tokens=len(texts) * 20)


class _FakeContextGenerator:
    def __init__(self, model_spec: LLMModelSpec) -> None:
        self.model_spec = model_spec

    def generate(
        self,
        document_content: str,
        chunk_content: str,
        *,
        prompt_cache_key: str,
    ) -> ContextGenerationResult:
        return ContextGenerationResult(
            context="Fixture context summary.",
            input_tokens=40,
            cached_input_tokens=0,
            output_tokens=10,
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
embedding_model = "fixture-v0"

[stages.v1]
description = "Fixture V1"
embedding_model = "fixture-v0"
context_model = "fixture-llm"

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

[sparse_encoders."bm25s"]
method = "lucene"
k1 = 1.5
b = 0.75
stopwords = "en"
token_pattern = '(?u)\\b\\w\\w+\\b'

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

[llm_models."fixture-llm"]
provider = "openai"
model_id = "gpt-6-luna"
input_cost_per_million_tokens_usd = 0.10
cached_input_cost_per_million_tokens_usd = 0.01
output_cost_per_million_tokens_usd = 0.50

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
                # No lexical overlap with c_sem -> Pure Dense wins, BM25S returns 0 hits.
                json.dumps(
                    {
                        "query": "conceptual authentication timeout design",
                        "golden_chunk_uuids": [["uuid-sem", 0]],
                    }
                ),
                # Exact symbol match -> Pure BM25S ranks c_lex #1; Pure Dense misses #1.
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


def test_stage_v3a_four_mode_comparison_and_hybrid_fusion_gain(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    run_stage_v0(registry, embedder=_FlatFakeEmbedder(registry.get_model("fixture-v0")))

    embedder = _SemanticOnlyContextualizedEmbedder(registry.get_model("fixture-v2"))
    result, out_path = run_stage_v3a(
        registry,
        contextualized_embedder=embedder,
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert out_path.exists()
    assert RunResult.model_validate_json(out_path.read_text(encoding="utf-8")) == result
    assert result.stage == "v3a"
    assert result.dense_stage == "v2"
    assert result.sparse_encoder == "bm25s"
    assert result.retrieval_mode == "rrf"
    assert result.fusion_config is not None
    assert result.fusion_config.strategy == "rrf"
    assert result.candidate_pool_size == 10
    assert result.mode_comparisons is not None
    assert [m.mode for m in result.mode_comparisons] == ["dense", "bm25s", "rrf", "linear"]

    by_mode = {m.mode: m for m in result.mode_comparisons}
    assert all(m.candidate_pool_size == 10 for m in result.mode_comparisons)
    assert all(m.index_memory_mb > 0.0 for m in result.mode_comparisons)
    assert by_mode["dense"].lift_vs_dense is None
    assert by_mode["rrf"].lift_vs_dense is not None
    assert by_mode["linear"].lift_vs_dense is not None

    # Pure Dense gets rank 1 on q0 and rank 2 on q1; Pure BM25S misses q0 and hits #1 on q1.
    assert by_mode["dense"].metrics.hit_at_1 == pytest.approx(0.5)
    assert by_mode["bm25s"].metrics.hit_at_1 == pytest.approx(0.5)
    assert by_mode["bm25s"].metrics.recall_at_10 == pytest.approx(0.5)
    # Hybrid RRF recovers rank 1 on both queries (or strictly outperforms both standalone modes).
    assert by_mode["rrf"].metrics.ndcg_at_10 > by_mode["dense"].metrics.ndcg_at_10
    assert by_mode["rrf"].metrics.ndcg_at_10 > by_mode["bm25s"].metrics.ndcg_at_10
    assert result.metrics == by_mode["rrf"].metrics
    assert result.lift_vs_baseline is not None

    # Selecting Weighted Linear Fusion via configuration/parameter updates top-level result cleanly.
    lin_result, lin_path = run_stage_v3a(
        registry,
        fusion_strategy="linear",
        dense_weight=0.4,
        sparse_weight=0.6,
        contextualized_embedder=embedder,
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert lin_path != out_path
    assert lin_result.retrieval_mode == "linear"
    assert lin_result.fusion_config is not None
    assert lin_result.fusion_config.strategy == "linear"
    assert lin_result.metrics.ndcg_at_10 == pytest.approx(1.0)
    assert lin_result.actual_run_cost_usd == pytest.approx(0.0)


def test_stage_v3a_supports_prior_dense_stages_v0_v1_v2_and_cost_guard(tmp_path: Path) -> None:
    registry = _fixture_registry_and_files(tmp_path)

    # Guard blocks cold v2 dense stage when declined.
    cold_v2 = _SemanticOnlyContextualizedEmbedder(registry.get_model("fixture-v2"))
    seen_est: list[StageV2CostEstimate] = []

    def _reject(est: StageV1CostEstimate | StageV2CostEstimate) -> bool:
        if isinstance(est, StageV2CostEstimate):
            seen_est.append(est)
        return False

    with pytest.raises(IngestionAbortedError):
        run_stage_v3a(
            registry,
            dense_stage="v2",
            contextualized_embedder=cold_v2,
            token_counter=_word_counter,
            confirm_fn=_reject,
        )
    assert len(seen_est) == 1
    assert cold_v2.doc_calls == 0

    # V0 dense stage works with zero V1/V2 dry-run estimate.
    assert estimate_stage_v3a_cost(registry, dense_stage="v0") is None
    v0_res, _ = run_stage_v3a(
        registry,
        dense_stage="v0",
        embedder=_FlatFakeEmbedder(registry.get_model("fixture-v0")),
        auto_approve=True,
    )
    assert v0_res.dense_stage == "v0"
    assert v0_res.embedding_model == "voyage-4"

    # V1 dense stage works with LLM context generator + flat embedder.
    v1_res, _ = run_stage_v3a(
        registry,
        dense_stage="v1",
        embedder=_FlatFakeEmbedder(registry.get_model("fixture-v0")),
        context_generator=_FakeContextGenerator(registry.get_llm_model("fixture-llm")),
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert v1_res.dense_stage == "v1"
    assert v1_res.context_model == "gpt-6-luna"
    assert v1_res.context_stats is not None


def test_stage_v3a_document_slice_maxp_dedup_recall1_hit1_pytrec_eval_parity(
    tmp_path: Path,
) -> None:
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
                            content="SEMANTIC_TARGET pony actor capability",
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
            # 2 gold docs -> rank-1 hit yields Recall@1 = 0.5 and Hit@1 = 1.0 (distinct!).
            Query(
                query_id="0",
                text="conceptual pony capability",
                golden_relevance_units=("Pony/a.txt", "Pony/b.txt"),
            ),
            Query(
                query_id="1",
                text="iso_consume_recover_token usage",
                golden_relevance_units=("Pony/b.txt",),
            ),
        ),
    )

    result, _ = run_stage_v3a(
        registry,
        benchmark_slice=doc_slice,
        contextualized_embedder=_SemanticOnlyContextualizedEmbedder(registry.get_model("fixture-v2")),
        token_counter=_word_counter,
        auto_approve=True,
    )

    assert result.relevance_unit == "document"
    assert result.mode_comparisons is not None
    # Verify every single mode's metrics match official pytrec_eval to floating-point precision.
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

    # Confirm Recall@1 and Hit@1 diverge on multi-gold document query 0 for RRF.
    rrf_eval = next(m for m in result.mode_comparisons if m.mode == "rrf")
    assert rrf_eval.per_query[0].recall_at_1 == pytest.approx(0.5)
    assert rrf_eval.per_query[0].hit_at_1 == pytest.approx(1.0)


def test_cli_stage_v3a_single_command_comparison_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _fixture_registry_and_files(tmp_path)
    reg_file = tmp_path / "registry.toml"

    # Warm v2 cache using fake embedder, then run CLI offline with no API key.
    run_stage_v3a(
        registry,
        contextualized_embedder=_SemanticOnlyContextualizedEmbedder(registry.get_model("fixture-v2")),
        token_counter=_word_counter,
        auto_approve=True,
    )
    monkeypatch.setattr("contextual_retrieval.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setenv("COLUMNS", "160")

    runner = CliRunner()
    out_file = tmp_path / "cli_v3a.json"
    resp = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3a",
            "--slice",
            "direct-codebase",
            "--fusion",
            "linear",
            "--dense-weight",
            "0.4",
            "--sparse-weight",
            "0.6",
            "--registry",
            str(reg_file),
            "--output",
            str(out_file),
        ],
    )
    assert resp.exit_code == 0, resp.output
    assert "Pure Dense (v2)" in resp.output
    assert "Pure BM25S" in resp.output
    assert "Hybrid RRF" in resp.output
    assert "Hybrid Linear" in resp.output
    assert out_file.exists()

    parsed = RunResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.retrieval_mode == "linear"
    assert parsed.mode_comparisons is not None
    assert len(parsed.mode_comparisons) == 4

    # Invalid --fusion or hybrid flags on --stage v0 fail cleanly.
    bad_fusion = runner.invoke(
        app,
        ["run", "--stage", "v3a", "--fusion", "invalid", "--registry", str(reg_file)],
    )
    assert bad_fusion.exit_code != 0

    bad_stage_flag = runner.invoke(
        app,
        ["run", "--stage", "v0", "--fusion", "rrf", "--registry", str(reg_file)],
    )
    assert bad_stage_flag.exit_code != 0

    # Upfront validation catches --context-model on dense_stage!=v1, bad --rrf-k on dry-run,
    # and --candidate-pool-size < top_k before execution.
    bad_ctx_v2 = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3a",
            "--context-model",
            "fixture-llm",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_ctx_v2.exit_code != 0

    bad_rrf_dry = runner.invoke(
        app,
        ["run", "--stage", "v3a", "--rrf-k", "0", "--dry-run", "--registry", str(reg_file)],
    )
    assert bad_rrf_dry.exit_code != 0

    bad_pool = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v3a",
            "--candidate-pool-size",
            "5",
            "--registry",
            str(reg_file),
        ],
    )
    assert bad_pool.exit_code != 0


def test_stage_v3a_reads_fusion_strategy_directly_from_toml_config(tmp_path: Path) -> None:
    _fixture_registry_and_files(tmp_path)
    reg_file = tmp_path / "registry.toml"
    reg_file.write_text(
        reg_file.read_text(encoding="utf-8").replace(
            'fusion_strategy = "rrf"',
            'fusion_strategy = "linear"',
        ),
        encoding="utf-8",
    )
    linear_registry = load_registry(reg_file)
    result, _ = run_stage_v3a(
        linear_registry,
        contextualized_embedder=_SemanticOnlyContextualizedEmbedder(
            linear_registry.get_model("fixture-v2")
        ),
        token_counter=_word_counter,
        auto_approve=True,
    )
    assert result.retrieval_mode == "linear"
    assert result.fusion_config is not None
    assert result.fusion_config.strategy == "linear"


def test_default_registry_configures_stage_v3a_and_bm25s() -> None:
    registry = load_registry()
    v3a = registry.get_stage("v3a")
    assert v3a.dense_stage == "v2"
    assert v3a.sparse_encoder == "bm25s"
    assert v3a.fusion_strategy == "rrf"
    assert v3a.rrf_k == 60
    assert v3a.dense_weight == pytest.approx(0.7)
    assert v3a.sparse_weight == pytest.approx(0.3)
    assert v3a.candidate_pool_size == 50

    bm25_spec = registry.get_sparse_encoder("bm25s")
    assert bm25_spec.method == "lucene"
    assert bm25_spec.k1 == pytest.approx(1.5)
    assert bm25_spec.b == pytest.approx(0.75)
