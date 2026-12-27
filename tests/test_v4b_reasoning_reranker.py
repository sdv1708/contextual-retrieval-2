from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openai
import pytest
import pytrec_eval
from typer.testing import CliRunner

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.cli import app
from contextual_retrieval.domain import (
    BenchmarkSlice,
    CandidateRationale,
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
from contextual_retrieval.pipeline import (
    IngestionAbortedError,
    estimate_stage_v4b_cost,
    run_stage_v4b,
    validate_v4b_options,
)
from contextual_retrieval.registry import (
    ModelSpec,
    RerankerSpec,
    SparseEncoderSpec,
    load_registry,
)
from contextual_retrieval.reranker import (
    RERANK_NAMESPACE,
    CachedReranker,
    ListwiseRerankOutput,
    OpenAIReasoningReranker,
    RankedCandidateItem,
    create_reranker,
    estimate_rerank_request_tokens,
    parse_listwise_rerank_output,
    rerank_cache_payload,
)


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


@dataclass
class _FakeUsage:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0

    @property
    def prompt_tokens_details(self) -> Any:
        return SimpleNamespace(cached_tokens=self.cached_tokens)


class _FakeOpenAIParseClient:
    """Fake OpenAI client mimicking `client.chat.completions.parse`."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs: Any) -> Any:
        with self._lock:
            self.calls.append(kwargs)
        return self._handler(kwargs)


def _make_parsed_completion(
    *,
    parsed: ListwiseRerankOutput | None = None,
    content: str | None = None,
    refusal: str | None = None,
    prompt_tokens: int = 500,
    completion_tokens: int = 120,
    cached_tokens: int = 0,
    empty_choices: bool = False,
) -> Any:
    usage = _FakeUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )
    if empty_choices:
        return SimpleNamespace(choices=[], usage=usage)
    msg = SimpleNamespace(parsed=parsed, content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _gpt52_spec(*, max_concurrency: int = 1, reasoning_effort: str | None = "low") -> RerankerSpec:
    return RerankerSpec(
        provider="openai",
        model_id="gpt-5.2",
        input_cost_per_million_tokens_usd=1.75,
        cached_input_cost_per_million_tokens_usd=0.175,
        output_cost_per_million_tokens_usd=14.0,
        max_documents=100,
        max_tokens_per_request=350_000,
        max_output_tokens=8192,
        max_ranked_candidates=20,
        expected_output_tokens_per_candidate=28,
        expected_reasoning_tokens=400,
        reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        max_concurrency=max_concurrency,
        max_retries=2,
    )


class _FakeContextualizedEmbedder:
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
                    vecs.append([0.55, 0.83, 0.0, 0.0])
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
        self.calls = 0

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


class _CountingFakeReasoningReranker:
    """Offline reasoning reranker conforming to the V4a Reranker protocol with traces."""

    def __init__(self, model_spec: RerankerSpec, *, latency_ms: float = 25.0) -> None:
        self._spec = model_spec
        self._latency_ms = latency_ms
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
        scored: list[tuple[Chunk, float, str]] = []
        in_tok = _word_counter(query.text) + sum(_word_counter(c.content) for c in candidates)
        for chunk in candidates:
            if "GOLDEN_EVIDENCE" in chunk.content:
                scored.append((chunk, 0.96, "Directly proves the capability requirement."))
            elif "SECONDARY_GOLD" in chunk.content:
                scored.append((chunk, 0.87, "Supplies the supporting rule needed for the proof."))
            elif "NEAR_MISS" in chunk.content:
                scored.append((chunk, 0.42, "Shares keywords but does not solve the constraint."))
            else:
                scored.append((chunk, 0.11, "Unrelated background context."))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        if top_k is not None:
            scored = scored[:top_k]
        out_tok = 60 + 20 * min(len(candidates), self._spec.max_ranked_candidates)
        return RerankResponse(
            hits=tuple(
                RetrievedChunk(chunk_id=c.chunk_id, doc_id=c.doc_id, score=s) for c, s, _ in scored
            ),
            chunks=tuple(c for c, _, _ in scored),
            total_tokens=in_tok + out_tok,
            latency_ms=self._latency_ms,
            input_tokens=in_tok,
            cached_input_tokens=0,
            output_tokens=out_tok,
            reasoning_summary=f"Query '{query.query_id}' requires core capability proofs.",
            rationales=tuple(
                CandidateRationale(chunk_id=c.chunk_id, doc_id=c.doc_id, score=s, rationale=r)
                for c, s, r in scored
            ),
            fallback_used=False,
        )


def _write_v4b_test_registry(tmp_path: Path, *, top_k: int = 10) -> Path:
    cfg = tmp_path / "registry.toml"
    cfg.write_text(
        f"""
[paths]
raw_data_dir = "raw"
cache_dir = "cache"
qdrant_dir = "qdrant"
results_dir = "results"

[defaults]
stage = "v4b"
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

[stages.v4b]
description = "V4b reasoning reranker"
default_slice = "reasoning"
dense_stage = "v2"
sparse_encoder = "splade-pp"
fusion_strategy = "rrf"
rrf_k = 60
dense_weight = 0.7
sparse_weight = 0.3
candidate_pool_size = 20
reranker_model = "gpt-5.2"
rerank_pool_depths = [10, 20]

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

[rerankers."gpt-5.2"]
provider = "openai"
model_id = "gpt-5.2"
input_cost_per_million_tokens_usd = 1.75
cached_input_cost_per_million_tokens_usd = 0.175
output_cost_per_million_tokens_usd = 14.00
max_documents = 100
max_tokens_per_request = 350000
max_tokens_per_pair = 32000
max_query_tokens = 8000
max_output_tokens = 8192
max_ranked_candidates = 20
expected_output_tokens_per_candidate = 28
expected_reasoning_tokens = 400
reasoning_effort = "low"
max_concurrency = 4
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
corpus_file = "docs.parquet"
queries_file = "queries.parquet"
chunk_size = 1600
chunk_overlap = 200
candidate_pool_size = 20
""".strip(),
        encoding="utf-8",
    )
    return cfg


def _make_reasoning_document_slice() -> BenchmarkSlice:
    docs: list[Document] = []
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

    docs.append(
        Document(
            doc_id="gold_a",
            content="gold_a",
            chunks=(
                Chunk(
                    chunk_id="gold_a::0",
                    doc_id="gold_a",
                    original_index=0,
                    content="MID_FIRST_STAGE intro overview",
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
                    content="MID_FIRST_STAGE NEAR_MISS appendix",
                ),
            ),
        )
    )
    docs.append(
        Document(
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
    )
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


def test_parse_listwise_structured_output_ties_clamping_and_tail_order() -> None:
    # Candidate 3 and 1 have equal score 0.90; explicit listwise order [3, 1] must win over ID sort.
    # Candidate 0 and 99 are out of range; duplicate 3 is ignored; 1.4 clamps to 1.0.
    output = ListwiseRerankOutput(
        reasoning_summary="  Needs capability proofs. ",
        rankings=[
            RankedCandidateItem(index=0, score=0.99, rationale="invalid low"),
            RankedCandidateItem(index=99, score=0.99, rationale="invalid high"),
            RankedCandidateItem(index=3, score=0.90, rationale="Best proof"),
            RankedCandidateItem(index=1, score=0.90, rationale="Second proof"),
            RankedCandidateItem(index=3, score=0.10, rationale="Duplicate ignored"),
            RankedCandidateItem(index=5, score=1.4, rationale="Clamped top"),
        ],
    )

    parsed = parse_listwise_rerank_output(output, candidate_count=6)

    assert not parsed.fallback_used
    assert parsed.reasoning_summary == "Needs capability proofs."
    # Ranked order by score then list position: idx 4 (index 5, score 1.0) > idx 2 (index 3) > idx 0
    assert parsed.scores[4] == pytest.approx(1.0)
    assert parsed.scores[2] > parsed.scores[0]
    assert parsed.rationales[2] == "Best proof"
    assert parsed.rationales[0] == "Second proof"
    # Unmentioned indices (1, 3, 5) sit strictly below ranked items in original first-stage order.
    assert parsed.scores[0] > parsed.scores[1] > parsed.scores[3] > parsed.scores[5] > 0.0
    assert parsed.rationales[1] == ""

    # Markdown-fenced JSON parses identically.
    fenced = f"```json\n{output.model_dump_json()}\n```"
    parsed_fenced = parse_listwise_rerank_output(fenced, candidate_count=6)
    assert not parsed_fenced.fallback_used
    assert parsed_fenced.scores == pytest.approx(parsed.scores)


def test_openai_reasoning_reranker_structured_response_and_protocol() -> None:
    spec = _gpt52_spec()
    structured = ListwiseRerankOutput(
        reasoning_summary="Query needs reference capability rules.",
        rankings=[
            RankedCandidateItem(index=3, score=0.95, rationale="Defines iso and val capabilities."),
            RankedCandidateItem(index=1, score=0.95, rationale="Explains sendability rules."),
        ],
    )
    client = _FakeOpenAIParseClient(
        lambda _kw: _make_parsed_completion(
            parsed=structured,
            prompt_tokens=1200,
            completion_tokens=180,
            cached_tokens=200,
        )
    )
    reranker = OpenAIReasoningReranker(spec, client=client)
    assert create_reranker(spec).model_spec == spec

    query = Query(query_id="q0", text="how does iso work?", golden_relevance_units=("c3",))
    candidates = [
        Chunk(chunk_id="c1", doc_id="d1", original_index=0, content="chunk one"),
        Chunk(chunk_id="c2", doc_id="d2", original_index=0, content="chunk two"),
        Chunk(chunk_id="c3", doc_id="d3", original_index=0, content="chunk three"),
        Chunk(chunk_id="c3", doc_id="d3", original_index=0, content="chunk three"),
    ]

    resp = reranker.rerank(query, candidates, top_k=2)

    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "gpt-5.2"
    assert client.calls[0]["response_format"] is ListwiseRerankOutput
    assert client.calls[0]["reasoning_effort"] == "low"
    # Even though c1 < c3 lexicographically and both scored 0.95, LLM ranked [3] ahead of [1].
    assert [h.chunk_id for h in resp.hits] == ["c3", "c1"]
    assert [c.chunk_id for c in resp.chunks] == ["c3", "c1"]
    assert [r.chunk_id for r in resp.rationales] == ["c3", "c1"]
    assert resp.rationales[0].rationale == "Defines iso and val capabilities."
    assert resp.reasoning_summary == "Query needs reference capability rules."
    assert resp.input_tokens == 1200
    assert resp.cached_input_tokens == 200
    assert resp.output_tokens == 180
    assert resp.total_tokens == 1380
    assert not resp.fallback_used

    empty = reranker.rerank(query, [])
    assert empty.hits == ()
    assert len(client.calls) == 1

    small_spec = spec.model_copy(update={"max_documents": 2})
    with pytest.raises(ValueError, match="max_documents"):
        OpenAIReasoningReranker(small_spec, client=client).rerank(query, candidates)


@pytest.mark.parametrize(
    "case",
    ["refusal", "empty_choices", "malformed_json", "zero_valid_indices", "length_error"],
)
def test_openai_reasoning_reranker_malformed_response_fallback(case: str) -> None:
    spec = _gpt52_spec()
    query = Query(query_id="q0", text="solve pony problem", golden_relevance_units=("c0",))
    candidates = [
        Chunk(chunk_id="c_z", doc_id="d0", original_index=0, content="first stage #1"),
        Chunk(chunk_id="c_a", doc_id="d1", original_index=0, content="first stage #2"),
        Chunk(chunk_id="c_m", doc_id="d2", original_index=0, content="first stage #3"),
    ]

    def _handler(_kw: dict[str, Any]) -> Any:
        if case == "refusal":
            return _make_parsed_completion(
                refusal="Cannot comply",
                prompt_tokens=400,
                completion_tokens=20,
            )
        if case == "empty_choices":
            return _make_parsed_completion(
                empty_choices=True,
                prompt_tokens=300,
                completion_tokens=0,
            )
        if case == "malformed_json":
            return _make_parsed_completion(
                content='{"reasoning_summary": "truncated',
                prompt_tokens=450,
                completion_tokens=90,
            )
        if case == "zero_valid_indices":
            bad = ListwiseRerankOutput(
                reasoning_summary="Bad indices",
                rankings=[RankedCandidateItem(index=99, score=0.9, rationale="hallucinated")],
            )
            return _make_parsed_completion(parsed=bad, prompt_tokens=420, completion_tokens=50)
        fake_completion = _make_parsed_completion(prompt_tokens=500, completion_tokens=8192)
        raise openai.LengthFinishReasonError(completion=fake_completion)

    reranker = OpenAIReasoningReranker(spec, client=_FakeOpenAIParseClient(_handler))
    resp = reranker.rerank(query, candidates)

    assert resp.fallback_used is True
    # Exact first-stage order preserved despite unsorted chunk_ids (c_z, c_a, c_m).
    assert [h.chunk_id for h in resp.hits] == ["c_z", "c_a", "c_m"]
    assert resp.hits[0].score > resp.hits[1].score > resp.hits[2].score > 0.0
    assert resp.reasoning_summary is not None and "Fallback" in resp.reasoning_summary
    assert resp.total_tokens > 0


def test_cached_reasoning_reranker_replay_isolation_concurrency_and_fallback_guard(
    tmp_path: Path,
) -> None:
    spec_low = _gpt52_spec(max_concurrency=4, reasoning_effort="low")
    spec_med = _gpt52_spec(max_concurrency=4, reasoning_effort="medium")
    q0 = Query(query_id="q0", text="query alpha", golden_relevance_units=("c1",))
    q1 = Query(query_id="q1", text="query beta", golden_relevance_units=("c1",))
    candidates = [
        Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="NEAR_MISS alpha"),
        Chunk(chunk_id="c1", doc_id="d1", original_index=0, content="GOLDEN_EVIDENCE beta"),
        Chunk(chunk_id="c2", doc_id="d2", original_index=0, content="SECONDARY_GOLD gamma"),
    ]

    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        # 1. Fallback response must NOT poison ArtifactCache; subsequent healthy call succeeds.
        flaky_attempts = {"n": 0}

        def _flaky_handler(_kw: dict[str, Any]) -> Any:
            flaky_attempts["n"] += 1
            if flaky_attempts["n"] == 1:
                return _make_parsed_completion(
                    content="{bad json",
                    prompt_tokens=200,
                    completion_tokens=40,
                )
            return _make_parsed_completion(
                parsed=ListwiseRerankOutput(
                    reasoning_summary="Recovered reasoning trace.",
                    rankings=[
                        RankedCandidateItem(index=2, score=0.97, rationale="Exact match"),
                        RankedCandidateItem(index=3, score=0.81, rationale="Supporting evidence"),
                    ],
                ),
                prompt_tokens=300,
                completion_tokens=80,
            )

        flaky_reranker = OpenAIReasoningReranker(
            spec_low,
            client=_FakeOpenAIParseClient(_flaky_handler),
        )
        cached_flaky = CachedReranker(flaky_reranker, cache)
        fb_resp, fb_stats = cached_flaky.rerank_with_stats(q0, candidates)
        assert fb_resp.fallback_used is True
        assert fb_stats.fallback_calls == 1
        assert fb_stats.external_calls == 1

        # Second call retries (cache was not poisoned) and populates cache.
        ok_resp, ok_stats = cached_flaky.rerank_with_stats(q0, candidates, top_k=2)
        assert ok_resp.fallback_used is False
        assert ok_stats.cache_misses == 1
        assert ok_stats.fallback_calls == 0
        assert [h.chunk_id for h in ok_resp.hits] == ["c1", "c2"]

        # Third call with top_k=None replays deterministically from cache for $0.00.
        replay_resp, replay_stats = cached_flaky.rerank_with_stats(q0, candidates, top_k=None)
        assert flaky_attempts["n"] == 2
        assert replay_stats.cache_hits == 1
        assert replay_stats.external_calls == 0
        assert replay_stats.actual_run_cost_usd == 0.0
        assert replay_stats.estimated_cost_usd == pytest.approx(ok_stats.estimated_cost_usd)
        assert replay_resp.reasoning_summary == "Recovered reasoning trace."
        assert replay_resp.rationales[0].rationale == "Exact match"
        assert replay_resp.hits[0].score == pytest.approx(ok_resp.hits[0].score)
        assert replay_resp.latency_ms == pytest.approx(ok_resp.latency_ms)

        # 2. Cache key isolation across reasoning_effort.
        key_low = cache.make_key(
            RERANK_NAMESPACE,
            rerank_cache_payload(spec_low, q0.text, [c.content for c in candidates]),
        )
        key_med = cache.make_key(
            RERANK_NAMESPACE,
            rerank_cache_payload(spec_med, q0.text, [c.content for c in candidates]),
        )
        assert key_low != key_med

        # 3. Concurrent batch execution deduplicates identical uncached requests.
        active = {"cur": 0, "peak": 0}
        lock = threading.Lock()

        def _concurrent_handler(_kw: dict[str, Any]) -> Any:
            with lock:
                active["cur"] += 1
                active["peak"] = max(active["peak"], active["cur"])
            time.sleep(0.03)
            with lock:
                active["cur"] -= 1
            return _make_parsed_completion(
                parsed=ListwiseRerankOutput(
                    reasoning_summary="Concurrent trace.",
                    rankings=[RankedCandidateItem(index=2, score=0.92, rationale="Gold")],
                ),
                prompt_tokens=300,
                completion_tokens=70,
            )

        q2 = Query(query_id="q2", text="query gamma", golden_relevance_units=("c1",))
        conc_client = _FakeOpenAIParseClient(_concurrent_handler)
        conc_cached = CachedReranker(OpenAIReasoningReranker(spec_low, client=conc_client), cache)
        batch_resps, batch_stats = conc_cached.rerank_many_with_stats(
            [(q1, candidates), (q2, candidates), (q1, candidates)]
        )
        assert len(batch_resps) == 3
        assert len(conc_client.calls) == 2
        assert active["peak"] >= 2
        assert batch_stats.cache_misses == 2
        assert batch_stats.cache_hits == 1
        assert batch_stats.external_calls == 2


def test_stage_v4b_dry_run_cost_estimator_and_end_to_end_pytrec_eval(tmp_path: Path) -> None:
    reg_path = _write_v4b_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)
    reasoning_slice = _make_reasoning_document_slice()

    embedder = _FakeContextualizedEmbedder(registry.get_model("fake-ctx-4"))
    sparse = _FakeLearnedSparseEncoder(registry.get_sparse_encoder("splade-pp"))
    reranker = _CountingFakeReasoningReranker(registry.get_reranker("gpt-5.2"))

    # 1. Cold dry-run (dense uncached) estimates input + output tokens without calling reranker.
    cold_est = estimate_stage_v4b_cost(
        registry,
        slice_id="reasoning",
        benchmark_slice=reasoning_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )
    assert cold_est.stage == "v4b"
    assert cold_est.rerank_cache_checked is False
    assert cold_est.has_paid_work is True
    assert cold_est.projected_rerank_cost_usd > 0.0
    assert all(
        d.uncached_input_tokens > 0 and d.uncached_output_tokens > 0
        for d in cold_est.depth_estimates
    )
    assert reranker.calls == []

    # Verify request token estimator math matches non-zero split for OpenAI rerankers.
    in_tok, out_tok = estimate_rerank_request_tokens(
        "test query",
        ["doc one", "doc two"],
        registry.get_reranker("gpt-5.2"),
        _word_counter,
    )
    assert in_tok > 0
    assert out_tok == 400 + 2 * 28 + 48

    # 2. Unapproved run aborts before spending anything.
    with pytest.raises(IngestionAbortedError):
        run_stage_v4b(
            registry,
            slice_id="reasoning",
            benchmark_slice=reasoning_slice,
            contextualized_embedder=embedder,
            sparse_encoder=sparse,
            reranker=reranker,
            token_counter=_word_counter,
            rerank_pool_depths=(10, 20),
            auto_approve=False,
        )
    assert reranker.calls == []

    # 3. End-to-end approved run on Slice 2 with MaxP parent dedup and structured traces.
    result, out_path = run_stage_v4b(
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
    assert out_path.name == "v4b_reasoning.json"
    assert result.stage == "v4b"
    assert result.reranker_model == "gpt-5.2"
    assert result.relevance_unit == "document"
    assert result.rerank_stats is not None
    assert result.rerank_stats.external_calls == 4  # 2 queries x 2 depths
    assert result.rerank_stats.input_tokens > 0
    assert result.rerank_stats.output_tokens > 0
    assert result.per_query_cost_usd is not None and result.per_query_cost_usd > 0.0
    assert result.added_latency is not None and result.added_latency.p50_ms == pytest.approx(25.0)
    assert result.mode_comparisons is not None
    assert [m.label for m in result.mode_comparisons] == [
        "splade-pp Hybrid RRF (k=60)",
        "gpt-5.2 (N=10)",
        "gpt-5.2 (N=20)",
    ]

    # Verify traces persisted in JSON record and MaxP parent dedup lifted quality.
    for q_eval in result.per_query:
        assert q_eval.reasoning_summary is not None
        assert q_eval.top_rationales is not None and len(q_eval.top_rationales) > 0
        assert len(q_eval.retrieved_relevance_units) == len(set(q_eval.retrieved_relevance_units))
        assert q_eval.retrieved_relevance_units[0] == "gold_a"

    baseline = result.mode_comparisons[0]
    depth_20 = result.mode_comparisons[2]
    assert depth_20.metrics.ndcg_at_10 > baseline.metrics.ndcg_at_10
    assert depth_20.metrics.hit_at_1 == pytest.approx(1.0)
    assert depth_20.metrics.recall_at_1 == pytest.approx(0.75)

    # Verify exact parity with official pytrec_eval across all ModeEvaluations.
    reloaded = RunResult.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.mode_comparisons is not None
    for mode_eval in reloaded.mode_comparisons:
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
        assert mode_eval.metrics.recall_at_5 == pytest.approx(
            sum(s["recall_5"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.recall_at_10 == pytest.approx(
            sum(s["recall_10"] for s in scores.values()) / n
        )
        assert mode_eval.metrics.mrr_at_10 == pytest.approx(
            sum(s["recip_rank"] for s in scores.values()) / n
        )

    # 4. Warm dry-run and warm replay incur 0 external calls and $0.00 actual cost.
    warm_est = estimate_stage_v4b_cost(
        registry,
        slice_id="reasoning",
        benchmark_slice=reasoning_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
    )
    assert warm_est.rerank_cache_checked is True
    assert warm_est.has_paid_work is False
    assert warm_est.projected_total_cost_usd == 0.0
    assert all(d.cache_hits == 2 and d.cache_misses == 0 for d in warm_est.depth_estimates)

    calls_before = len(reranker.calls)
    warm_result, _ = run_stage_v4b(
        registry,
        slice_id="reasoning",
        benchmark_slice=reasoning_slice,
        contextualized_embedder=embedder,
        sparse_encoder=sparse,
        reranker=reranker,
        token_counter=_word_counter,
        rerank_pool_depths=(10, 20),
        auto_approve=False,
    )
    assert len(reranker.calls) == calls_before
    assert warm_result.actual_run_cost_usd == 0.0
    assert warm_result.metrics == result.metrics
    assert [
        (q.query_id, q.retrieved_relevance_units, q.reasoning_summary, q.top_rationales)
        for q in warm_result.per_query
    ] == [
        (q.query_id, q.retrieved_relevance_units, q.reasoning_summary, q.top_rationales)
        for q in result.per_query
    ]


def test_v4b_validation_and_cli_default_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_path = _write_v4b_test_registry(tmp_path, top_k=10)
    registry = load_registry(reg_path)

    with pytest.raises(ValueError, match="requires a 'openai' reranker"):
        validate_v4b_options(registry, reranker_name="rerank-3")

    runner = CliRunner()
    bad_provider = runner.invoke(
        app,
        ["run", "--stage", "v4b", "--reranker", "rerank-3", "--registry", str(reg_path)],
    )
    assert bad_provider.exit_code != 0
    assert "requires a 'openai' reranker" in bad_provider.output

    # Verify real repo config loads cleanly with gpt-6-luna default and default_slice=reasoning.
    repo_registry = load_registry()
    v4b_stage = repo_registry.get_stage("v4b")
    assert v4b_stage.default_slice == "reasoning"
    assert v4b_stage.reranker_model == "gpt-6-luna"
    assert repo_registry.get_reranker("gpt-6-luna").provider == "openai"
    assert repo_registry.get_reranker("gpt-5.2").provider == "openai"

    # Point tiktoken cache to local repo cache so CLI dry-run stays 100% offline.
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(Path("cache/tiktoken").resolve()))

    # Verify CLI --stage v4b --dry-run (without --slice) defaults to reasoning slice on local data.
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Write minimal parquet files for reasoning slice so CLI dry-run executes end-to-end offline.
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist([{"id": "doc_0", "content": "Pony capability reference text."}]),
        raw_dir / "docs.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"id": "q0", "query": "explain iso", "gold_ids_long": ["doc_0"]}]),
        raw_dir / "queries.parquet",
    )
    dry_run = runner.invoke(
        app,
        [
            "run",
            "--stage",
            "v4b",
            "--dry-run",
            "--no-auto-download",
            "--registry",
            str(reg_path),
        ],
    )
    assert dry_run.exit_code == 0, dry_run.output
    assert "Stage V4B Dry-Run Estimate" in dry_run.output
    assert "BRIGHT/pony" in dry_run.output
    assert "gpt-5.2" in dry_run.output


def test_openai_reasoning_reranker_retries_rate_limit_and_excludes_backoff_latency() -> None:
    import httpx2

    spec = _gpt52_spec()
    attempts = {"n": 0}
    sleeps: list[float] = []

    def _handler(_kw: dict[str, Any]) -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            req = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
            resp = httpx2.Response(429, request=req, headers={"retry-after-ms": "50"})
            raise openai.RateLimitError("429 TPM", response=resp, body=None)
        return _make_parsed_completion(
            parsed=ListwiseRerankOutput(
                reasoning_summary="Clean retry.",
                rankings=[RankedCandidateItem(index=1, score=0.9, rationale="Relevant")],
            ),
            prompt_tokens=100,
            completion_tokens=40,
        )

    def _sleep(delay: float) -> None:
        sleeps.append(delay)
        time.sleep(delay)

    reranker = OpenAIReasoningReranker(
        spec,
        client=_FakeOpenAIParseClient(_handler),
        sleep_fn=_sleep,
    )
    query = Query(query_id="q0", text="q", golden_relevance_units=("c0",))
    chunk = Chunk(chunk_id="c0", doc_id="d0", original_index=0, content="doc")

    resp = reranker.rerank(query, [chunk])
    assert attempts["n"] == 2
    assert sleeps == [pytest.approx(0.05)]
    assert resp.latency_ms < 25.0
    assert not resp.fallback_used
