from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from voyageai.error import (
    APIConnectionError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
    ServerError,
    ServiceUnavailableError,
    Timeout,
)

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    Chunk,
    ContextualizedEmbeddingBatch,
    Corpus,
    Document,
    EmbeddingBatch,
)
from contextual_retrieval.embeddings import (
    CachedContextualizedEmbedder,
    VoyageContextualizedEmbedder,
    contextualized_doc_cache_payload,
    create_contextualized_embedder,
    group_corpus_documents,
    tokens_to_usd,
)
from contextual_retrieval.registry import ModelSpec


def _word_counter(text: str) -> int:
    return max(1, len(text.split()))


def _voyage_err(exc_cls: Any, message: str) -> Exception:
    err: Exception = exc_cls(message)
    return err


def _make_spec(**overrides: Any) -> ModelSpec:
    defaults: dict[str, Any] = {
        "provider": "voyage",
        "model_id": "voyage-context-4",
        "dimensions": 4,
        "cost_per_million_tokens_usd": 0.12,
        "max_batch_size": 8,
        "max_retries": 3,
        "contextualized": True,
        "max_tokens_per_document": 28_000,
        "max_tokens_per_batch": 96_000,
        "max_chunks_per_batch": 16_000,
    }
    defaults.update(overrides)
    return ModelSpec(**defaults)


@dataclass
class _FakeVoyageResultItem:
    index: int
    embeddings: list[list[float]]


@dataclass
class _FakeVoyageResponse:
    results: list[_FakeVoyageResultItem]
    total_tokens: int


class _RecordingContextualizedEmbedder:
    """Deterministic fake whose chunk vectors depend on sibling chunks and order."""

    def __init__(
        self,
        model_spec: ModelSpec,
        *,
        fail_if_docs_gt: int | None = None,
        fail_if_doc_chunks_gt: int | None = None,
        always_fail_invalid: bool = False,
    ) -> None:
        self.model_spec = model_spec
        self.doc_calls: list[list[list[str]]] = []
        self.query_calls: list[list[str]] = []
        self._fail_if_docs_gt = fail_if_docs_gt
        self._fail_if_doc_chunks_gt = fail_if_doc_chunks_gt
        self._always_fail_invalid = always_fail_invalid

    def embed_documents(
        self,
        documents: Sequence[Sequence[str]],
    ) -> ContextualizedEmbeddingBatch:
        payload = [list(doc) for doc in documents]
        self.doc_calls.append(payload)

        if self._always_fail_invalid:
            raise _voyage_err(InvalidRequestError, "Input rejected")
        if self._fail_if_docs_gt is not None and len(payload) > self._fail_if_docs_gt:
            raise _voyage_err(InvalidRequestError, "Batch exceeds max token limit")
        if self._fail_if_doc_chunks_gt is not None and any(
            len(doc) > self._fail_if_doc_chunks_gt for doc in payload
        ):
            raise _voyage_err(InvalidRequestError, "Document exceeds 32000 token limit")

        doc_vectors: list[list[list[float]]] = []
        total_tokens = 0
        for doc in payload:
            doc_len = float(len(doc))
            vecs: list[list[float]] = []
            for pos, chunk in enumerate(doc):
                total_tokens += _word_counter(chunk) * 10
                vecs.append([float(pos + 1), doc_len, float(len(chunk)), 1.0])
            doc_vectors.append(vecs)
        return ContextualizedEmbeddingBatch(document_vectors=doc_vectors, total_tokens=total_tokens)

    def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
        batch = list(queries)
        self.query_calls.append(batch)
        vectors = [[0.0, 0.0, float(len(q)), 1.0] for q in batch]
        return EmbeddingBatch(vectors=vectors, total_tokens=len(batch) * 50)


def test_document_grouping_preserves_original_index_order_and_maps_back(tmp_path: Path) -> None:
    spec = _make_spec()
    # Intentionally supply doc_a's chunks out of original_index order.
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="doc_a",
                content="a0 a1 a2",
                chunks=(
                    Chunk(chunk_id="a_2", doc_id="doc_a", original_index=2, content="third"),
                    Chunk(chunk_id="a_0", doc_id="doc_a", original_index=0, content="first"),
                    Chunk(chunk_id="a_1", doc_id="doc_a", original_index=1, content="second"),
                ),
            ),
            Document(
                doc_id="doc_b",
                content="b0",
                chunks=(
                    Chunk(chunk_id="b_0", doc_id="doc_b", original_index=0, content="solo"),
                ),
            ),
        ),
    )

    fake = _RecordingContextualizedEmbedder(spec)
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        cached = CachedContextualizedEmbedder(fake, cache)
        vectors, stats = cached.embed_corpus(corpus, token_counter=_word_counter)

    # Voyage received doc_a in original_index order [first, second, third], then doc_b [solo].
    assert fake.doc_calls == [[["first", "second", "third"], ["solo"]]]
    assert len(vectors) == 4
    # Output vectors align 1:1 with corpus.chunks order: (a_2, a_0, a_1, b_0).
    assert vectors[0] == [3.0, 3.0, float(len("third")), 1.0]   # a_2 was position 3 in doc_a
    assert vectors[1] == [1.0, 3.0, float(len("first")), 1.0]   # a_0 was position 1 in doc_a
    assert vectors[2] == [2.0, 3.0, float(len("second")), 1.0]  # a_1 was position 2 in doc_a
    assert vectors[3] == [1.0, 1.0, float(len("solo")), 1.0]    # b_0 was position 1 in doc_b
    assert stats.cache_hits == 0
    assert stats.cache_misses == 2
    assert stats.external_calls == 1


def test_oversized_document_splits_into_ordered_windows_and_respects_batch_limits(
    tmp_path: Path,
) -> None:
    # 5 words per chunk; max_tokens_per_document=10 => at most 2 chunks per document window.
    # max_tokens_per_batch=15 => at most 15 tokens per API batch.
    spec = _make_spec(
        max_tokens_per_document=10,
        max_tokens_per_batch=15,
        max_batch_size=10,
        max_chunks_per_batch=10,
    )
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="big_doc",
                content="big",
                chunks=tuple(
                    Chunk(
                        chunk_id=f"c_{i}",
                        doc_id="big_doc",
                        original_index=i,
                        content=f"w0 w1 w2 w3 chunk{i}",
                    )
                    for i in range(5)
                ),
            ),
            Document(
                doc_id="small_doc",
                content="small",
                chunks=(
                    Chunk(chunk_id="s_0", doc_id="small_doc", original_index=0, content="one two"),
                ),
            ),
        ),
    )

    groups = group_corpus_documents(corpus, spec, token_counter=_word_counter)
    assert [len(g.chunk_texts) for g in groups] == [2, 2, 1, 1]
    assert [c for g in groups for c in g.chunk_texts] == [
        "w0 w1 w2 w3 chunk0",
        "w0 w1 w2 w3 chunk1",
        "w0 w1 w2 w3 chunk2",
        "w0 w1 w2 w3 chunk3",
        "w0 w1 w2 w3 chunk4",
        "one two",
    ]

    fake = _RecordingContextualizedEmbedder(spec)
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        cached = CachedContextualizedEmbedder(fake, cache)
        vectors, stats = cached.embed_corpus(corpus, token_counter=_word_counter)

    assert len(vectors) == 6
    # Batch 1: window0 (10 tok); Batch 2: window1 (10 tok); Batch 3: window2 (5 tok) + small (2 tok)
    assert len(fake.doc_calls) == 3
    assert stats.external_calls == 3


def test_contextualized_cache_keying_is_order_sibling_and_model_sensitive(tmp_path: Path) -> None:
    spec_a = _make_spec(model_id="voyage-context-4", dimensions=4)
    spec_b = _make_spec(model_id="voyage-context-4", dimensions=8)
    spec_c = _make_spec(model_id="voyage-context-3", dimensions=4)

    k_orig = ArtifactCache.make_key(
        "contextualized_dense_embeddings",
        contextualized_doc_cache_payload(spec_a, ["c0", "c1"]),
    )
    k_reordered = ArtifactCache.make_key(
        "contextualized_dense_embeddings",
        contextualized_doc_cache_payload(spec_a, ["c1", "c0"]),
    )
    k_diff_sibling = ArtifactCache.make_key(
        "contextualized_dense_embeddings",
        contextualized_doc_cache_payload(spec_a, ["c0", "c1_edited"]),
    )
    k_diff_dims = ArtifactCache.make_key(
        "contextualized_dense_embeddings",
        contextualized_doc_cache_payload(spec_b, ["c0", "c1"]),
    )
    k_diff_model = ArtifactCache.make_key(
        "contextualized_dense_embeddings",
        contextualized_doc_cache_payload(spec_c, ["c0", "c1"]),
    )
    assert len({k_orig, k_reordered, k_diff_sibling, k_diff_dims, k_diff_model}) == 5

    # Warm replay recovers identical vectors, exact tokens, and $0 actual cost with 0 API calls.
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="d1",
                content="d1",
                chunks=(
                    Chunk(chunk_id="d1_0", doc_id="d1", original_index=0, content="hello world"),
                    Chunk(chunk_id="d1_1", doc_id="d1", original_index=1, content="second chunk"),
                ),
            ),
        ),
    )
    fake_1 = _RecordingContextualizedEmbedder(spec_a)
    fake_2 = _RecordingContextualizedEmbedder(spec_a)
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        vecs_1, stats_1 = CachedContextualizedEmbedder(fake_1, cache).embed_corpus(
            corpus,
            token_counter=_word_counter,
        )
        vecs_2, stats_2 = CachedContextualizedEmbedder(fake_2, cache).embed_corpus(
            corpus,
            token_counter=_word_counter,
        )

    assert vecs_2 == vecs_1
    assert fake_2.doc_calls == []
    assert stats_2.external_calls == 0
    assert stats_2.cache_hits == 1
    assert stats_2.cache_misses == 0
    assert stats_2.total_tokens == stats_1.total_tokens
    assert stats_2.actual_run_cost_usd == pytest.approx(0.0)
    assert stats_2.estimated_cost_usd == pytest.approx(
        tokens_to_usd(stats_1.total_tokens, spec_a.cost_per_million_tokens_usd)
    )


def test_invalid_request_fallback_bisects_batch_and_oversized_document(tmp_path: Path) -> None:
    spec = _make_spec(max_batch_size=8)
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="doc_big",
                content="big",
                chunks=(
                    Chunk(chunk_id="b0", doc_id="doc_big", original_index=0, content="chunk zero"),
                    Chunk(chunk_id="b1", doc_id="doc_big", original_index=1, content="chunk one"),
                    Chunk(chunk_id="b2", doc_id="doc_big", original_index=2, content="chunk two"),
                    Chunk(chunk_id="b3", doc_id="doc_big", original_index=3, content="chunk three"),
                ),
            ),
            Document(
                doc_id="doc_small",
                content="small",
                chunks=(
                    Chunk(chunk_id="s0", doc_id="doc_small", original_index=0, content="tiny"),
                ),
            ),
        ),
    )

    # Rejects batches with >1 doc AND rejects any single doc with >2 chunks.
    fake = _RecordingContextualizedEmbedder(
        spec,
        fail_if_docs_gt=1,
        fail_if_doc_chunks_gt=2,
    )
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        vectors, stats = CachedContextualizedEmbedder(fake, cache).embed_corpus(
            corpus,
            token_counter=_word_counter,
        )

    assert len(vectors) == 5
    # doc_big was bisected into [b0, b1] and [b2, b3], preserving order and caching the full doc.
    assert vectors[0][2] == float(len("chunk zero"))
    assert vectors[1][2] == float(len("chunk one"))
    assert vectors[2][2] == float(len("chunk two"))
    assert vectors[3][2] == float(len("chunk three"))
    assert vectors[4][2] == float(len("tiny"))
    assert stats.cache_misses == 2
    assert stats.external_calls == 3  # 2 halves for doc_big + 1 for doc_small

    # Single-chunk InvalidRequestError must not recurse infinitely.
    single_corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="bad",
                content="bad",
                chunks=(Chunk(chunk_id="x0", doc_id="bad", original_index=0, content="bad"),),
            ),
        ),
    )
    failing = _RecordingContextualizedEmbedder(spec, always_fail_invalid=True)
    with ArtifactCache(tmp_path / "cache2.sqlite3") as cache:
        with pytest.raises(InvalidRequestError):
            CachedContextualizedEmbedder(failing, cache).embed_corpus(
                single_corpus,
                token_counter=_word_counter,
            )
    assert len(failing.doc_calls) == 1


@pytest.mark.parametrize(
    "transient_exc",
    [
        _voyage_err(RateLimitError, "429"),
        _voyage_err(ServiceUnavailableError, "503"),
        _voyage_err(Timeout, "timed out"),
        _voyage_err(APIConnectionError, "reset"),
        _voyage_err(ServerError, "500"),
    ],
)
def test_voyage_contextualized_embedder_retries_transient_errors_and_sorts_by_index(
    transient_exc: Exception,
) -> None:
    spec = _make_spec(max_retries=2)
    sleep_delays: list[float] = []

    class _FlakyClient:
        def __init__(self) -> None:
            self.attempts = 0
            self.kwargs_seen: list[dict[str, Any]] = []

        def contextualized_embed(self, **kwargs: Any) -> _FakeVoyageResponse:
            self.attempts += 1
            self.kwargs_seen.append(kwargs)
            if self.attempts == 1:
                raise transient_exc
            # Return results out of index order to verify sorting by index.
            return _FakeVoyageResponse(
                results=[
                    _FakeVoyageResultItem(index=1, embeddings=[[0.0, 1.0, 0.0, 0.0]]),
                    _FakeVoyageResultItem(
                        index=0,
                        embeddings=[[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]],
                    ),
                ],
                total_tokens=120,
            )

    client = _FlakyClient()
    embedder = VoyageContextualizedEmbedder(spec, client=client, sleep_fn=sleep_delays.append)
    batch = embedder.embed_documents([["d0_c0", "d0_c1"], ["d1_c0"]])

    assert client.attempts == 2
    assert len(sleep_delays) == 1
    assert client.kwargs_seen[0]["model"] == "voyage-context-4"
    assert client.kwargs_seen[0]["input_type"] == "document"
    assert client.kwargs_seen[0]["output_dimension"] == 4
    assert batch.total_tokens == 120
    assert batch.document_vectors == [
        [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]],
        [[0.0, 1.0, 0.0, 0.0]],
    ]


def test_voyage_contextualized_embedder_does_not_retry_auth_error_and_embeds_queries() -> None:
    spec = _make_spec(max_retries=3)
    sleeps: list[float] = []

    class _AuthFailClient:
        def __init__(self) -> None:
            self.attempts = 0

        def contextualized_embed(self, **_kwargs: Any) -> Any:
            self.attempts += 1
            raise _voyage_err(AuthenticationError, "bad key")

    auth_client = _AuthFailClient()
    auth_embedder = VoyageContextualizedEmbedder(spec, client=auth_client, sleep_fn=sleeps.append)
    with pytest.raises(AuthenticationError):
        auth_embedder.embed_queries(["q1"])
    assert auth_client.attempts == 1
    assert sleeps == []

    class _QueryClient:
        def __init__(self) -> None:
            self.inputs_seen: Any = None
            self.input_type_seen: Any = None

        def contextualized_embed(self, **kwargs: Any) -> _FakeVoyageResponse:
            self.inputs_seen = kwargs["inputs"]
            self.input_type_seen = kwargs["input_type"]
            return _FakeVoyageResponse(
                results=[
                    _FakeVoyageResultItem(index=1, embeddings=[[0.0, 1.0, 0.0, 0.0]]),
                    _FakeVoyageResultItem(index=0, embeddings=[[1.0, 0.0, 0.0, 0.0]]),
                ],
                total_tokens=20,
            )

    q_client = _QueryClient()
    q_batch = VoyageContextualizedEmbedder(spec, client=q_client).embed_queries(["q0", "q1"])
    assert q_client.inputs_seen == [["q0"], ["q1"]]
    assert q_client.input_type_seen == "query"
    assert q_batch.vectors == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    assert q_batch.total_tokens == 20

    non_ctx_spec = _make_spec(model_id="voyage-4", contextualized=False)
    with pytest.raises(ValueError, match="contextualized"):
        create_contextualized_embedder(non_ctx_spec)


def test_voyage_contextualized_embedder_exhausts_retries_and_raises() -> None:
    spec = _make_spec(max_retries=2)
    sleeps: list[float] = []

    class _AlwaysRateLimitedClient:
        def __init__(self) -> None:
            self.attempts = 0

        def contextualized_embed(self, **_kwargs: Any) -> Any:
            self.attempts += 1
            raise _voyage_err(RateLimitError, "429")

    client = _AlwaysRateLimitedClient()
    embedder = VoyageContextualizedEmbedder(spec, client=client, sleep_fn=sleeps.append)
    with pytest.raises(RateLimitError):
        embedder.embed_documents([["chunk"]])
    assert client.attempts == 3
    assert sleeps == [1.0, 2.0]


def test_query_batch_fallback_bisects_on_invalid_request_and_reraises_singleton(
    tmp_path: Path,
) -> None:
    spec = _make_spec(max_batch_size=4)

    class _QueryLimitEmbedder(_RecordingContextualizedEmbedder):
        def embed_queries(self, queries: Sequence[str]) -> EmbeddingBatch:
            batch = list(queries)
            self.query_calls.append(batch)
            if len(batch) > 1 or batch == ["bad_single"]:
                raise _voyage_err(InvalidRequestError, "query batch too large")
            return EmbeddingBatch(vectors=[[1.0, 0.0, 0.0, 0.0]], total_tokens=10)

    fake = _QueryLimitEmbedder(spec)
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        vecs, stats = CachedContextualizedEmbedder(fake, cache).embed_queries(["q0", "q1", "q2"])
    assert len(vecs) == 3
    assert stats.external_calls == 3

    with ArtifactCache(tmp_path / "cache2.sqlite3") as cache:
        with pytest.raises(InvalidRequestError):
            CachedContextualizedEmbedder(fake, cache).embed_queries(["bad_single"])


def test_multibyte_utf8_document_triggers_token_windowing_and_partial_batch_checkpoints(
    tmp_path: Path,
) -> None:
    # 5 emojis = 5 chars (<= 8) but 20 UTF-8 bytes (> 8), so fast check must not skip windowing.
    spec = _make_spec(max_tokens_per_document=8, max_batch_size=4)
    emoji_chunk = "🚀" * 5
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="emoji_doc",
                content="emoji",
                chunks=(
                    Chunk(chunk_id="e0", doc_id="emoji_doc", original_index=0, content=emoji_chunk),
                    Chunk(chunk_id="e1", doc_id="emoji_doc", original_index=1, content=emoji_chunk),
                ),
            ),
        ),
    )
    groups = group_corpus_documents(corpus, spec, token_counter=lambda s: len(s) * 2)
    assert [len(g.chunk_texts) for g in groups] == [1, 1]

    # When a multi-doc batch bisects and the 2nd doc fails, the 1st doc's vectors stay cached.
    class _FailSecondDoc(_RecordingContextualizedEmbedder):
        def embed_documents(
            self,
            documents: Sequence[Sequence[str]],
        ) -> ContextualizedEmbeddingBatch:
            payload = [list(doc) for doc in documents]
            if len(payload) > 1 or any("BAD_DOC" in c for doc in payload for c in doc):
                self.doc_calls.append(payload)
                raise _voyage_err(InvalidRequestError, "bad doc")
            return super().embed_documents(documents)

    mixed_corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="good",
                content="good",
                chunks=(Chunk(chunk_id="g0", doc_id="good", original_index=0, content="ok"),),
            ),
            Document(
                doc_id="bad",
                content="bad",
                chunks=(Chunk(chunk_id="b0", doc_id="bad", original_index=0, content="BAD_DOC"),),
            ),
        ),
    )
    cache_path = tmp_path / "checkpoint.sqlite3"
    with ArtifactCache(cache_path) as cache:
        with pytest.raises(InvalidRequestError):
            CachedContextualizedEmbedder(_FailSecondDoc(spec), cache).embed_corpus(
                mixed_corpus,
                token_counter=_word_counter,
            )
        cached = cache.get(
            "contextualized_dense_embeddings",
            contextualized_doc_cache_payload(spec, ["ok"]),
        )
        assert cached is not None

