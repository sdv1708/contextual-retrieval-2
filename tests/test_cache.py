from collections.abc import Sequence
from pathlib import Path

import pytest

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import EmbeddingBatch, InputType
from contextual_retrieval.embeddings import CachedDenseEmbedder
from contextual_retrieval.registry import ModelSpec


class CountingFakeEmbedder:
    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec
        self.calls: list[tuple[list[str], InputType]] = []

    def embed(self, texts: Sequence[str], input_type: InputType) -> EmbeddingBatch:
        batch = list(texts)
        self.calls.append((batch, input_type))
        vectors = [
            [float(len(t) + i + (1 if input_type == "query" else 0))] * self.model_spec.dimensions
            for i, t in enumerate(batch)
        ]
        total_tokens = sum(max(1, len(t) // 4) for t in batch)
        return EmbeddingBatch(vectors=vectors, total_tokens=total_tokens)


def _model(model_id: str = "voyage-4", dimensions: int = 4, batch_size: int = 2) -> ModelSpec:
    return ModelSpec(
        provider="voyage",
        model_id=model_id,
        dimensions=dimensions,
        cost_per_million_tokens_usd=0.06,
        max_batch_size=batch_size,
    )


def test_artifact_cache_persists_across_reopen_and_hashes_deterministically(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache" / "artifact_cache.sqlite3"
    key_a = {"b": 2, "a": "hello"}
    key_b = {"a": "hello", "b": 2}

    with ArtifactCache(cache_path) as cache:
        digest_a = cache.put("dense_embeddings", key_a, {"vector": [0.1, 0.2], "tokens": 5})
        assert cache.make_key("dense_embeddings", key_b) == digest_a

    with ArtifactCache(cache_path) as reopened:
        assert reopened.get("dense_embeddings", key_b) == {"vector": [0.1, 0.2], "tokens": 5}
        assert reopened.get("dense_embeddings", {"a": "different", "b": 2}) is None
        assert reopened.get("other_namespace", key_a) is None


def test_cached_embedder_replays_with_zero_external_calls_on_repeat_run(tmp_path: Path) -> None:
    cache_path = tmp_path / "artifact_cache.sqlite3"
    spec = _model(dimensions=4, batch_size=2)
    texts = ["alpha chunk", "beta chunk", "gamma chunk"]

    with ArtifactCache(cache_path) as cache:
        first_backend = CountingFakeEmbedder(spec)
        first = CachedDenseEmbedder(first_backend, cache)
        vecs_1, stats_1 = first.embed_texts(texts, input_type="document")

    assert len(first_backend.calls) == 2
    assert stats_1.cache_hits == 0
    assert stats_1.cache_misses == 3
    assert stats_1.external_calls == 2
    assert stats_1.total_tokens > 0
    assert stats_1.uncached_tokens == stats_1.total_tokens
    assert stats_1.actual_run_cost_usd == pytest.approx(stats_1.estimated_cost_usd)

    with ArtifactCache(cache_path) as cache:
        second_backend = CountingFakeEmbedder(spec)
        second = CachedDenseEmbedder(second_backend, cache)
        vecs_2, stats_2 = second.embed_texts(texts, input_type="document")

    assert vecs_2 == vecs_1
    assert len(second_backend.calls) == 0
    assert stats_2.cache_hits == 3
    assert stats_2.cache_misses == 0
    assert stats_2.external_calls == 0
    assert stats_2.total_tokens == stats_1.total_tokens
    assert stats_2.uncached_tokens == 0
    assert stats_2.actual_run_cost_usd == pytest.approx(0.0)
    assert stats_2.estimated_cost_usd == pytest.approx(stats_1.estimated_cost_usd)


def test_cached_embedder_invalidates_on_model_dimension_or_input_type_change(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "artifact_cache.sqlite3"
    texts = ["same text"]

    with ArtifactCache(cache_path) as cache:
        CachedDenseEmbedder(CountingFakeEmbedder(_model("voyage-4", 4)), cache).embed_texts(
            texts, input_type="document"
        )

        # Different input_type must miss
        q_backend = CountingFakeEmbedder(_model("voyage-4", 4))
        _, q_stats = CachedDenseEmbedder(q_backend, cache).embed_texts(texts, input_type="query")
        assert q_stats.cache_misses == 1
        assert len(q_backend.calls) == 1

        # Different model_id must miss
        m_backend = CountingFakeEmbedder(_model("voyage-4-lite", 4))
        _, m_stats = CachedDenseEmbedder(m_backend, cache).embed_texts(texts, input_type="document")
        assert m_stats.cache_misses == 1
        assert len(m_backend.calls) == 1

        # Different dimensions must miss
        d_backend = CountingFakeEmbedder(_model("voyage-4", 8))
        _, d_stats = CachedDenseEmbedder(d_backend, cache).embed_texts(texts, input_type="document")
        assert d_stats.cache_misses == 1
        assert len(d_backend.calls) == 1


def test_cached_embedder_deduplicates_identical_texts_in_single_call(tmp_path: Path) -> None:
    cache_path = tmp_path / "artifact_cache.sqlite3"
    backend = CountingFakeEmbedder(_model(dimensions=3, batch_size=10))

    with ArtifactCache(cache_path) as cache:
        embedder = CachedDenseEmbedder(backend, cache)
        vecs, stats = embedder.embed_texts(["dup", "unique", "dup"], input_type="document")

    assert len(vecs) == 3
    assert vecs[0] == vecs[2]
    assert backend.calls == [(["dup", "unique"], "document")]
    assert stats.external_calls == 1
    assert stats.cache_misses == 2
    assert stats.cache_hits == 1
