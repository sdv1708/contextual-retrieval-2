from collections.abc import Sequence
from pathlib import Path

import pytest

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import EmbeddingBatch, InputType
from contextual_retrieval.embeddings import CachedDenseEmbedder, VoyageDenseEmbedder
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

        query_backend = CountingFakeEmbedder(_model("voyage-4", 4))
        _, query_stats = CachedDenseEmbedder(query_backend, cache).embed_texts(
            texts, input_type="query"
        )
        assert query_stats.cache_misses == 1
        assert len(query_backend.calls) == 1

        other_model_backend = CountingFakeEmbedder(_model("voyage-4-lite", 4))
        _, other_model_stats = CachedDenseEmbedder(other_model_backend, cache).embed_texts(
            texts, input_type="document"
        )
        assert other_model_stats.cache_misses == 1
        assert len(other_model_backend.calls) == 1

        other_dims_backend = CountingFakeEmbedder(_model("voyage-4", 8))
        _, other_dims_stats = CachedDenseEmbedder(other_dims_backend, cache).embed_texts(
            texts, input_type="document"
        )
        assert other_dims_stats.cache_misses == 1
        assert len(other_dims_backend.calls) == 1


def test_cached_embedder_deduplicates_identical_texts_without_double_counting_tokens(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "artifact_cache.sqlite3"
    spec = _model(dimensions=3, batch_size=10)
    texts = ["duplicate chunk text", "unique chunk text", "duplicate chunk text"]

    with ArtifactCache(cache_path) as cache:
        cold_backend = CountingFakeEmbedder(spec)
        cold_vecs, cold_stats = CachedDenseEmbedder(cold_backend, cache).embed_texts(
            texts, input_type="document"
        )

        warm_backend = CountingFakeEmbedder(spec)
        warm_vecs, warm_stats = CachedDenseEmbedder(warm_backend, cache).embed_texts(
            texts, input_type="document"
        )

    assert len(cold_vecs) == 3
    assert cold_vecs[0] == cold_vecs[2]
    assert warm_vecs == cold_vecs
    assert cold_backend.calls == [(["duplicate chunk text", "unique chunk text"], "document")]
    assert cold_stats.external_calls == 1
    assert cold_stats.cache_misses == 2
    assert cold_stats.cache_hits == 0
    assert cold_stats.total_tokens == cold_stats.uncached_tokens
    assert cold_stats.estimated_cost_usd == pytest.approx(cold_stats.actual_run_cost_usd)

    assert len(warm_backend.calls) == 0
    assert warm_stats.cache_hits == 2
    assert warm_stats.cache_misses == 0
    assert warm_stats.total_tokens == cold_stats.total_tokens
    assert warm_stats.uncached_tokens == 0
    assert warm_stats.actual_run_cost_usd == pytest.approx(0.0)
    assert warm_stats.estimated_cost_usd == pytest.approx(cold_stats.estimated_cost_usd)


def test_voyage_embedder_raises_clear_error_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    embedder = VoyageDenseEmbedder(_model())

    with pytest.raises(RuntimeError, match="VOYAGE_API_KEY"):
        embedder.embed(["hello"], input_type="document")
