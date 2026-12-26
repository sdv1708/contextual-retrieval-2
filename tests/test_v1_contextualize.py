from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import (
    SYSTEM_PROMPT,
    CachedContextGenerator,
    OpenAIContextGenerator,
    assemble_contextualized_chunk,
    build_chunk_suffix,
    build_context_messages,
    build_document_prefix,
    calculate_llm_cost_usd,
    estimate_contextualization_cost,
    make_prompt_cache_key,
)
from contextual_retrieval.domain import Chunk, ContextGenerationResult, Corpus, Document
from contextual_retrieval.registry import LLMModelSpec


def _llm_spec(
    *,
    model_id: str = "gpt-6-luna",
    reasoning_effort: str | None = "none",
    max_concurrency: int = 1,
    prompt_cache_min_tokens: int = 1024,
    prompt_cache_granularity_tokens: int = 128,
    expected_output_tokens: int = 75,
) -> LLMModelSpec:
    return LLMModelSpec.model_validate(
        {
            "provider": "openai",
            "model_id": model_id,
            "input_cost_per_million_tokens_usd": 0.10,
            "cached_input_cost_per_million_tokens_usd": 0.01,
            "output_cost_per_million_tokens_usd": 0.50,
            "max_output_tokens": 256,
            "expected_output_tokens": expected_output_tokens,
            "reasoning_effort": reasoning_effort,
            "prompt_cache_min_tokens": prompt_cache_min_tokens,
            "prompt_cache_granularity_tokens": prompt_cache_granularity_tokens,
            "max_concurrency": max_concurrency,
        }
    )


def _word_counter(text: str) -> int:
    return len(text.split())


class RecordingFakeContextGenerator:
    def __init__(
        self,
        model_spec: LLMModelSpec,
        *,
        delay_s: float = 0.0,
    ) -> None:
        self.model_spec = model_spec
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str, str]] = []
        self.events: list[tuple[str, str]] = []
        self._seen_cache_keys: set[str] = set()

    def generate(
        self,
        doc_content: str,
        chunk_content: str,
        *,
        prompt_cache_key: str,
    ) -> ContextGenerationResult:
        with self._lock:
            self.events.append(("start", chunk_content))
            is_warm = prompt_cache_key in self._seen_cache_keys
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        with self._lock:
            self.calls.append((doc_content, chunk_content, prompt_cache_key))
            self._seen_cache_keys.add(prompt_cache_key)
            self.events.append(("end", chunk_content))

        input_tokens = 1200
        cached_tokens = 1024 if is_warm else 0
        return ContextGenerationResult(
            context=f"Context for {chunk_content} from {doc_content[:12]}",
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=50,
        )


def test_prompt_prefix_orders_static_system_and_parent_document_before_chunk() -> None:
    doc = "class RateLimiter:\n    def allow(self): pass\n"
    msgs_a = build_context_messages(doc, "chunk alpha")
    msgs_b = build_context_messages(doc, "chunk beta")

    # Static leading message must match byte-for-byte across sibling Chunks for Prompt Caching.
    assert msgs_a[0] == msgs_b[0]
    assert msgs_a[0]["role"] == "developer"
    prefix_content = str(msgs_a[0]["content"])
    assert prefix_content.startswith(SYSTEM_PROMPT)
    assert build_document_prefix(doc).rstrip() in prefix_content
    assert "<chunk>" not in prefix_content

    assert msgs_a[1] == {"role": "user", "content": build_chunk_suffix("chunk alpha")}
    assert msgs_b[1] == {"role": "user", "content": build_chunk_suffix("chunk beta")}

    key_a = make_prompt_cache_key(doc)
    key_b = make_prompt_cache_key("different document")
    assert key_a == make_prompt_cache_key(doc)
    assert key_a != key_b
    assert len(key_a) <= 64


def test_assemble_contextualized_chunk_prepends_context_cleanly() -> None:
    assert (
        assemble_contextualized_chunk("  Situated in auth module. \n", "def login(): pass")
        == "Situated in auth module.\n\ndef login(): pass"
    )
    assert assemble_contextualized_chunk("   ", "def login(): pass") == "def login(): pass"


def test_cost_estimator_math_accounts_for_prompt_cache_threshold_and_granularity(
    tmp_path: Path,
) -> None:
    # Build a document whose prefix is 1150 word-tokens (>= 1024 -> 1024 cacheable, 126 remainder).
    spec = _llm_spec(
        prompt_cache_min_tokens=1024,
        prompt_cache_granularity_tokens=128,
        expected_output_tokens=60,
    )
    system_tokens = _word_counter(SYSTEM_PROMPT)
    wrapper_tokens = _word_counter(build_document_prefix(""))
    target_doc_words = 1150 - system_tokens - wrapper_tokens
    long_doc_text = " ".join(f"w{i}" for i in range(target_doc_words))
    assert system_tokens + _word_counter(build_document_prefix(long_doc_text)) == 1150

    short_doc_text = "short doc text"
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="long",
                content=long_doc_text,
                chunks=(
                    Chunk(chunk_id="l0", doc_id="long", original_index=0, content="c0"),
                    Chunk(chunk_id="l1", doc_id="long", original_index=1, content="c1"),
                    Chunk(chunk_id="l2", doc_id="long", original_index=2, content="c2"),
                ),
            ),
            Document(
                doc_id="short",
                content=short_doc_text,
                chunks=(
                    Chunk(chunk_id="s0", doc_id="short", original_index=0, content="sc0"),
                    Chunk(chunk_id="s1", doc_id="short", original_index=1, content="sc1"),
                ),
            ),
        ),
    )

    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        est = estimate_contextualization_cost(corpus, spec, cache, _word_counter)

    short_prefix = system_tokens + _word_counter(build_document_prefix(short_doc_text))
    assert short_prefix < 1024

    s_l0 = _word_counter(build_chunk_suffix("c0"))
    s_l1 = _word_counter(build_chunk_suffix("c1"))
    s_l2 = _word_counter(build_chunk_suffix("c2"))
    s_s0 = _word_counter(build_chunk_suffix("sc0"))
    s_s1 = _word_counter(build_chunk_suffix("sc1"))

    expected_cached = 1024 * 2
    expected_uncached = (
        (1150 + s_l0)
        + ((1150 - 1024) + s_l1)
        + ((1150 - 1024) + s_l2)
        + (short_prefix + s_s0)
        + (short_prefix + s_s1)
    )
    expected_output = 5 * 60
    expected_cost = calculate_llm_cost_usd(
        uncached_input_tokens=expected_uncached,
        cached_input_tokens=expected_cached,
        output_tokens=expected_output,
        model_spec=spec,
    )

    assert len(est.unique_pairs) == 5
    assert est.cache_hits == 0
    assert est.cache_misses == 5
    assert est.projected_prompt_cache_hits == 2
    assert est.cached_input_tokens == expected_cached
    assert est.uncached_input_tokens == expected_uncached
    assert est.projected_output_tokens == expected_output
    assert est.projected_cost_usd == pytest.approx(expected_cost)


def test_cached_context_generator_replays_from_artifact_cache_and_invalidates(
    tmp_path: Path,
) -> None:
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="d1",
                content="parent document one",
                chunks=(
                    Chunk(chunk_id="d1_0", doc_id="d1", original_index=0, content="chunk_a"),
                    Chunk(chunk_id="d1_1", doc_id="d1", original_index=1, content="chunk_b"),
                    Chunk(chunk_id="d1_2", doc_id="d1", original_index=2, content="chunk_a"),
                ),
            ),
        ),
    )
    spec = _llm_spec(max_concurrency=1)
    cache_path = tmp_path / "cache.sqlite3"

    with ArtifactCache(cache_path) as cache:
        gen1 = RecordingFakeContextGenerator(spec)
        texts1, stats1 = CachedContextGenerator(gen1, cache).contextualize_corpus(corpus)

    assert len(texts1) == 3
    assert texts1[0] == texts1[2]
    assert texts1[0].endswith("\n\nchunk_a")
    assert len(gen1.calls) == 2
    assert stats1.cache_hits == 0
    assert stats1.cache_misses == 2
    assert stats1.external_calls == 2
    assert stats1.prompt_cache_hit_calls == 1
    assert stats1.cached_input_tokens == 1024
    assert stats1.uncached_input_tokens == 1200 + (1200 - 1024)
    assert stats1.output_tokens == 100
    assert stats1.actual_run_cost_usd == pytest.approx(stats1.estimated_cost_usd)

    # Warm replay incurs zero external LLM calls and $0 actual cost while preserving totals.
    with ArtifactCache(cache_path) as cache:
        gen2 = RecordingFakeContextGenerator(spec)
        texts2, stats2 = CachedContextGenerator(gen2, cache).contextualize_corpus(corpus)
        est_warm = estimate_contextualization_cost(corpus, spec, cache, _word_counter)

    assert texts2 == texts1
    assert len(gen2.calls) == 0
    assert stats2.cache_hits == 2
    assert stats2.cache_misses == 0
    assert stats2.external_calls == 0
    assert stats2.actual_run_cost_usd == pytest.approx(0.0)
    assert stats2.estimated_cost_usd == pytest.approx(stats1.estimated_cost_usd)
    assert stats2.cached_input_tokens == stats1.cached_input_tokens
    assert stats2.prompt_cache_hit_calls == stats1.prompt_cache_hit_calls
    assert est_warm.cache_hits == 2
    assert est_warm.cache_misses == 0
    assert est_warm.projected_cost_usd == pytest.approx(0.0)

    # Changing model_id or reasoning_effort invalidates Artifact Cache entries.
    with ArtifactCache(cache_path) as cache:
        alt_gen = RecordingFakeContextGenerator(_llm_spec(reasoning_effort="low"))
        _, alt_stats = CachedContextGenerator(alt_gen, cache).contextualize_corpus(corpus)
    assert alt_stats.cache_misses == 2
    assert len(alt_gen.calls) == 2


def test_concurrent_contextualization_warms_first_chunk_before_siblings(tmp_path: Path) -> None:
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="d1",
                content="document one",
                chunks=(
                    Chunk(chunk_id="d1_0", doc_id="d1", original_index=0, content="d1_c0"),
                    Chunk(chunk_id="d1_1", doc_id="d1", original_index=1, content="d1_c1"),
                    Chunk(chunk_id="d1_2", doc_id="d1", original_index=2, content="d1_c2"),
                ),
            ),
        ),
    )
    spec = _llm_spec(max_concurrency=4)
    gen = RecordingFakeContextGenerator(spec, delay_s=0.02)

    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        _, stats = CachedContextGenerator(gen, cache).contextualize_corpus(corpus)

    end_c0 = gen.events.index(("end", "d1_c0"))
    start_c1 = gen.events.index(("start", "d1_c1"))
    start_c2 = gen.events.index(("start", "d1_c2"))
    assert end_c0 < start_c1
    assert end_c0 < start_c2
    assert stats.prompt_cache_hit_calls == 2


def test_openai_context_generator_raises_clear_error_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gen = OpenAIContextGenerator(_llm_spec())
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        gen.generate("doc", "chunk", prompt_cache_key="k")


def test_openai_context_generator_passes_prompt_cache_kwargs_and_guards_empty_responses() -> None:
    captured: list[dict[str, Any]] = []

    class StubCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = responses

        def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return self._responses.pop(0)

    good_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="  Situates chunk in auth module. "),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1500,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1024),
            completion_tokens=42,
        ),
    )
    empty_choices_resp = SimpleNamespace(choices=[], usage=None)
    empty_content_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  "), finish_reason="length")],
        usage=None,
    )

    spec = _llm_spec(reasoning_effort="none")
    gen = OpenAIContextGenerator(spec, api_key="test-key")
    stub_client: Any = SimpleNamespace(
        chat=SimpleNamespace(
            completions=StubCompletions([good_resp, empty_choices_resp, empty_content_resp])
        )
    )
    gen._client = stub_client

    result = gen.generate("full doc", "chunk body", prompt_cache_key="cr2_v1_abc")
    assert result.context == "Situates chunk in auth module."
    assert result.input_tokens == 1500
    assert result.cached_input_tokens == 1024
    assert result.output_tokens == 42
    assert captured[0]["model"] == "gpt-6-luna"
    assert captured[0]["reasoning_effort"] == "none"
    assert captured[0]["prompt_cache_key"] == "cr2_v1_abc"
    assert captured[0]["max_completion_tokens"] == 256
    assert captured[0]["messages"][0]["role"] == "developer"

    with pytest.raises(RuntimeError, match="no choices"):
        gen.generate("full doc", "chunk body", prompt_cache_key="cr2_v1_abc")

    with pytest.raises(RuntimeError, match="empty context"):
        gen.generate("full doc", "chunk body", prompt_cache_key="cr2_v1_abc")


def test_concurrent_contextualization_persists_completed_chunks_on_worker_failure(
    tmp_path: Path,
) -> None:
    corpus = Corpus(
        slice_id="test",
        documents=(
            Document(
                doc_id="d1",
                content="document one",
                chunks=(
                    Chunk(chunk_id="d1_0", doc_id="d1", original_index=0, content="ok_head"),
                    Chunk(chunk_id="d1_1", doc_id="d1", original_index=1, content="ok_sib"),
                    Chunk(chunk_id="d1_2", doc_id="d1", original_index=2, content="fail_sib"),
                ),
            ),
        ),
    )
    spec = _llm_spec(max_concurrency=3)

    class FailingGenerator:
        def __init__(self) -> None:
            self.model_spec = spec

        def generate(
            self,
            doc_content: str,
            chunk_content: str,
            *,
            prompt_cache_key: str,
        ) -> ContextGenerationResult:
            if chunk_content == "fail_sib":
                time.sleep(0.03)
                raise RuntimeError("transient error")
            return ContextGenerationResult(
                context=f"ctx:{chunk_content}",
                input_tokens=100,
                cached_input_tokens=0,
                output_tokens=10,
            )

    cache_path = tmp_path / "cache.sqlite3"
    with ArtifactCache(cache_path) as cache:
        with pytest.raises(RuntimeError, match="transient error"):
            CachedContextGenerator(FailingGenerator(), cache).contextualize_corpus(corpus)

        # Retry only pays for the single failed chunk; completed chunks were preserved.
        recovery_gen = RecordingFakeContextGenerator(spec)
        _, stats = CachedContextGenerator(recovery_gen, cache).contextualize_corpus(corpus)

    assert stats.cache_hits == 2
    assert stats.cache_misses == 1
    assert len(recovery_gen.calls) == 1
    assert recovery_gen.calls[0][1] == "fail_sib"
