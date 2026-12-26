from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import openai
import tiktoken
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import (
    ContextGenerationResult,
    ContextStats,
    Corpus,
)
from contextual_retrieval.registry import LLMModelSpec

logger = logging.getLogger(__name__)

CHUNK_CONTEXTS_NAMESPACE = "chunk_contexts"
CONTEXT_PROMPT_VERSION = "anthropic-v2"

SYSTEM_PROMPT = (
    "You situate document chunks for search retrieval. Given a full document and one chunk "
    "from that document, provide a short succinct context (1-3 sentences) situating the chunk "
    "within the overall document to improve search retrieval. Answer only with the succinct "
    "context and nothing else."
)

TokenCounter = Callable[[str], int]


class ChunkContextPair(NamedTuple):
    doc_content: str
    chunk_content: str


def build_document_prefix(doc_content: str) -> str:
    return f"<document>\n{doc_content}\n</document>\n\n"


def build_chunk_suffix(chunk_content: str) -> str:
    return (
        "Here is the chunk we want to situate within the whole document\n"
        f"<chunk>\n{chunk_content}\n</chunk>\n"
        "Please give a short succinct context to situate this chunk within the overall "
        "document for the purposes of improving search retrieval of the chunk. Answer only "
        "with the succinct context and nothing else."
    )


def build_context_messages(
    doc_content: str,
    chunk_content: str,
) -> list[ChatCompletionMessageParam]:
    # Put static instructions and parent Document in their own leading message so
    # message-boundary Prompt Caching hits across all sibling Chunks of that Document.
    return [
        {
            "role": "developer",
            "content": f"{SYSTEM_PROMPT}\n\n{build_document_prefix(doc_content).rstrip()}",
        },
        {
            "role": "user",
            "content": build_chunk_suffix(chunk_content),
        },
    ]


def assemble_contextualized_chunk(context: str, chunk_content: str) -> str:
    cleaned = context.strip()
    if not cleaned:
        return chunk_content
    return f"{cleaned}\n\n{chunk_content}"


def make_prompt_cache_key(doc_content: str) -> str:
    digest = hashlib.sha256(doc_content.encode("utf-8")).hexdigest()[:24]
    return f"cr2_v1_{digest}"


def make_tiktoken_counter(
    encoding_name: str = "o200k_base",
    *,
    cache_dir: Path | None = None,
) -> TokenCounter:
    encoding: tiktoken.Encoding | None = None

    def _count(text: str) -> int:
        nonlocal encoding
        if encoding is None:
            # Lazily load encoding so 100%-warm offline replays never touch tiktoken.
            prev_cache = os.environ.get("TIKTOKEN_CACHE_DIR")
            set_temp = cache_dir is not None and prev_cache is None
            if set_temp and cache_dir is not None:
                os.environ["TIKTOKEN_CACHE_DIR"] = str(cache_dir / "tiktoken")
            try:
                encoding = tiktoken.get_encoding(encoding_name)
            finally:
                if set_temp:
                    os.environ.pop("TIKTOKEN_CACHE_DIR", None)
        return len(encoding.encode(text, disallowed_special=()))

    return _count


def calculate_llm_cost_usd(
    *,
    uncached_input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    model_spec: LLMModelSpec,
) -> float:
    return (
        (uncached_input_tokens / 1_000_000.0) * model_spec.input_cost_per_million_tokens_usd
        + (cached_input_tokens / 1_000_000.0)
        * model_spec.cached_input_cost_per_million_tokens_usd
        + (output_tokens / 1_000_000.0) * model_spec.output_cost_per_million_tokens_usd
    )


def context_cache_payload(
    model_spec: LLMModelSpec,
    pair: ChunkContextPair,
) -> dict[str, Any]:
    return {
        "provider": model_spec.provider,
        "model_id": model_spec.model_id,
        "prompt_version": CONTEXT_PROMPT_VERSION,
        "reasoning_effort": model_spec.reasoning_effort,
        "doc_content": pair.doc_content,
        "chunk_content": pair.chunk_content,
    }


def collect_corpus_chunk_pairs(corpus: Corpus) -> list[ChunkContextPair]:
    return [
        ChunkContextPair(doc.content, chunk.content)
        for doc in corpus.documents
        for chunk in doc.chunks
    ]


@dataclass(frozen=True)
class _ContextCachePartition:
    pairs: list[ChunkContextPair]
    unique_pairs: list[ChunkContextPair]
    cached_by_pair: dict[ChunkContextPair, ContextGenerationResult]
    misses_by_doc: dict[str, list[str]]


def _partition_cached_contexts(
    corpus: Corpus,
    model_spec: LLMModelSpec,
    cache: ArtifactCache,
) -> _ContextCachePartition:
    pairs = collect_corpus_chunk_pairs(corpus)
    unique_pairs = list(dict.fromkeys(pairs))
    if not unique_pairs:
        return _ContextCachePartition([], [], {}, {})

    payloads = [context_cache_payload(model_spec, pair) for pair in unique_pairs]
    cached_entries = cache.get_many(CHUNK_CONTEXTS_NAMESPACE, payloads)

    cached_by_pair: dict[ChunkContextPair, ContextGenerationResult] = {}
    misses_by_doc: dict[str, list[str]] = {}
    for pair, raw_entry in zip(unique_pairs, cached_entries, strict=True):
        if raw_entry is not None:
            cached_by_pair[pair] = ContextGenerationResult.model_validate(raw_entry)
        else:
            misses_by_doc.setdefault(pair.doc_content, []).append(pair.chunk_content)

    return _ContextCachePartition(
        pairs=pairs,
        unique_pairs=unique_pairs,
        cached_by_pair=cached_by_pair,
        misses_by_doc=misses_by_doc,
    )


class ContextGenerator(Protocol):
    @property
    def model_spec(self) -> LLMModelSpec: ...

    def generate(
        self,
        doc_content: str,
        chunk_content: str,
        *,
        prompt_cache_key: str,
    ) -> ContextGenerationResult: ...


class OpenAIContextGenerator:
    def __init__(self, model_spec: LLMModelSpec, api_key: str | None = None) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client: OpenAI | None = None
        self._client_lock = threading.Lock()

    @property
    def model_spec(self) -> LLMModelSpec:
        return self._model_spec

    def _get_client(self) -> OpenAI:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    resolved_key = self._api_key or os.environ.get("OPENAI_API_KEY")
                    if not resolved_key:
                        raise RuntimeError(
                            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
                        )
                    self._client = OpenAI(
                        api_key=resolved_key,
                        max_retries=self._model_spec.max_retries,
                    )
        return self._client

    def generate(
        self,
        doc_content: str,
        chunk_content: str,
        *,
        prompt_cache_key: str,
    ) -> ContextGenerationResult:
        messages = build_context_messages(doc_content, chunk_content)
        response = self._get_client().chat.completions.create(
            model=self._model_spec.model_id,
            messages=messages,
            max_completion_tokens=self._model_spec.max_output_tokens,
            reasoning_effort=(
                self._model_spec.reasoning_effort
                if self._model_spec.reasoning_effort is not None
                else openai.omit
            ),
            prompt_cache_key=prompt_cache_key,
        )
        if not response.choices:
            raise RuntimeError(
                f"LLM '{self._model_spec.model_id}' returned no choices for contextualization."
            )

        choice = response.choices[0]
        context = (choice.message.content or "").strip()
        if not context:
            raise RuntimeError(
                f"LLM '{self._model_spec.model_id}' returned empty context "
                f"(finish_reason={choice.finish_reason!r})."
            )

        usage = response.usage
        input_tokens = int(usage.prompt_tokens) if usage else 0
        raw_cached = (
            int(usage.prompt_tokens_details.cached_tokens or 0)
            if usage and usage.prompt_tokens_details
            else 0
        )
        cached_input_tokens = min(raw_cached, input_tokens)
        output_tokens = int(usage.completion_tokens) if usage else 0

        return ContextGenerationResult(
            context=context,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
        )


def create_context_generator(model_spec: LLMModelSpec) -> ContextGenerator:
    if model_spec.provider == "openai":
        return OpenAIContextGenerator(model_spec)
    raise ValueError(f"Unsupported LLM provider '{model_spec.provider}'")


@dataclass(frozen=True)
class ContextEstimateBreakdown:
    unique_pairs: list[ChunkContextPair]
    cache_hits: int
    cache_misses: int
    projected_prompt_cache_hits: int
    uncached_input_tokens: int
    cached_input_tokens: int
    projected_output_tokens: int
    projected_cost_usd: float
    cached_contexts_by_pair: dict[ChunkContextPair, str]


def estimate_contextualization_cost(
    corpus: Corpus,
    model_spec: LLMModelSpec,
    cache: ArtifactCache,
    token_counter: TokenCounter,
) -> ContextEstimateBreakdown:
    partition = _partition_cached_contexts(corpus, model_spec, cache)
    cached_contexts = {pair: res.context for pair, res in partition.cached_by_pair.items()}

    if not partition.misses_by_doc:
        return ContextEstimateBreakdown(
            unique_pairs=partition.unique_pairs,
            cache_hits=len(cached_contexts),
            cache_misses=0,
            projected_prompt_cache_hits=0,
            uncached_input_tokens=0,
            cached_input_tokens=0,
            projected_output_tokens=0,
            projected_cost_usd=0.0,
            cached_contexts_by_pair=cached_contexts,
        )

    system_tokens = token_counter(SYSTEM_PROMPT)
    uncached_input_tokens = 0
    cached_input_tokens = 0
    projected_prompt_cache_hits = 0
    cache_misses = 0

    for doc_content, chunk_contents in partition.misses_by_doc.items():
        prefix_tokens = system_tokens + token_counter(build_document_prefix(doc_content))
        if prefix_tokens >= model_spec.prompt_cache_min_tokens:
            gran = model_spec.prompt_cache_granularity_tokens
            cacheable_prefix = (prefix_tokens // gran) * gran
        else:
            cacheable_prefix = 0

        for idx, chunk_content in enumerate(chunk_contents):
            cache_misses += 1
            suffix_tokens = token_counter(build_chunk_suffix(chunk_content))
            if idx > 0 and cacheable_prefix > 0:
                cached_input_tokens += cacheable_prefix
                uncached_input_tokens += (prefix_tokens - cacheable_prefix) + suffix_tokens
                projected_prompt_cache_hits += 1
            else:
                uncached_input_tokens += prefix_tokens + suffix_tokens

    projected_output_tokens = cache_misses * model_spec.expected_output_tokens
    projected_cost_usd = calculate_llm_cost_usd(
        uncached_input_tokens=uncached_input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=projected_output_tokens,
        model_spec=model_spec,
    )

    return ContextEstimateBreakdown(
        unique_pairs=partition.unique_pairs,
        cache_hits=len(cached_contexts),
        cache_misses=cache_misses,
        projected_prompt_cache_hits=projected_prompt_cache_hits,
        uncached_input_tokens=uncached_input_tokens,
        cached_input_tokens=cached_input_tokens,
        projected_output_tokens=projected_output_tokens,
        projected_cost_usd=projected_cost_usd,
        cached_contexts_by_pair=cached_contexts,
    )


@dataclass(frozen=True)
class _ContextWorkItem:
    pair: ChunkContextPair
    prompt_cache_key: str
    siblings: tuple[_ContextWorkItem, ...] = ()


class CachedContextGenerator:
    def __init__(self, generator: ContextGenerator, cache: ArtifactCache) -> None:
        self._generator = generator
        self._cache = cache

    @property
    def model_spec(self) -> LLMModelSpec:
        return self._generator.model_spec

    def _run_work_item(self, item: _ContextWorkItem) -> ContextGenerationResult:
        return self._generator.generate(
            item.pair.doc_content,
            item.pair.chunk_content,
            prompt_cache_key=item.prompt_cache_key,
        )

    def contextualize_corpus(self, corpus: Corpus) -> tuple[list[str], ContextStats]:
        spec = self._generator.model_spec
        partition = _partition_cached_contexts(corpus, spec, self._cache)
        if not partition.pairs:
            return [], ContextStats(model_id=spec.model_id)

        results_by_pair = dict(partition.cached_by_pair)
        cache_hits = len(results_by_pair)

        # Warm chunk 0 per Document first so OpenAI's prompt cache is populated before siblings run.
        pending_docs: deque[_ContextWorkItem] = deque()
        for doc_content, chunk_contents in partition.misses_by_doc.items():
            cache_key = make_prompt_cache_key(doc_content)
            siblings = tuple(
                _ContextWorkItem(ChunkContextPair(doc_content, content), cache_key)
                for content in chunk_contents[1:]
            )
            pending_docs.append(
                _ContextWorkItem(
                    ChunkContextPair(doc_content, chunk_contents[0]),
                    cache_key,
                    siblings=siblings,
                )
            )

        external_calls = 0
        run_prompt_cache_hit_calls = 0
        run_uncached_input_tokens = 0
        run_cached_input_tokens = 0
        run_output_tokens = 0

        def _record(item: _ContextWorkItem, res: ContextGenerationResult) -> None:
            nonlocal external_calls, run_prompt_cache_hit_calls
            nonlocal run_uncached_input_tokens, run_cached_input_tokens, run_output_tokens
            results_by_pair[item.pair] = res
            self._cache.put(
                CHUNK_CONTEXTS_NAMESPACE,
                context_cache_payload(spec, item.pair),
                res.model_dump(),
            )
            external_calls += 1
            if res.cached_input_tokens > 0:
                run_prompt_cache_hit_calls += 1
            run_cached_input_tokens += res.cached_input_tokens
            run_uncached_input_tokens += max(0, res.input_tokens - res.cached_input_tokens)
            run_output_tokens += res.output_tokens

        if pending_docs:
            concurrency = max(1, spec.max_concurrency)
            if concurrency == 1:
                while pending_docs:
                    head = pending_docs.popleft()
                    _record(head, self._run_work_item(head))
                    for sibling in head.siblings:
                        _record(sibling, self._run_work_item(sibling))
            else:
                ready_siblings: deque[_ContextWorkItem] = deque()
                in_flight: dict[Future[ContextGenerationResult], _ContextWorkItem] = {}
                first_error: BaseException | None = None
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    while (
                        first_error is None and (pending_docs or ready_siblings)
                    ) or in_flight:
                        while first_error is None and len(in_flight) < concurrency:
                            if ready_siblings:
                                next_item = ready_siblings.popleft()
                            elif pending_docs:
                                next_item = pending_docs.popleft()
                            else:
                                break
                            future = executor.submit(self._run_work_item, next_item)
                            in_flight[future] = next_item

                        done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for future in done:
                            item = in_flight.pop(future)
                            try:
                                res = future.result()
                            except BaseException as exc:
                                if first_error is None:
                                    first_error = exc
                                    # Cancel unstarted futures while still saving in-flight wins.
                                    for pending in list(in_flight):
                                        if pending.cancel():
                                            in_flight.pop(pending, None)
                                continue
                            _record(item, res)
                            if first_error is None and item.siblings:
                                ready_siblings.extend(item.siblings)

                if first_error is not None:
                    raise first_error

        total_input_tokens = sum(r.input_tokens for r in results_by_pair.values())
        total_cached_input_tokens = sum(r.cached_input_tokens for r in results_by_pair.values())
        total_uncached_input_tokens = sum(
            max(0, r.input_tokens - r.cached_input_tokens) for r in results_by_pair.values()
        )
        total_output_tokens = sum(r.output_tokens for r in results_by_pair.values())
        total_prompt_cache_hit_calls = sum(
            1 for r in results_by_pair.values() if r.cached_input_tokens > 0
        )

        logger.info(
            "Contextualization (%s): external_calls=%d run_prompt_cache_hits=%d "
            "run_cached_input_tokens=%d run_uncached_input_tokens=%d run_output_tokens=%d "
            "artifact_cache_hits=%d",
            spec.model_id,
            external_calls,
            run_prompt_cache_hit_calls,
            run_cached_input_tokens,
            run_uncached_input_tokens,
            run_output_tokens,
            cache_hits,
        )

        contextualized_texts = [
            assemble_contextualized_chunk(results_by_pair[pair].context, pair.chunk_content)
            for pair in partition.pairs
        ]
        stats = ContextStats(
            model_id=spec.model_id,
            cache_hits=cache_hits,
            cache_misses=len(partition.unique_pairs) - cache_hits,
            external_calls=external_calls,
            prompt_cache_hit_calls=total_prompt_cache_hit_calls,
            total_input_tokens=total_input_tokens,
            cached_input_tokens=total_cached_input_tokens,
            uncached_input_tokens=total_uncached_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=calculate_llm_cost_usd(
                uncached_input_tokens=total_uncached_input_tokens,
                cached_input_tokens=total_cached_input_tokens,
                output_tokens=total_output_tokens,
                model_spec=spec,
            ),
            actual_run_cost_usd=calculate_llm_cost_usd(
                uncached_input_tokens=run_uncached_input_tokens,
                cached_input_tokens=run_cached_input_tokens,
                output_tokens=run_output_tokens,
                model_spec=spec,
            ),
        )
        return contextualized_texts, stats
