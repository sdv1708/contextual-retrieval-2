"""Stage V5 core: Confidence Gate, single-hop sub-query generation, and Candidate merge.

Nothing in this module reads relevance labels. Evaluation lives in ``escalation_eval``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Protocol

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field, ValidationError

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import calculate_llm_cost_usd
from contextual_retrieval.domain import (
    ConfidenceSignals,
    GateThresholds,
    RetrievedChunk,
    SubQueryPlan,
)
from contextual_retrieval.registry import LLMModelSpec

logger = logging.getLogger(__name__)

SUB_QUERY_NAMESPACE = "escalation_sub_queries"
RE_SEARCH_NAMESPACE = "escalation_re_search"
ESCALATION_PROMPT_VERSION = "diagnose-v1"
WEAK_HIT_COUNT = 3
MIN_SUB_QUERIES = 2
MAX_SUB_QUERIES = 3

_SYSTEM_PROMPT = (
    "You improve retrieval over a technical corpus. A search for the user's query returned weak "
    "results. You are given the query and the current top results.\n"
    "1. `diagnosis`: in 1-2 sentences, state which concepts, APIs, syntax, or facts are needed to "
    "answer the query but are missing from the results.\n"
    "2. `sub_queries`: write 2 to 3 short, self-contained search queries, each targeting one "
    "distinct missing concept. Phrase them in the terms the reference material itself would use, "
    "not in the wording of the original query.\n"
    "Do not answer the query and do not restate it as a sub-query."
)


class SubQueryOutput(BaseModel):
    diagnosis: str
    sub_queries: list[str] = Field(min_length=MIN_SUB_QUERIES, max_length=MAX_SUB_QUERIES)


# --------------------------------------------------------------------------------------
# Confidence Gate
# --------------------------------------------------------------------------------------


def confidence_signals(hits: Sequence[RetrievedChunk]) -> ConfidenceSignals:
    """Top-1 Reranker score and top-1-to-top-5 margin of a reranked hit list.

    With fewer than five hits the margin is taken to the last one; an empty list is never
    confident under any positive threshold.
    """
    scores = sorted((hit.score for hit in hits), reverse=True)
    if not scores:
        return ConfidenceSignals(top1_score=0.0, score_margin=0.0)
    return ConfidenceSignals(
        top1_score=scores[0],
        score_margin=scores[0] - scores[min(4, len(scores) - 1)],
    )


def is_confident(signals: ConfidenceSignals, thresholds: GateThresholds) -> bool:
    return signals.top1_score >= thresholds.top1 and signals.score_margin >= thresholds.margin


# --------------------------------------------------------------------------------------
# Sub-query generation (the single LLM call of the Escalation Loop)
# --------------------------------------------------------------------------------------


def build_escalation_messages(
    query_text: str, weak_hit_texts: Sequence[str]
) -> list[ChatCompletionMessageParam]:
    """The prompt sees only the Query text and the top-3 passage texts (ADR 0004)."""
    results = "\n\n".join(
        f"[{rank}]\n{text}" for rank, text in enumerate(weak_hit_texts[:WEAK_HIT_COUNT], start=1)
    )
    return [
        {"role": "developer", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"<query>\n{query_text}\n</query>\n\n<results>\n{results}\n</results>",
        },
    ]


def sub_query_cache_payload(
    spec: LLMModelSpec, query_text: str, weak_hit_texts: Sequence[str]
) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "prompt_version": ESCALATION_PROMPT_VERSION,
        "reasoning_effort": spec.reasoning_effort,
        "query": query_text,
        "weak_hits": list(weak_hit_texts[:WEAK_HIT_COUNT]),
    }


def clean_sub_queries(raw: Sequence[str], query_text: str) -> tuple[str, ...]:
    """Strip, drop blanks/duplicates/restatements of the Query, and cap at three."""
    seen = {query_text.strip().casefold()}
    cleaned: list[str] = []
    for item in raw:
        text = " ".join(item.split())
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return tuple(cleaned[:MAX_SUB_QUERIES])


def plan_cost_usd(plan: SubQueryPlan, spec: LLMModelSpec) -> float:
    return calculate_llm_cost_usd(
        uncached_input_tokens=max(0, plan.input_tokens - plan.cached_input_tokens),
        cached_input_tokens=plan.cached_input_tokens,
        output_tokens=plan.output_tokens,
        model_spec=spec,
    )


class SubQueryGenerator(Protocol):
    @property
    def model_spec(self) -> LLMModelSpec: ...

    def generate(self, query_text: str, weak_hit_texts: Sequence[str]) -> SubQueryPlan: ...


_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,
)
_OUT_OF_CREDIT_CODES = frozenset({"credit_balance_exhausted", "insufficient_quota"})


class OpenAISubQueryGenerator:
    def __init__(
        self,
        model_spec: LLMModelSpec,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client = client
        self._sleep_fn = sleep_fn
        self._client_lock = threading.Lock()

    @property
    def model_spec(self) -> LLMModelSpec:
        return self._model_spec

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                resolved_key = self._api_key or os.environ.get("OPENAI_API_KEY")
                if not resolved_key:
                    raise RuntimeError(
                        "OPENAI_API_KEY is not set. Add it to your .env file or environment."
                    )
                # Retries happen here, outside the timed call, so backoff is not booked as latency.
                self._client = OpenAI(api_key=resolved_key, max_retries=0)
            return self._client

    def _timed_call(self, messages: list[ChatCompletionMessageParam]) -> tuple[Any, float]:
        client = self._get_client()
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                response = client.chat.completions.parse(
                    model=self._model_spec.model_id,
                    messages=messages,
                    response_format=SubQueryOutput,
                    max_completion_tokens=self._model_spec.max_output_tokens,
                    reasoning_effort=(
                        self._model_spec.reasoning_effort
                        if self._model_spec.reasoning_effort is not None
                        else openai.omit
                    ),
                )
                return response, (time.perf_counter() - t0) * 1000.0
            except _RETRYABLE as exc:
                # An empty account also answers 429; waiting does not help, so fail at once.
                out_of_credit = getattr(exc, "code", None) in _OUT_OF_CREDIT_CODES
                if out_of_credit or attempt >= self._model_spec.max_retries:
                    raise
                self._sleep_fn(min(30.0, 2.0**attempt))
                attempt += 1

    def generate(self, query_text: str, weak_hit_texts: Sequence[str]) -> SubQueryPlan:
        messages = build_escalation_messages(query_text, weak_hit_texts)
        try:
            response, latency_ms = self._timed_call(messages)
        except (
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
            ValidationError,
        ) as exc:
            logger.warning("Escalation LLM output unusable: %s", type(exc).__name__)
            usage = getattr(getattr(exc, "completion", None), "usage", None)
            return SubQueryPlan(
                diagnosis="",
                sub_queries=(),
                input_tokens=int(usage.prompt_tokens) if usage else 0,
                output_tokens=int(usage.completion_tokens) if usage else 0,
                fallback_used=True,
            )

        usage = response.usage
        input_tokens = int(usage.prompt_tokens) if usage else 0
        cached = (
            int(usage.prompt_tokens_details.cached_tokens or 0)
            if usage and usage.prompt_tokens_details
            else 0
        )
        parsed = response.choices[0].message.parsed if response.choices else None
        sub_queries = clean_sub_queries(parsed.sub_queries, query_text) if parsed else ()
        return SubQueryPlan(
            diagnosis=parsed.diagnosis.strip() if parsed else "",
            sub_queries=sub_queries,
            input_tokens=input_tokens,
            cached_input_tokens=min(cached, input_tokens),
            output_tokens=int(usage.completion_tokens) if usage else 0,
            latency_ms=latency_ms,
            fallback_used=len(sub_queries) < MIN_SUB_QUERIES,
        )


def create_sub_query_generator(model_spec: LLMModelSpec) -> SubQueryGenerator:
    if model_spec.provider == "openai":
        return OpenAISubQueryGenerator(model_spec)
    raise ValueError(f"Unsupported escalation LLM provider '{model_spec.provider}'")


def inspect_sub_query_cache(
    cache: ArtifactCache,
    spec: LLMModelSpec,
    requests: Sequence[tuple[str, Sequence[str]]],
) -> list[SubQueryPlan | None]:
    payloads = [sub_query_cache_payload(spec, query, hits) for query, hits in requests]
    return [
        SubQueryPlan.model_validate(entry) if entry is not None else None
        for entry in cache.get_many(SUB_QUERY_NAMESPACE, payloads)
    ]


class CachedSubQueryGenerator:
    """Calls the LLM at most once per (query, weak hits), unusable outputs included."""

    def __init__(self, generator: SubQueryGenerator, cache: ArtifactCache) -> None:
        self._generator = generator
        self._cache = cache

    def generate_many(
        self, requests: Sequence[tuple[str, Sequence[str]]]
    ) -> tuple[list[SubQueryPlan], list[SubQueryPlan]]:
        """Return plans in request order, plus the plans freshly generated by this call."""
        spec = self._generator.model_spec
        plans: list[SubQueryPlan | None] = inspect_sub_query_cache(self._cache, spec, requests)
        by_key: dict[str, list[int]] = {}
        for idx, plan in enumerate(plans):
            if plan is None:
                key = self._cache.make_key(
                    SUB_QUERY_NAMESPACE, sub_query_cache_payload(spec, *requests[idx])
                )
                by_key.setdefault(key, []).append(idx)

        fresh: list[SubQueryPlan] = []
        if by_key:
            first_error: BaseException | None = None
            with ThreadPoolExecutor(max_workers=max(1, spec.max_concurrency)) as executor:
                futures = {
                    executor.submit(self._generator.generate, *requests[idxs[0]]): idxs
                    for idxs in by_key.values()
                }
                for future in as_completed(futures):
                    try:
                        plan = future.result()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                            for pending in futures:
                                pending.cancel()
                        continue
                    fresh.append(plan)
                    idxs = futures[future]
                    # Written at once so an interrupted run resumes. Unusable outputs are stored
                    # too: re-asking on every replay would resample until the model succeeds.
                    self._cache.put(
                        SUB_QUERY_NAMESPACE,
                        sub_query_cache_payload(spec, *requests[idxs[0]]),
                        plan.model_dump(),
                    )
                    for idx in idxs:
                        plans[idx] = plan
            if first_error is not None:
                raise first_error
        return [plan for plan in plans if plan is not None], fresh


# --------------------------------------------------------------------------------------
# Candidate merge
# --------------------------------------------------------------------------------------


def merge_candidates(
    initial_ids: Sequence[str],
    sub_query_hits: Sequence[Sequence[RetrievedChunk]],
    *,
    max_size: int,
    rrf_k: int = 60,
) -> list[str]:
    """Keep the initial pool in order, then append unseen Candidates by RRF over sub-queries.

    The pool is capped at ``max_size`` so the final rerank has a fixed, comparable budget. Initial
    Candidates are never dropped.
    """
    merged = list(dict.fromkeys(initial_ids))
    known = set(merged)
    scores: dict[str, float] = {}
    for hits in sub_query_hits:
        for rank, chunk_id in enumerate(dict.fromkeys(hit.chunk_id for hit in hits), start=1):
            if chunk_id not in known:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    fresh = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return merged + fresh[: max(0, max_size - len(merged))]
