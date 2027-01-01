from __future__ import annotations

import logging
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Protocol

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field, ValidationError
from voyageai.client import Client as VoyageClient

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import TokenCounter
from contextual_retrieval.domain import (
    CandidateRationale,
    Chunk,
    Query,
    RerankDiagnostics,
    RerankResponse,
    RerankStats,
    RetrievedChunk,
)
from contextual_retrieval.embeddings import (
    call_with_voyage_retry,
    resolve_voyage_api_key,
)
from contextual_retrieval.registry import RankingPolicy, RerankerSpec

logger = logging.getLogger(__name__)

RERANK_NAMESPACE = "rerank_scores"
REASONING_RERANK_PROMPT_VERSIONS: dict[RankingPolicy, str] = {
    "up_to": "listwise-v1",
    "exact": "listwise-v2-exact",
}
_TIE_EPSILON = 1e-5
_OUTPUT_WRAPPER_OVERHEAD_TOKENS = 48
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

_REASONING_SYSTEM_PROMPT = (
    "You are a precision listwise retrieval reranker. Given a Query and numbered candidate Chunks "
    "[1..N], identify which Chunks provide the concepts, APIs, algorithms, specifications, or "
    "evidence needed to answer or solve the Query—even when surface keywords differ.\n"
    "Rules:\n"
    "1. Write a concise `reasoning_summary` (1-2 sentences) diagnosing what the Query requires.\n"
    "2. {count_rule}\n"
    "3. Assign each ranked candidate a calibrated `score` in [0.0, 1.0] (0.9-1.0 directly solves "
    "or supplies core required specification/API; 0.6-0.89 strong supporting concept/example; "
    "0.3-0.59 tangential; 0.0-0.29 weak/irrelevant) using distinct descending scores when one "
    "candidate is stronger.\n"
    "4. Give each ranked candidate a short 1-sentence `rationale` (<= 20 words)."
)


_COUNT_RULES: dict[RankingPolicy, str] = {
    "up_to": (
        "Return up to {max_ranked} unique candidate indices in `rankings`, ordered strictly from "
        "most relevant to least relevant."
    ),
    "exact": (
        "Return exactly {max_ranked} unique candidate indices in `rankings`, ordered strictly "
        "from most relevant to least relevant, even when the later ones are only weakly relevant."
    ),
}


class RankedCandidateItem(BaseModel):
    index: int
    score: float
    rationale: str


class ListwiseRerankOutput(BaseModel):
    reasoning_summary: str
    rankings: list[RankedCandidateItem]


@dataclass(frozen=True)
class ParsedListwiseResult:
    scores: list[float]
    rationales: list[str]
    reasoning_summary: str
    fallback_used: bool
    diagnostics: RerankDiagnostics = RerankDiagnostics()


class CachedRerankEntry(BaseModel):
    scores: list[float]
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_summary: str | None = None
    rationales: list[str] | None = None
    fallback_used: bool = False
    diagnostics: RerankDiagnostics | None = None


class Reranker(Protocol):
    @property
    def model_spec(self) -> RerankerSpec: ...

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse: ...


def build_reasoning_rerank_messages(
    query_text: str,
    candidate_texts: Sequence[str],
    *,
    max_ranked: int,
    ranking_policy: RankingPolicy = "up_to",
) -> list[ChatCompletionMessageParam]:
    limit = min(len(candidate_texts), max_ranked)
    numbered = "\n\n".join(
        f"[{idx}]\n{text}" for idx, text in enumerate(candidate_texts, start=1)
    )
    user_content = (
        f"<query>\n{query_text}\n</query>\n\n"
        f"<candidates count=\"{len(candidate_texts)}\">\n{numbered}\n</candidates>"
    )
    return [
        {
            "role": "developer",
            "content": _REASONING_SYSTEM_PROMPT.format(
                count_rule=_COUNT_RULES[ranking_policy].format(max_ranked=limit)
            ),
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]


def presentation_order(spec: RerankerSpec, query_text: str, candidate_count: int) -> list[int]:
    """First-stage positions in the order they are shown to the LLM."""
    order = list(range(candidate_count))
    if spec.presentation_seed is not None:
        random.Random(f"{spec.presentation_seed}:{query_text}").shuffle(order)
    return order


def _fallback_listwise_result(
    candidate_count: int,
    reason: str,
    diagnostics: RerankDiagnostics | None = None,
) -> ParsedListwiseResult:
    # Linearly decaying scores in (0, 0.5] preserve exact first-stage Candidate Pool order.
    scores = [0.5 * (candidate_count - i) / candidate_count for i in range(candidate_count)]
    return ParsedListwiseResult(
        scores=scores,
        rationales=[""] * candidate_count,
        reasoning_summary=f"Fallback to first-stage ranking ({reason}).",
        fallback_used=True,
        diagnostics=(diagnostics or RerankDiagnostics()).model_copy(
            update={"fallback_reason": reason}
        ),
    )


def parse_listwise_rerank_output(
    raw: ListwiseRerankOutput | str | None,
    candidate_count: int,
    *,
    order: Sequence[int] | None = None,
) -> ParsedListwiseResult:
    """Validate listwise LLM output into positional scores and rationales with fallback.

    ``order[i]`` is the first-stage position of the candidate shown to the LLM as ``[i + 1]``
    (identity when omitted). Candidates the LLM did not rank keep their first-stage order below
    every ranked one.
    """
    if candidate_count <= 0:
        return ParsedListwiseResult(
            scores=[],
            rationales=[],
            reasoning_summary="",
            fallback_used=False,
        )

    parsed: ListwiseRerankOutput | None
    if isinstance(raw, ListwiseRerankOutput):
        parsed = raw
    elif isinstance(raw, str):
        cleaned = raw.strip()
        fence = _CODE_FENCE_RE.match(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        if not cleaned:
            return _fallback_listwise_result(candidate_count, "empty response")
        try:
            parsed = ListwiseRerankOutput.model_validate_json(cleaned)
        except (ValidationError, ValueError):
            return _fallback_listwise_result(candidate_count, "invalid JSON schema")
    else:
        return _fallback_listwise_result(candidate_count, "missing structured output")

    seen: set[int] = set()
    valid: list[tuple[int, int, float, str]] = []
    out_of_range = duplicates = non_finite = clamped_scores = 0
    for pos, item in enumerate(parsed.rankings):
        shown = item.index - 1
        if shown < 0 or shown >= candidate_count:
            out_of_range += 1
            continue
        idx = order[shown] if order is not None else shown
        if idx in seen:
            duplicates += 1
            continue
        if not math.isfinite(item.score):
            non_finite += 1
            continue
        seen.add(idx)
        clamped = min(1.0, max(0.0, float(item.score)))
        clamped_scores += int(clamped != item.score)
        valid.append((pos, idx, clamped, item.rationale.strip()))

    diagnostics = RerankDiagnostics(
        returned_items=len(parsed.rankings),
        valid_items=len(valid),
        dropped_out_of_range=out_of_range,
        dropped_duplicates=duplicates,
        dropped_non_finite=non_finite,
        clamped_scores=clamped_scores,
        order_inversions=sum(b[2] > a[2] for a, b in zip(valid, valid[1:], strict=False)),
    )
    if not valid:
        return _fallback_listwise_result(
            candidate_count, "no valid candidate indices", diagnostics
        )

    # Sort by calibrated score, breaking equal scores by the LLM's explicit listwise rank.
    valid.sort(key=lambda entry: (-entry[2], entry[0]))

    scores = [0.0] * candidate_count
    rationales = [""] * candidate_count
    prev_score: float | None = None
    for _, idx, raw_score, rationale in valid:
        final_score = (
            prev_score - _TIE_EPSILON
            if prev_score is not None and raw_score >= prev_score
            else raw_score
        )
        scores[idx] = final_score
        rationales[idx] = rationale
        prev_score = final_score

    unranked = [i for i in range(candidate_count) if i not in seen]
    if unranked:
        min_ranked = prev_score if prev_score is not None else 0.0
        if min_ranked > 0.0:
            ceiling = min(min_ranked, 0.05)
            step = ceiling / (len(unranked) + 1)
            for pos, idx in enumerate(unranked, start=1):
                scores[idx] = ceiling - pos * step
        else:
            for pos, idx in enumerate(unranked, start=1):
                scores[idx] = min_ranked - pos * _TIE_EPSILON

    return ParsedListwiseResult(
        scores=scores,
        rationales=rationales,
        reasoning_summary=parsed.reasoning_summary.strip(),
        fallback_used=False,
        diagnostics=diagnostics,
    )


def rerank_cache_payload(
    spec: RerankerSpec,
    query_text: str,
    candidate_texts: Sequence[str],
) -> dict[str, Any]:
    if spec.provider == "openai":
        payload: dict[str, Any] = {
            "provider": spec.provider,
            "model_id": spec.model_id,
            "prompt_version": REASONING_RERANK_PROMPT_VERSIONS[spec.ranking_policy],
            "reasoning_effort": spec.reasoning_effort,
            "max_ranked_candidates": spec.max_ranked_candidates,
            "query": query_text,
            "documents": list(candidate_texts),
        }
        if spec.presentation_seed is not None:
            payload["presentation_seed"] = spec.presentation_seed
        return payload
    if spec.provider == "open_weight":
        return {
            "provider": spec.provider,
            "model_id": spec.model_id,
            "truncation": spec.truncation,
            "revision": spec.revision,
            "scoring_recipe": spec.scoring_recipe,
            "instruction": spec.instruction,
            "max_tokens_per_pair": spec.max_tokens_per_pair,
            "query": query_text,
            "documents": list(candidate_texts),
        }
    return {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "truncation": spec.truncation,
        "query": query_text,
        "documents": list(candidate_texts),
    }


def capped_pair_tokens(q_tokens: int, doc_tokens: int, spec: RerankerSpec) -> int:
    if spec.truncation:
        q_tokens = min(q_tokens, spec.max_query_tokens)
        return min(q_tokens + doc_tokens, spec.max_tokens_per_pair)
    return q_tokens + doc_tokens


def estimate_rerank_tokens(
    query_text: str,
    candidate_texts: Sequence[str],
    spec: RerankerSpec,
    token_counter: TokenCounter,
) -> int:
    """Estimate Voyage reranker billed tokens: sum_i (query_tokens + doc_i_tokens)."""
    if not candidate_texts:
        return 0
    q_tokens = token_counter(query_text)
    return sum(capped_pair_tokens(q_tokens, token_counter(text), spec) for text in candidate_texts)


def estimate_rerank_request_tokens(
    query_text: str,
    candidate_texts: Sequence[str],
    spec: RerankerSpec,
    token_counter: TokenCounter,
) -> tuple[int, int]:
    """Return projected (input_tokens, output_tokens) for a single reranker request."""
    if not candidate_texts:
        return 0, 0
    if spec.provider == "openai":
        messages = build_reasoning_rerank_messages(
            query_text,
            candidate_texts,
            max_ranked=spec.max_ranked_candidates,
            ranking_policy=spec.ranking_policy,
        )
        input_tokens = sum(
            token_counter(str(msg.get("content", ""))) for msg in messages
        )
        ranked_count = min(len(candidate_texts), spec.max_ranked_candidates)
        output_tokens = (
            spec.expected_reasoning_tokens
            + ranked_count * spec.expected_output_tokens_per_candidate
            + _OUTPUT_WRAPPER_OVERHEAD_TOKENS
        )
        return input_tokens, output_tokens
    return estimate_rerank_tokens(query_text, candidate_texts, spec, token_counter), 0


def estimate_cold_rerank_request_tokens(
    query_text: str,
    effective_n: int,
    avg_chunk_tok: int,
    spec: RerankerSpec,
    token_counter: TokenCounter,
) -> tuple[int, int]:
    """Project (input_tokens, output_tokens) when candidate chunks are not materialized yet."""
    if effective_n <= 0:
        return 0, 0
    if spec.provider == "openai":
        shell_msgs = build_reasoning_rerank_messages(
            "",
            [],
            max_ranked=min(effective_n, spec.max_ranked_candidates),
            ranking_policy=spec.ranking_policy,
        )
        shell_tok = sum(token_counter(str(m.get("content", ""))) for m in shell_msgs)
        req_in = shell_tok + token_counter(query_text) + effective_n * (avg_chunk_tok + 4)
        ranked_count = min(effective_n, spec.max_ranked_candidates)
        req_out = (
            spec.expected_reasoning_tokens
            + ranked_count * spec.expected_output_tokens_per_candidate
            + _OUTPUT_WRAPPER_OVERHEAD_TOKENS
        )
        return req_in, req_out
    pair_tok = capped_pair_tokens(token_counter(query_text), avg_chunk_tok, spec)
    return effective_n * pair_tok, 0


def _validate_top_k(top_k: int | None) -> None:
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")


def _deduplicate_candidates(candidates: Sequence[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    unique: list[Chunk] = []
    for chunk in candidates:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def _build_rerank_response(
    candidates: Sequence[Chunk],
    scores: Sequence[float],
    total_tokens: int,
    latency_ms: float,
    *,
    top_k: int | None = None,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_summary: str | None = None,
    rationales: Sequence[str] | None = None,
    fallback_used: bool = False,
    diagnostics: RerankDiagnostics | None = None,
) -> RerankResponse:
    _validate_top_k(top_k)
    if len(scores) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
        )
    if rationales is not None and len(rationales) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(rationales)} rationales for {len(candidates)} candidates"
        )

    pos_rationales = rationales if rationales is not None else [None] * len(candidates)
    # Break score ties deterministically by chunk_id so ordering never depends on backend jitter.
    ranked = sorted(
        zip(candidates, scores, pos_rationales, strict=True),
        key=lambda item: (-item[1], item[0].chunk_id),
    )
    if top_k is not None:
        ranked = ranked[:top_k]
    hits = tuple(
        RetrievedChunk(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, score=float(score))
        for chunk, score, _ in ranked
    )
    chunks = tuple(chunk for chunk, _, _ in ranked)
    ordered_rationales = (
        tuple(
            CandidateRationale(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                score=float(score),
                rationale=rat or "",
            )
            for chunk, score, rat in ranked
        )
        if rationales is not None
        else ()
    )
    return RerankResponse(
        hits=hits,
        chunks=chunks,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_summary=reasoning_summary,
        rationales=ordered_rationales,
        fallback_used=fallback_used,
        diagnostics=diagnostics,
    )


def inspect_rerank_cache(
    cache: ArtifactCache,
    spec: RerankerSpec,
    requests: Sequence[tuple[str, Sequence[str]]],
) -> list[CachedRerankEntry | None]:
    if not requests:
        return []
    payloads = [
        rerank_cache_payload(spec, query_text, doc_texts)
        for query_text, doc_texts in requests
    ]
    raw_entries = cache.get_many(RERANK_NAMESPACE, payloads)
    return [
        CachedRerankEntry.model_validate(entry) if entry is not None else None
        for entry in raw_entries
    ]


class VoyageReranker:
    def __init__(
        self,
        model_spec: RerankerSpec,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client: Any | None = client
        self._sleep_fn = sleep_fn

    @property
    def model_spec(self) -> RerankerSpec:
        return self._model_spec

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = VoyageClient(
                api_key=resolve_voyage_api_key(self._api_key),
                max_retries=1,
            )
        return self._client

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        _validate_top_k(top_k)
        unique = _deduplicate_candidates(candidates)
        if not unique:
            return RerankResponse(hits=(), chunks=(), total_tokens=0, latency_ms=0.0)
        if len(unique) > self._model_spec.max_documents:
            raise ValueError(
                f"Candidate Pool size ({len(unique)}) exceeds {self._model_spec.model_id} "
                f"max_documents ({self._model_spec.max_documents})"
            )

        doc_texts = [chunk.content for chunk in unique]
        client = self._get_client()

        # Time only the successful API round-trip so client init and retry backoff aren't cached.
        def _timed_call() -> tuple[Any, float]:
            t0 = time.perf_counter()
            resp = client.rerank(
                query=query.text,
                documents=doc_texts,
                model=self._model_spec.model_id,
                top_k=None,
                truncation=self._model_spec.truncation,
            )
            return resp, (time.perf_counter() - t0) * 1000.0

        response, latency_ms = call_with_voyage_retry(
            _timed_call,
            max_retries=self._model_spec.max_retries,
            sleep_fn=self._sleep_fn,
        )

        scores_by_idx: dict[int, float] = {}
        for item in response.results:
            idx = int(item.index)
            if idx < 0 or idx >= len(unique) or idx in scores_by_idx:
                raise RuntimeError(
                    f"Voyage rerank returned invalid or duplicate index {idx} "
                    f"for {len(unique)} candidates"
                )
            scores_by_idx[idx] = float(item.relevance_score)
        if len(scores_by_idx) != len(unique):
            raise RuntimeError(
                f"Voyage rerank returned {len(scores_by_idx)} scores for {len(unique)} candidates"
            )

        ordered_scores = [scores_by_idx[i] for i in range(len(unique))]
        return _build_rerank_response(
            unique,
            ordered_scores,
            int(response.total_tokens),
            latency_ms,
            top_k=top_k,
        )


def _extract_openai_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    raw_cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    cached_input_tokens = min(raw_cached, input_tokens)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return input_tokens, cached_input_tokens, output_tokens


def _openai_retry_delay_s(exc: BaseException, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            try:
                return max(0.05, float(ms) / 1000.0)
            except ValueError:
                pass
        sec = headers.get("retry-after")
        if sec is not None:
            try:
                return max(0.05, float(sec))
            except ValueError:
                pass
    return float(min(30.0, 1.0 * (2**attempt)))


def _call_with_openai_retry[T](
    fn: Callable[[], T],
    *,
    max_retries: int,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    retryable = (
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.InternalServerError,
    )
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except retryable as exc:
            if attempt >= max_retries:
                raise
            sleep_fn(_openai_retry_delay_s(exc, attempt))
    raise AssertionError("Unreachable retry loop exit")


class OpenAIReasoningReranker:
    def __init__(
        self,
        model_spec: RerankerSpec,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model_spec = model_spec
        self._api_key = api_key
        self._client: Any | None = client
        self._sleep_fn = sleep_fn
        self._client_lock = threading.Lock()

    @property
    def model_spec(self) -> RerankerSpec:
        return self._model_spec

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    resolved_key = self._api_key or os.environ.get("OPENAI_API_KEY")
                    if not resolved_key:
                        raise RuntimeError(
                            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
                        )
                    # Retry outside timing so 429 backoff sleeps don't inflate latency_ms.
                    self._client = OpenAI(api_key=resolved_key, max_retries=0)
        return self._client

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        _validate_top_k(top_k)
        unique = _deduplicate_candidates(candidates)
        if not unique:
            return RerankResponse(hits=(), chunks=(), total_tokens=0, latency_ms=0.0)
        if len(unique) > self._model_spec.max_documents:
            raise ValueError(
                f"Candidate Pool size ({len(unique)}) exceeds {self._model_spec.model_id} "
                f"max_documents ({self._model_spec.max_documents})"
            )

        order = presentation_order(self._model_spec, query.text, len(unique))
        messages = build_reasoning_rerank_messages(
            query.text,
            [unique[i].content for i in order],
            max_ranked=self._model_spec.max_ranked_candidates,
            ranking_policy=self._model_spec.ranking_policy,
        )
        client = self._get_client()

        def _timed_call() -> tuple[Any, float]:
            t0 = time.perf_counter()
            resp = client.chat.completions.parse(
                model=self._model_spec.model_id,
                messages=messages,
                response_format=ListwiseRerankOutput,
                max_completion_tokens=self._model_spec.max_output_tokens,
                reasoning_effort=(
                    self._model_spec.reasoning_effort
                    if self._model_spec.reasoning_effort is not None
                    else openai.omit
                ),
            )
            return resp, (time.perf_counter() - t0) * 1000.0

        t_attempt = time.perf_counter()
        try:
            response, latency_ms = _call_with_openai_retry(
                _timed_call,
                max_retries=self._model_spec.max_retries,
                sleep_fn=self._sleep_fn,
            )
        except (
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
            ValidationError,
            ValueError,
        ) as exc:
            latency_ms = (time.perf_counter() - t_attempt) * 1000.0
            in_tok, cached_in, out_tok = _extract_openai_usage(getattr(exc, "completion", None))
            logger.warning(
                "Reasoning reranker '%s' malformed/truncated for query '%s': %s",
                self._model_spec.model_id,
                query.query_id,
                exc,
            )
            fallback = _fallback_listwise_result(len(unique), type(exc).__name__)
            return _build_rerank_response(
                unique,
                fallback.scores,
                in_tok + out_tok,
                latency_ms,
                top_k=top_k,
                input_tokens=in_tok,
                cached_input_tokens=cached_in,
                output_tokens=out_tok,
                reasoning_summary=fallback.reasoning_summary,
                rationales=fallback.rationales,
                fallback_used=True,
                diagnostics=fallback.diagnostics,
            )

        in_tok, cached_in, out_tok = _extract_openai_usage(response)
        choices = getattr(response, "choices", None) or []
        if not choices:
            logger.warning(
                "Reasoning reranker '%s' returned no choices for query '%s'",
                self._model_spec.model_id,
                query.query_id,
            )
            parsed_res = _fallback_listwise_result(len(unique), "no choices")
        else:
            message = choices[0].message
            refusal = getattr(message, "refusal", None)
            if refusal:
                logger.warning(
                    "Reasoning reranker '%s' refused query '%s': %s",
                    self._model_spec.model_id,
                    query.query_id,
                    refusal,
                )
                parsed_res = _fallback_listwise_result(len(unique), "model refusal")
            else:
                structured = getattr(message, "parsed", None)
                raw_payload: ListwiseRerankOutput | str | None = (
                    structured
                    if isinstance(structured, ListwiseRerankOutput)
                    else getattr(message, "content", None)
                )
                parsed_res = parse_listwise_rerank_output(
                    raw_payload, len(unique), order=order
                )
                if parsed_res.fallback_used:
                    logger.warning(
                        "Reasoning reranker '%s' fell back on query '%s': %s",
                        self._model_spec.model_id,
                        query.query_id,
                        parsed_res.reasoning_summary,
                    )

        return _build_rerank_response(
            unique,
            parsed_res.scores,
            in_tok + out_tok,
            latency_ms,
            top_k=top_k,
            input_tokens=in_tok,
            cached_input_tokens=cached_in,
            output_tokens=out_tok,
            reasoning_summary=parsed_res.reasoning_summary,
            rationales=parsed_res.rationales,
            fallback_used=parsed_res.fallback_used,
            diagnostics=parsed_res.diagnostics,
        )


def create_reranker(model_spec: RerankerSpec) -> Reranker:
    if model_spec.provider == "voyage":
        return VoyageReranker(model_spec)
    if model_spec.provider == "openai":
        return OpenAIReasoningReranker(model_spec)
    if model_spec.provider == "open_weight":
        from contextual_retrieval.offload import OffloadedReranker

        return OffloadedReranker(model_spec)
    raise ValueError(f"Unsupported reranker provider '{model_spec.provider}'")


class CachedReranker:
    def __init__(self, reranker: Reranker, cache: ArtifactCache) -> None:
        self._reranker = reranker
        self._cache = cache

    @property
    def model_spec(self) -> RerankerSpec:
        return self._reranker.model_spec

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse:
        response, _ = self.rerank_with_stats(query, candidates, top_k=top_k)
        return response

    def _response_to_entry(
        self,
        unique: Sequence[Chunk],
        full_response: RerankResponse,
    ) -> CachedRerankEntry:
        score_by_chunk = {hit.chunk_id: hit.score for hit in full_response.hits}
        if len(score_by_chunk) != len(unique):
            raise RuntimeError(
                f"Reranker returned {len(score_by_chunk)} unique chunks for {len(unique)} inputs"
            )
        positional_scores = [score_by_chunk[chunk.chunk_id] for chunk in unique]
        positional_rationales: list[str] | None = None
        if full_response.rationales:
            rat_by_chunk = {r.chunk_id: r.rationale for r in full_response.rationales}
            positional_rationales = [rat_by_chunk.get(chunk.chunk_id, "") for chunk in unique]

        return CachedRerankEntry(
            scores=positional_scores,
            total_tokens=full_response.total_tokens,
            latency_ms=full_response.latency_ms,
            input_tokens=full_response.input_tokens,
            cached_input_tokens=full_response.cached_input_tokens,
            output_tokens=full_response.output_tokens,
            reasoning_summary=full_response.reasoning_summary,
            rationales=positional_rationales,
            fallback_used=full_response.fallback_used,
            diagnostics=full_response.diagnostics,
        )

    def _store_entry_if_valid(
        self,
        payload: dict[str, Any],
        entry: CachedRerankEntry,
    ) -> None:
        # Never persist fallback outputs so transient malformed responses don't poison the cache.
        if not entry.fallback_used:
            self._cache.put(RERANK_NAMESPACE, payload, entry.model_dump())

    def _entry_to_response_and_stats(
        self,
        unique: Sequence[Chunk],
        entry: CachedRerankEntry,
        *,
        cache_hit: bool,
        top_k: int | None,
    ) -> tuple[RerankResponse, RerankStats]:
        spec = self._reranker.model_spec
        response = _build_rerank_response(
            unique,
            entry.scores,
            entry.total_tokens,
            entry.latency_ms,
            top_k=top_k,
            input_tokens=entry.input_tokens,
            cached_input_tokens=entry.cached_input_tokens,
            output_tokens=entry.output_tokens,
            reasoning_summary=entry.reasoning_summary,
            rationales=entry.rationales,
            fallback_used=entry.fallback_used,
            diagnostics=entry.diagnostics,
        )
        cost = spec.calculate_cost_usd(
            total_tokens=entry.total_tokens,
            input_tokens=entry.input_tokens,
            cached_input_tokens=entry.cached_input_tokens,
            output_tokens=entry.output_tokens,
        )
        fb = 1 if entry.fallback_used else 0
        repaired = int(entry.diagnostics is not None and entry.diagnostics.repaired)
        stats = (
            RerankStats(
                model_id=spec.model_id,
                cache_hits=1,
                total_tokens=entry.total_tokens,
                input_tokens=entry.input_tokens,
                cached_input_tokens=entry.cached_input_tokens,
                output_tokens=entry.output_tokens,
                fallback_calls=fb,
                repaired_calls=repaired,
                estimated_cost_usd=cost,
            )
            if cache_hit
            else RerankStats(
                model_id=spec.model_id,
                cache_misses=1,
                external_calls=1,
                total_tokens=entry.total_tokens,
                uncached_tokens=entry.total_tokens,
                input_tokens=entry.input_tokens,
                cached_input_tokens=entry.cached_input_tokens,
                output_tokens=entry.output_tokens,
                fallback_calls=fb,
                repaired_calls=repaired,
                estimated_cost_usd=cost,
                actual_run_cost_usd=cost,
            )
        )
        return response, stats

    def rerank_with_stats(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> tuple[RerankResponse, RerankStats]:
        responses, stats = self.rerank_many_with_stats([(query, candidates)], top_k=top_k)
        return responses[0], stats

    def rerank_many_with_stats(
        self,
        requests: Sequence[tuple[Query, Sequence[Chunk]]],
        *,
        top_k: int | None = None,
    ) -> tuple[list[RerankResponse], RerankStats]:
        """Rerank a batch with batched SQLite lookup, optional concurrency, and safe writes."""
        _validate_top_k(top_k)
        spec = self._reranker.model_spec
        total_stats = RerankStats(model_id=spec.model_id)
        if not requests:
            return [], total_stats

        deduped: list[list[Chunk]] = [_deduplicate_candidates(cands) for _, cands in requests]
        non_empty_indices = [idx for idx, u in enumerate(deduped) if u]
        prefetched_raw = inspect_rerank_cache(
            self._cache,
            spec,
            [
                (requests[idx][0].text, [c.content for c in deduped[idx]])
                for idx in non_empty_indices
            ],
        )

        cached_by_key: dict[str, CachedRerankEntry] = {}
        payloads_by_idx: dict[int, tuple[str, dict[str, Any]]] = {}
        unique_misses: list[tuple[str, dict[str, Any], Query, list[Chunk]]] = []
        scheduled_miss_keys: set[str] = set()

        for idx, entry in zip(non_empty_indices, prefetched_raw, strict=True):
            payload = rerank_cache_payload(
                spec,
                requests[idx][0].text,
                [c.content for c in deduped[idx]],
            )
            key = self._cache.make_key(RERANK_NAMESPACE, payload)
            payloads_by_idx[idx] = (key, payload)
            if entry is not None:
                cached_by_key[key] = entry
            elif key not in scheduled_miss_keys:
                scheduled_miss_keys.add(key)
                unique_misses.append((key, payload, requests[idx][0], deduped[idx]))

        computed_by_key: dict[str, CachedRerankEntry] = {}
        concurrency = max(1, spec.max_concurrency)
        if concurrency > 1 and len(unique_misses) > 1:
            in_flight: dict[
                Future[RerankResponse],
                tuple[str, dict[str, Any], list[Chunk]],
            ] = {}
            miss_iter = iter(unique_misses)
            first_error: BaseException | None = None
            with ThreadPoolExecutor(max_workers=min(concurrency, len(unique_misses))) as executor:
                while first_error is None or in_flight:
                    while first_error is None and len(in_flight) < concurrency:
                        nxt = next(miss_iter, None)
                        if nxt is None:
                            break
                        key, payload, query, unique = nxt
                        fut = executor.submit(self._reranker.rerank, query, unique, top_k=None)
                        in_flight[fut] = (key, payload, unique)
                    if not in_flight:
                        break
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        key, payload, unique = in_flight.pop(fut)
                        try:
                            full_resp = fut.result()
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
                                for pending in list(in_flight):
                                    if pending.cancel():
                                        in_flight.pop(pending, None)
                            continue
                        entry = self._response_to_entry(unique, full_resp)
                        self._store_entry_if_valid(payload, entry)
                        computed_by_key[key] = entry
            if first_error is not None:
                raise first_error
        else:
            for key, payload, query, unique in unique_misses:
                full_resp = self._reranker.rerank(query, unique, top_k=None)
                entry = self._response_to_entry(unique, full_resp)
                self._store_entry_if_valid(payload, entry)
                computed_by_key[key] = entry

        seen_computed: set[str] = set()
        responses: list[RerankResponse] = []
        for idx, _ in enumerate(requests):
            unique = deduped[idx]
            if not unique:
                responses.append(RerankResponse(hits=(), chunks=(), total_tokens=0, latency_ms=0.0))
                continue
            key, _ = payloads_by_idx[idx]
            if key in cached_by_key:
                resp, call_stats = self._entry_to_response_and_stats(
                    unique, cached_by_key[key], cache_hit=True, top_k=top_k
                )
            else:
                entry = computed_by_key[key]
                is_first_miss = key not in seen_computed
                seen_computed.add(key)
                resp, call_stats = self._entry_to_response_and_stats(
                    unique, entry, cache_hit=not is_first_miss, top_k=top_k
                )
            responses.append(resp)
            total_stats = total_stats.combine(call_stats)
        return responses, total_stats
