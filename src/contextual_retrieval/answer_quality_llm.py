"""Artifact-cached LLM calls for the answer-quality check (generation and judging).

A request is identified by its full messages, model settings and ``purpose`` tags. Nothing in it
names the retrieval arm, so the model never sees one and equal inputs share one cached output.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.contextualize import TokenCounter, calculate_llm_cost_usd
from contextual_retrieval.escalation import _OUT_OF_CREDIT_CODES, _RETRYABLE
from contextual_retrieval.registry import LLMModelSpec

NAMESPACE = "answer_quality"
Message = dict[str, str]


@dataclass(frozen=True)
class LLMRequest:
    spec: LLMModelSpec
    system: str
    user: str
    prompt_version: str
    schema: type[BaseModel] | None = None
    judge_pass: int = 0  # distinguishes repeated judgments of the same input

    def messages(self) -> list[Message]:
        return [
            {"role": "developer", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def cache_payload(self) -> dict[str, Any]:
        return {
            "provider": self.spec.provider,
            "model_id": self.spec.model_id,
            "reasoning_effort": self.spec.reasoning_effort,
            "temperature": self.spec.temperature,
            "max_output_tokens": self.spec.max_output_tokens,
            "prompt_version": self.prompt_version,
            "schema": self.schema.__name__ if self.schema else None,
            "judge_pass": self.judge_pass,
            "messages": self.messages(),
        }

    @property
    def key(self) -> str:
        return ArtifactCache.make_key(NAMESPACE, self.cache_payload())


class LLMOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    finish_reason: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def cost_usd(self, spec: LLMModelSpec) -> float:
        return calculate_llm_cost_usd(
            uncached_input_tokens=max(0, self.input_tokens - self.cached_input_tokens),
            cached_input_tokens=self.cached_input_tokens,
            output_tokens=self.output_tokens,
            model_spec=spec,
        )


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMOutput: ...


class OpenAIClient:
    def __init__(
        self, *, client: Any | None = None, sleep_fn: Callable[[float], None] = time.sleep
    ) -> None:
        self._client = client
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                if not os.environ.get("OPENAI_API_KEY"):
                    raise RuntimeError(
                        "OPENAI_API_KEY is not set. Add it to your .env file or environment."
                    )
                self._client = OpenAI(max_retries=0)
            return self._client

    def _call(self, request: LLMRequest) -> Any:
        completions = self._get_client().chat.completions
        spec = request.spec
        kwargs: dict[str, Any] = {
            "model": spec.model_id,
            "messages": request.messages(),
            "max_completion_tokens": spec.max_output_tokens,
        }
        if spec.reasoning_effort is not None:
            kwargs["reasoning_effort"] = spec.reasoning_effort
        if spec.temperature is not None:
            kwargs["temperature"] = spec.temperature
        if request.schema is None:
            return completions.create(**kwargs)
        return completions.parse(response_format=request.schema, **kwargs)

    def complete(self, request: LLMRequest) -> LLMOutput:
        attempt = 0
        while True:
            try:
                response = self._call(request)
                break
            except _RETRYABLE as exc:
                out_of_credit = getattr(exc, "code", None) in _OUT_OF_CREDIT_CODES
                if out_of_credit or attempt >= request.spec.max_retries:
                    raise
                self._sleep_fn(min(30.0, 2.0**attempt))
                attempt += 1
            except (openai.LengthFinishReasonError, ValidationError) as exc:
                # Kept as an unusable output, so that it is counted and not silently resampled.
                completion = getattr(exc, "completion", None)
                if completion is None:
                    return LLMOutput(text="", finish_reason="unparseable")
                response = completion
                break
        choice, usage = response.choices[0], response.usage
        details = usage.prompt_tokens_details if usage else None
        return LLMOutput(
            text=choice.message.content or "",
            finish_reason=str(choice.finish_reason),
            input_tokens=int(usage.prompt_tokens) if usage else 0,
            cached_input_tokens=int(details.cached_tokens or 0) if details else 0,
            output_tokens=int(usage.completion_tokens) if usage else 0,
        )


@dataclass
class CallStats:
    external_calls: int = 0
    cache_hits: int = 0
    actual_cost_usd: float = 0.0
    calls_by_kind: dict[str, int] = field(default_factory=dict)
    cost_by_kind: dict[str, float] = field(default_factory=dict)

    def add_call(self, request: LLMRequest, cost: float) -> None:
        kind = request.prompt_version
        self.external_calls += 1
        self.actual_cost_usd += cost
        self.calls_by_kind[kind] = self.calls_by_kind.get(kind, 0) + 1
        self.cost_by_kind[kind] = self.cost_by_kind.get(kind, 0.0) + cost


class Completer(Protocol):
    """Answers a batch of requests; either the cached API path or the dry-run projector."""

    stats: CallStats

    def complete_many(self, requests: Sequence[LLMRequest]) -> list[LLMOutput]: ...


def _load_cached(
    cache: ArtifactCache, requests: Sequence[LLMRequest]
) -> tuple[dict[str, LLMOutput], dict[str, LLMRequest]]:
    unique = {request.key: request for request in requests}
    entries = cache.get_many(NAMESPACE, [r.cache_payload() for r in unique.values()])
    found = {
        key: LLMOutput.model_validate(entry)
        for key, entry in zip(unique, entries, strict=True)
        if entry is not None
    }
    return found, {key: req for key, req in unique.items() if key not in found}


class CachedCompleter:
    """Calls the API at most once per distinct request and stores each output immediately."""

    def __init__(
        self, client: LLMClient, cache: ArtifactCache, *, max_cost_usd: float | None = None
    ) -> None:
        self._client = client
        self._cache = cache
        self._max_cost_usd = max_cost_usd
        self.stats = CallStats()

    def complete_many(self, requests: Sequence[LLMRequest]) -> list[LLMOutput]:
        found, missing = _load_cached(self._cache, requests)
        self.stats.cache_hits += len(found)
        if missing:
            workers = min(request.spec.max_concurrency for request in missing.values())
            first_error: BaseException | None = None
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                futures = {
                    executor.submit(self._client.complete, request): (key, request)
                    for key, request in missing.items()
                }
                for future in as_completed(futures):
                    if future.cancelled():
                        continue
                    key, request = futures[future]
                    try:
                        output = future.result()
                    except BaseException as exc:
                        first_error = first_error or exc
                        for pending in futures:
                            pending.cancel()
                        continue
                    found[key] = output
                    self._cache.put(NAMESPACE, request.cache_payload(), output.model_dump())
                    self.stats.add_call(request, output.cost_usd(request.spec))
                    spent = self.stats.actual_cost_usd
                    if self._max_cost_usd is not None and spent > self._max_cost_usd:
                        first_error = first_error or RuntimeError(
                            f"Spend cap reached: ${spent:.4f} > ${self._max_cost_usd:.2f}"
                        )
                        for pending in futures:
                            pending.cancel()
            if first_error is not None:
                raise first_error
        return [found[request.key] for request in requests]


class DryRunCompleter:
    """Returns cached outputs, and for the rest books a projected cost and a placeholder."""

    def __init__(self, cache: ArtifactCache, counter: TokenCounter) -> None:
        self._cache = cache
        self._counter = counter
        self.stats = CallStats()

    def complete_many(self, requests: Sequence[LLMRequest]) -> list[LLMOutput]:
        found, missing = _load_cached(self._cache, requests)
        self.stats.cache_hits += len(found)
        for key, request in missing.items():
            # The key keeps placeholders distinct, so later judge requests are not merged.
            output = LLMOutput(
                text=f"{key}" + " word" * request.spec.expected_output_tokens,
                finish_reason="dry_run",
                input_tokens=self._counter(request.system) + self._counter(request.user),
                output_tokens=request.spec.expected_output_tokens,
            )
            self.stats.add_call(request, output.cost_usd(request.spec))
            found[key] = output
        return [found[request.key] for request in requests]
