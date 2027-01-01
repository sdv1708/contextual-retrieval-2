"""Malformed-output accounting and the presentation-order (position bias) probe of Stage V4b."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from contextual_retrieval.cache import ArtifactCache
from contextual_retrieval.domain import Chunk, Query
from contextual_retrieval.registry import RerankerSpec
from contextual_retrieval.reranker import (
    CachedReranker,
    OpenAIReasoningReranker,
    build_reasoning_rerank_messages,
    parse_listwise_rerank_output,
    presentation_order,
    rerank_cache_payload,
)


def _spec(**overrides: Any) -> RerankerSpec:
    base: dict[str, Any] = {
        "provider": "openai",
        "model_id": "fake-llm",
        "input_cost_per_million_tokens_usd": 1.0,
        "output_cost_per_million_tokens_usd": 1.0,
        "max_ranked_candidates": 20,
    }
    return RerankerSpec.model_validate({**base, **overrides})


def _payload(items: list[tuple[int, float]]) -> str:
    return json.dumps(
        {
            "reasoning_summary": "why",
            "rankings": [{"index": i, "score": s, "rationale": f"r{i}"} for i, s in items],
        }
    )


class _FakeClient:
    """Answers through ``respond(user_prompt) -> JSON content`` and records prompts."""

    def __init__(self, respond: Any) -> None:
        self.prompts: list[str] = []
        self._respond = respond
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs: Any) -> Any:
        prompt = kwargs["messages"][1]["content"]
        self.prompts.append(prompt)
        message = SimpleNamespace(parsed=None, refusal=None, content=self._respond(prompt))
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"c{i:02d}", doc_id=f"d{i}", original_index=0, content=f"passage-{i:02d}")
        for i in range(n)
    ]


_QUERY = Query(query_id="q", text="find it", golden_relevance_units=("c00",))


def test_diagnostics_count_every_repair() -> None:
    parsed = parse_listwise_rerank_output(
        _payload([(0, 0.9), (2, 0.5), (1, 0.8), (2, 0.4), (3, 1.5), (9, 0.1)]), 4
    )
    d = parsed.diagnostics
    assert (d.returned_items, d.valid_items) == (6, 3)
    assert (d.dropped_out_of_range, d.dropped_duplicates, d.clamped_scores) == (2, 1, 1)
    assert d.order_inversions == 2
    assert d.repaired and d.fallback_reason is None

    clean = parse_listwise_rerank_output(_payload([(2, 0.9), (1, 0.8)]), 4).diagnostics
    assert not clean.repaired
    assert clean.order_inversions == 0


def test_fallback_keeps_first_stage_order_and_records_reason() -> None:
    parsed = parse_listwise_rerank_output(_payload([(7, 0.9)]), 3)
    assert parsed.fallback_used
    assert parsed.scores == sorted(parsed.scores, reverse=True)
    assert parsed.diagnostics.fallback_reason == "no valid candidate indices"
    assert parsed.diagnostics.dropped_out_of_range == 1
    assert not parsed.diagnostics.repaired


def test_presentation_order_is_identity_by_default_and_seeded_otherwise() -> None:
    assert presentation_order(_spec(), "q", 30) == list(range(30))
    one = presentation_order(_spec(presentation_seed=1), "q", 30)
    assert sorted(one) == list(range(30))
    assert one != list(range(30))
    assert one == presentation_order(_spec(presentation_seed=1), "q", 30)
    assert one != presentation_order(_spec(presentation_seed=2), "q", 30)
    assert "presentation_seed" not in rerank_cache_payload(_spec(), "q", ["a"])
    assert rerank_cache_payload(_spec(presentation_seed=1), "q", ["a"])["presentation_seed"] == 1


@pytest.mark.parametrize("seed", [None, 1])
def test_depth_50_shows_all_candidates_and_maps_indices_back(seed: int | None) -> None:
    def respond(prompt: str) -> str:
        shown = re.findall(r"\[(\d+)\]\npassage-(\d+)", prompt)
        position = {int(passage): int(index) for index, passage in shown}
        return _payload([(position[47], 0.9), (position[3], 0.8)])

    client = _FakeClient(respond)
    reranker = OpenAIReasoningReranker(_spec(presentation_seed=seed), client=client)
    response = reranker.rerank(_QUERY, _chunks(50))

    assert len(client.prompts) == 1
    assert all(f"passage-{i:02d}" in client.prompts[0] for i in range(50))
    ranked = [hit.chunk_id for hit in response.hits]
    # Ranked candidates first, then everything unranked in first-stage order, shuffled or not.
    rest = [f"c{i:02d}" for i in range(50) if i not in (47, 3)]
    assert ranked == ["c47", "c03", *rest]
    assert all(r.rationale for r in response.rationales[:2])
    assert not any(r.rationale for r in response.rationales[2:])


def test_diagnostics_survive_cache_replay(tmp_path: Path) -> None:
    client = _FakeClient(lambda _prompt: _payload([(3, 0.9), (3, 0.8), (1, 0.7)]))
    with ArtifactCache(tmp_path / "cache.sqlite3") as cache:
        cached = CachedReranker(OpenAIReasoningReranker(_spec(), client=client), cache)
        first, stats = cached.rerank_with_stats(_QUERY, _chunks(3))
        replay, replay_stats = cached.rerank_with_stats(_QUERY, _chunks(3))
    assert len(client.prompts) == 1
    assert replay == first
    assert replay.diagnostics is not None
    assert replay.diagnostics.dropped_duplicates == 1
    assert stats.repaired_calls == replay_stats.repaired_calls == 1
    assert replay_stats.actual_run_cost_usd == 0.0


def test_exact_policy_changes_only_the_count_rule_and_the_cache_key() -> None:
    up_to = build_reasoning_rerank_messages("q", ["a"] * 50, max_ranked=20)
    exact = build_reasoning_rerank_messages(
        "q", ["a"] * 50, max_ranked=20, ranking_policy="exact"
    )
    assert up_to[1] == exact[1]
    before = str(up_to[0].get("content")).splitlines()
    after = str(exact[0].get("content")).splitlines()
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert len(changed) == 1
    assert changed[0][0].startswith("2. Return up to 20 ")
    assert changed[0][1].startswith("2. Return exactly 20 ")

    plain = rerank_cache_payload(_spec(), "q", ["a"])
    assert plain["prompt_version"] == "listwise-v1"
    full = rerank_cache_payload(_spec(ranking_policy="exact"), "q", ["a"])
    assert full["prompt_version"] == "listwise-v2-exact"
