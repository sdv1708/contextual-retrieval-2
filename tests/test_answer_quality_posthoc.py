from __future__ import annotations

from contextual_retrieval.answer_quality import AnswerQualityResult
from contextual_retrieval.answer_quality_cli import RESULT_FILE
from contextual_retrieval.answer_quality_posthoc import (
    code_of,
    has_unhandled_partial_call,
    posthoc_checks,
)
from contextual_retrieval.registry import load_registry


def test_code_of_ignores_prose_comments_and_layout() -> None:
    one = "```pony\nfun f() =>\n  1 // one\n```\nExplained."
    two = "Text first.\n```pony\nfun f() =>\n    1\n```"
    assert code_of(one) == code_of(two) == "fun f() => 1"
    assert code_of("no code") is None


def test_unhandled_partial_call_is_conservative() -> None:
    assert has_unhandled_partial_call("fun f(a: Array[I32]): I32 => a(0)?")
    assert not has_unhandled_partial_call("fun f(a: Array[I32]): I32 ? => a(0)?")
    assert not has_unhandled_partial_call("fun f(a: Array[I32]): I32 => try a(0)? else 0 end")
    assert not has_unhandled_partial_call("fun f(a: I32): I32 => a + 1")
    assert not has_unhandled_partial_call("arr.pop()?")  # a fragment; its context is unknown


def test_committed_record_is_complete_and_consistent() -> None:
    registry = load_registry()
    results_dir = registry.resolve_path(registry.paths.results_dir)
    text = (results_dir / RESULT_FILE).read_text("utf-8")
    result = AnswerQualityResult.model_validate_json(text)
    assert sum("hard" in row.samples for row in result.per_query) == 30
    assert sum("control" in row.samples for row in result.per_query) == 30
    primary = next(c for c in result.comparisons if c.primary)
    assert (primary.a, primary.b) == ("v5", "v0")
    hard = [row for row in result.per_query if "hard" in row.samples]
    wins = 0
    for row in hard:
        v5, v0 = (row.arms[arm].correctness[0].score for arm in ("v5", "v0"))
        assert v5 is not None and v0 is not None
        wins += v5 > v0
    assert wins == primary.wins
    checks = posthoc_checks(result)
    assert checks["unhandled_partial_call"]["distinct_answers"] > 0
