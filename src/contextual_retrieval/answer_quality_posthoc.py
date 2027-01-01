"""Post hoc checks on the recorded answer-quality run (offline, no API calls).

These were added after reading the verdicts, so they are diagnostics of the judge and not results
about the arms. They ask: does the judge give the same code the same score, does it notice one
compile error that can be detected mechanically, and can faithfulness rise while the code stays put?

Run with ``python -m contextual_retrieval.answer_quality_posthoc``.
"""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

from contextual_retrieval.answer_quality import ARMS, AnswerQualityResult, QueryComparison
from contextual_retrieval.answer_quality_cli import RESULT_FILE
from contextual_retrieval.registry import load_registry

OUTPUT_FILE = "answer_quality_v0-vs-v5_posthoc.json"
_CODE_BLOCK = re.compile(r"```[a-z]*\n(.*?)```", re.DOTALL)
_COMMENT = re.compile(r"//[^\n]*")


def code_of(answer: str) -> str | None:
    """All code blocks without comments and with whitespace collapsed; None if there are none."""
    blocks = _CODE_BLOCK.findall(answer)
    return " ".join(_COMMENT.sub("", "\n".join(blocks)).split()) if blocks else None


def has_unhandled_partial_call(code: str) -> bool:
    """A Pony function that makes a partial call but neither catches nor declares the error.

    Pony rejects this at compile time. Conservative: any ``try`` or any partial signature in the
    code counts as handled, so this is a lower bound on such errors.
    """
    calls = ")?" in code
    return "fun " in code and calls and not re.search(r"\btry\b|\?\s*=>", code)


def _pony_rows(result: AnswerQualityResult) -> list[QueryComparison]:
    return [row for row in result.per_query if row.slice_id == "reasoning-official"]


def posthoc_checks(result: AnswerQualityResult) -> dict[str, Any]:
    rows = _pony_rows(result)
    same_code: list[dict[str, Any]] = []
    unhandled: dict[str, dict[str, Any]] = {
        arm: {"answers": 0, "unhandled": 0, "query_ids": [], "scores": []} for arm in ARMS
    }
    flagged: dict[tuple[str, str], int] = {}
    v5_v0: list[dict[str, Any]] = []
    for row in rows:
        codes = {arm: code_of(row.arms[arm].answer) for arm in ARMS}
        for a, b in combinations(ARMS, 2):
            x, y = row.arms[a], row.arms[b]
            # Byte-identical answers share one judgment and say nothing about consistency.
            if codes[a] is None or codes[a] != codes[b] or x.answer == y.answer:
                continue
            same_code.append(
                {
                    "query_id": row.query_id,
                    "a": a,
                    "b": b,
                    "score_a": x.correctness[0].score,
                    "score_b": y.correctness[0].score,
                }
            )
        if codes["v5"] is not None and codes["v5"] == codes["v0"]:
            v5_v0.append(
                {
                    "query_id": row.query_id,
                    "samples": row.samples,
                    "faithfulness_v5": row.arms["v5"].faithfulness[0].score,
                    "faithfulness_v0": row.arms["v0"].faithfulness[0].score,
                }
            )
        for arm in ARMS:
            code = codes[arm]
            if code is None:
                continue
            entry = unhandled[arm]
            entry["answers"] += 1
            if has_unhandled_partial_call(code):
                score = row.arms[arm].correctness[0].score
                entry["unhandled"] += 1
                entry["query_ids"].append(row.query_id)
                entry["scores"].append(score)
                if score is not None:
                    flagged[(row.query_id, row.arms[arm].answer)] = score
    gaps = [
        abs(p["score_a"] - p["score_b"])
        for p in same_code
        if p["score_a"] is not None and p["score_b"] is not None
    ]
    faith = [p["faithfulness_v5"] - p["faithfulness_v0"] for p in v5_v0]
    return {
        "source": RESULT_FILE,
        "slice_id": "reasoning-official",
        "queries": len(rows),
        "note": "Post hoc diagnostics, first judge pass, hard and control samples together.",
        "same_code_different_text": {
            "pairs": len(gaps),
            "equal_score": sum(g == 0 for g in gaps),
            "gap_of_two_or_more": sum(g >= 2 for g in gaps),
            "details": same_code,
        },
        "unhandled_partial_call": {
            "by_arm": unhandled,
            "distinct_answers": len(flagged),
            "scored_5_by_judge": sum(s == 5 for s in flagged.values()),
            "scored_4_or_5_by_judge": sum(s >= 4 for s in flagged.values()),
        },
        "v5_and_v0_same_code": {
            "queries": len(v5_v0),
            "faithfulness_mean_diff": sum(faith) / len(faith) if faith else None,
            "v5_higher": sum(f > 0 for f in faith),
            "v0_higher": sum(f < 0 for f in faith),
            "details": v5_v0,
        },
    }


def main() -> None:
    registry = load_registry()
    results_dir: Path = registry.resolve_path(registry.paths.results_dir)
    result = AnswerQualityResult.model_validate_json(
        (results_dir / RESULT_FILE).read_text("utf-8")
    )
    target = results_dir / OUTPUT_FILE
    target.write_text(json.dumps(posthoc_checks(result), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
