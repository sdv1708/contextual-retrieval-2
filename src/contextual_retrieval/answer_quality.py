"""End-to-end answer-quality check: does better retrieval give better answers? (ticket #12)

Contexts come from committed run records, so every arm's top-k is the one already scored there.
One generator answers each sampled Query once per arm. A different model then judges the answers
without being told which arm produced them, or that several arms exist.

The sampler, prompts and comparisons below were fixed before any sampled Query was answered.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ValidationError
from scipy.stats import binomtest

from contextual_retrieval.analysis import DEFAULT_SEED, bootstrap_mean_ci, split_dev_test
from contextual_retrieval.answer_quality_llm import Completer, LLMOutput, LLMRequest
from contextual_retrieval.domain import BenchmarkSlice, QueryEvaluation, RunResult
from contextual_retrieval.registry import LLMModelSpec, RegistryConfig
from contextual_retrieval.slices import _read_tabular_rows, load_benchmark_slice

ArmName = Literal["none", "v0", "rerank", "v5", "oracle"]
Metric = Literal["correctness", "faithfulness"]
ARMS: tuple[ArmName, ...] = ("none", "v0", "rerank", "v5", "oracle")
METRICS: tuple[Metric, ...] = ("correctness", "faithfulness")
# The first pair is the primary comparison; the others are descriptive.
COMPARISONS: tuple[tuple[ArmName, ArmName], ...] = (
    ("v5", "v0"),
    ("rerank", "v0"),
    ("v5", "rerank"),
    ("v0", "none"),
    ("v5", "none"),
    ("oracle", "none"),
    ("oracle", "v5"),
)
PREFERENCE_PAIRS: tuple[tuple[ArmName, ArmName], ...] = (("v5", "v0"), ("v5", "rerank"))

CORRECTNESS_LABELS = {
    "reference": "correctness against the benchmark's reference answer",
    "gold_passages": "judge-assessed correctness without a reference answer",
}


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordArm:
    """One ranking inside a committed run record."""

    file: str
    description: str
    mode: str | None = None  # None: the record's top-level ranking
    label: str | None = None

    def rows(self, results_dir: Path) -> dict[str, QueryEvaluation]:
        record = RunResult.model_validate_json((results_dir / self.file).read_text("utf-8"))
        if self.mode is None:
            rows = record.per_query
        else:
            matches = [
                m
                for m in record.mode_comparisons or ()
                if m.mode == self.mode and (self.label is None or m.label == self.label)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{self.file}: expected one '{self.mode}/{self.label}' mode, "
                    f"found {len(matches)}"
                )
            rows = matches[0].per_query
        return {row.query_id: row for row in rows}


@dataclass(frozen=True)
class SlicePlan:
    slice_id: str
    sample_size: int
    hardness: RecordArm
    v0: RecordArm
    rerank: RecordArm
    v5: RecordArm

    def arm(self, name: ArmName) -> RecordArm | None:
        return {"v0": self.v0, "rerank": self.rerank, "v5": self.v5}.get(name)


DEFAULT_PLANS: tuple[SlicePlan, ...] = (
    SlicePlan(
        slice_id="reasoning-official",
        sample_size=20,
        hardness=RecordArm(
            "v3a_reasoning-official_bm25-bright-params.json",
            "BM25 alone with the BRIGHT paper's parameters",
            "bm25s",
        ),
        v0=RecordArm("v0_reasoning-official.json", "Stage V0, voyage-4 dense"),
        rerank=RecordArm(
            "v4a_reasoning-official_depths200_400.json",
            "V4a, rerank-3 over the top 200",
            "rerank",
            "rerank-3 (N=200)",
        ),
        v5=RecordArm(
            "v5_reasoning-official.json",
            "Stage V5 gated, gpt-5.2 sub-queries, dev-chosen thresholds",
            "escalation",
            "gated",
        ),
    ),
    SlicePlan(
        slice_id="direct-codebase",
        sample_size=10,
        hardness=RecordArm(
            "v3a_direct-codebase.json", "BM25 alone with project parameters", "bm25s"
        ),
        v0=RecordArm("v0_direct-codebase.json", "Stage V0, voyage-4 dense"),
        rerank=RecordArm(
            "v5_direct-codebase.json",
            "V4a, rerank-3 over the top 150",
            "rerank",
            "rerank-3 (N=150)",
        ),
        v5=RecordArm(
            "v5_direct-codebase.json",
            "Stage V5 gated; the dev half chose 'never escalate', so this is V4a at depth 50",
            "escalation",
            "gated",
        ),
    ),
)


@dataclass(frozen=True)
class StudyConfig:
    plans: tuple[SlicePlan, ...] = DEFAULT_PLANS
    seed: int = DEFAULT_SEED
    top_k: int = 10
    half: Literal["test", "dev"] = "test"  # "dev" is for smoke tests of the plumbing only
    include_control: bool = True
    judge_passes: int = 2
    generator: str = "gpt-6-luna-answer"
    judge: str = "gpt-5.2-judge"


# --------------------------------------------------------------------------------------
# Prompts (fixed before any verdict was seen)
# --------------------------------------------------------------------------------------

GENERATION_PROMPT_VERSION = "answer-v1"
FAITHFULNESS_PROMPT_VERSION = "judge-faithfulness-v1"
CORRECTNESS_REFERENCE_PROMPT_VERSION = "judge-correctness-reference-v1"
CORRECTNESS_PASSAGES_PROMPT_VERSION = "judge-correctness-passages-v1"
PREFERENCE_PROMPT_VERSION = "judge-preference-v1"

_GENERATION_SYSTEM = (
    "Answer the user's question. You may be given reference passages from a documentation or code "
    "search; some of them may be irrelevant.\n"
    "- Base the answer on the passages wherever they are relevant, and prefer them over your own "
    "recollection.\n"
    "- If the passages do not cover something you need, still give your best complete answer, and "
    "name what was not covered in one short sentence.\n"
    "- For a programming task, give complete code in the requested language, then at most three "
    "sentences of explanation. For other questions, answer in at most one short paragraph, with a "
    "code excerpt only if it helps."
)

_FAITHFULNESS_SYSTEM = (
    "You grade whether an answer is supported by the context passages its author was given. Judge "
    "support only. Do not judge whether the answer is right, and do not use your own knowledge to "
    "fill gaps: a true statement that the passages do not support is unsupported.\n"
    "Claims are factual statements and, in code, each language construct, API, signature or "
    "behaviour the code relies on. The problem statement itself and plain arithmetic or logic need "
    "no support. Saying that the passages lack something is not a claim, and does not make the "
    "unsupported content supported.\n"
    "Scores:\n"
    "5 = every claim is supported by the passages.\n"
    "4 = nearly all claims are supported; only minor details are not.\n"
    "3 = about half of the important claims are supported.\n"
    "2 = most important claims are unsupported.\n"
    "1 = essentially nothing is supported, or the answer contradicts the passages.\n"
    "First write `justification` (at most two sentences, naming the main unsupported claims if "
    "any), then `score`. Length and style do not matter."
)

_CORRECTNESS_SCALE = (
    "Scores:\n"
    "5 = fully correct and complete.\n"
    "4 = correct in substance, with a minor error or omission.\n"
    "3 = partly correct: a significant error or omission, but the main idea is right.\n"
    "2 = mostly incorrect, with some relevant correct content.\n"
    "1 = incorrect, off-topic, or no answer.\n"
    "First write `justification` (at most two sentences, naming the most important error if any), "
    "then `score`. Length, style, and remarks about what sources did or did not cover do not "
    "matter."
)

_CORRECTNESS_REFERENCE_SYSTEM = (
    "You grade the correctness of an answer against a reference answer. Treat the reference as "
    "true. The answer may use other words, and extra detail is not an error unless it contradicts "
    "the reference.\n" + _CORRECTNESS_SCALE
)

_CORRECTNESS_PASSAGES_SYSTEM = (
    "You grade the correctness of an answer. There is no reference answer. You are given "
    "documentation passages that are relevant to the question; use them as the authority on "
    "syntax and behaviour, and use careful reasoning for everything they do not cover. For code, "
    "check that it solves the stated problem including edge cases, respects any given template, "
    "and would compile in the requested language.\n" + _CORRECTNESS_SCALE
)

_PREFERENCE_SYSTEM = (
    "You compare two answers to the same question and say which one is more correct. Use the "
    "reference material as the authority. For code, consider whether it solves the stated problem "
    "and would compile. The order of the answers is random. Length, style, and remarks about what "
    "sources did or did not cover do not matter.\n"
    "First write `justification` (at most two sentences), then `preferred`: `first`, `second`, or "
    "`tie` if neither is clearly more correct."
)


class ScoreVerdict(BaseModel):
    justification: str
    score: Literal[1, 2, 3, 4, 5]


class PreferenceVerdict(BaseModel):
    justification: str
    preferred: Literal["first", "second", "tie"]


def _passage_block(texts: Sequence[str]) -> str:
    return "\n\n".join(f"[{i}]\n{text}" for i, text in enumerate(texts, start=1)) or "(none)"


def generation_request(spec: LLMModelSpec, question: str, passages: Sequence[str]) -> LLMRequest:
    return LLMRequest(
        spec=spec,
        system=_GENERATION_SYSTEM,
        user=(
            f"<passages>\n{_passage_block(passages)}\n</passages>\n\n"
            f"<question>\n{question}\n</question>"
        ),
        prompt_version=GENERATION_PROMPT_VERSION,
    )


def faithfulness_request(
    spec: LLMModelSpec, question: str, passages: Sequence[str], answer: str, judge_pass: int
) -> LLMRequest:
    return LLMRequest(
        spec=spec,
        system=_FAITHFULNESS_SYSTEM,
        user=(
            f"<question>\n{question}\n</question>\n\n"
            f"<context>\n{_passage_block(passages)}\n</context>\n\n"
            f"<answer>\n{answer}\n</answer>"
        ),
        prompt_version=FAITHFULNESS_PROMPT_VERSION,
        schema=ScoreVerdict,
        judge_pass=judge_pass,
    )


def _reference_block(reference: str | None, gold_passages: Sequence[str]) -> str:
    if reference is not None:
        return f"<reference_answer>\n{reference}\n</reference_answer>"
    return f"<documentation>\n{_passage_block(gold_passages)}\n</documentation>"


def correctness_request(
    spec: LLMModelSpec,
    question: str,
    answer: str,
    *,
    reference: str | None,
    gold_passages: Sequence[str],
    judge_pass: int,
) -> LLMRequest:
    """The judge gets the same material for every arm, and never the arm's own context."""
    has_reference = reference is not None
    return LLMRequest(
        spec=spec,
        system=_CORRECTNESS_REFERENCE_SYSTEM if has_reference else _CORRECTNESS_PASSAGES_SYSTEM,
        user=(
            f"<question>\n{question}\n</question>\n\n"
            f"{_reference_block(reference, gold_passages)}\n\n"
            f"<answer>\n{answer}\n</answer>"
        ),
        prompt_version=(
            CORRECTNESS_REFERENCE_PROMPT_VERSION
            if has_reference
            else CORRECTNESS_PASSAGES_PROMPT_VERSION
        ),
        schema=ScoreVerdict,
        judge_pass=judge_pass,
    )


def preference_request(
    spec: LLMModelSpec,
    question: str,
    first: str,
    second: str,
    *,
    reference: str | None,
    gold_passages: Sequence[str],
) -> LLMRequest:
    return LLMRequest(
        spec=spec,
        system=_PREFERENCE_SYSTEM,
        user=(
            f"<question>\n{question}\n</question>\n\n"
            f"{_reference_block(reference, gold_passages)}\n\n"
            f"<first_answer>\n{first}\n</first_answer>\n\n"
            f"<second_answer>\n{second}\n</second_answer>"
        ),
        prompt_version=PREFERENCE_PROMPT_VERSION,
        schema=PreferenceVerdict,
    )


# --------------------------------------------------------------------------------------
# Sampling, blinding, reference answers
# --------------------------------------------------------------------------------------


def seeded_order(items: Sequence[str], seed: int, salt: str) -> list[str]:
    """Deterministic shuffle by SHA-256, independent of input order and Python version."""
    return sorted(
        items, key=lambda item: (hashlib.sha256(f"{seed}:{salt}:{item}".encode()).digest(), item)
    )


@dataclass(frozen=True)
class SliceSample:
    hard: list[str]
    control: list[str]
    hard_pool_size: int
    half_size: int
    hardness_cutoff: float


def sample_queries(
    hardness: dict[str, float],
    *,
    slice_id: str,
    size: int,
    seed: int,
    half: Literal["test", "dev"] = "test",
) -> SliceSample:
    """Draw the hard sample and the plain random control from one half of the Queries.

    Hard means a third system (BM25) scores at or below its own median over the whole slice. No
    compared arm is consulted, so the sample cannot favour one of them by regression to the mean.
    """
    dev, test = split_dev_test(hardness)
    eligible = test if half == "test" else dev
    cutoff = float(np.median(list(hardness.values())))
    pool = [q for q in eligible if hardness[q] <= cutoff]
    if len(pool) < size:
        raise ValueError(f"Only {len(pool)} hard queries in '{slice_id}', need {size}")
    return SliceSample(
        hard=sorted(seeded_order(pool, seed, f"hard:{slice_id}")[:size]),
        control=sorted(seeded_order(eligible, seed, f"control:{slice_id}")[:size]),
        hard_pool_size=len(pool),
        half_size=len(eligible),
        hardness_cutoff=cutoff,
    )


def blind_labels(query_id: str, seed: int, arms: Sequence[ArmName] = ARMS) -> dict[str, ArmName]:
    """Neutral label to arm, in a seeded order that differs per Query."""
    by_name = {str(arm): arm for arm in arms}
    order = seeded_order(list(by_name), seed, f"labels:{query_id}")
    return {f"answer-{i}": by_name[name] for i, name in enumerate(order, start=1)}


def load_reference_answers(registry: RegistryConfig, slice_id: str) -> dict[str, str]:
    """Reference answers the benchmark ships. ``N/A`` and blanks mean there is none."""
    spec = registry.get_slice(slice_id)
    if not spec.queries_file:
        return {}
    path = registry.resolve_path(registry.paths.raw_data_dir) / spec.queries_file
    references: dict[str, str] = {}
    for idx, row in enumerate(_read_tabular_rows(path)):
        answer = str(row.get("answer") or row.get("gold_answer") or "").strip()
        if answer and answer != "N/A":
            references[str(row.get("id", f"q_{idx:04d}"))] = answer
    return references


# --------------------------------------------------------------------------------------
# Result models
# --------------------------------------------------------------------------------------


class Verdict(BaseModel):
    score: int | None  # None: the judge's output was unusable
    justification: str


class ArmAnswer(BaseModel):
    blind_label: str
    context_ids: list[str]
    ndcg_at_10: float | None
    answer: str
    finish_reason: str
    correctness: list[Verdict]  # one per judge pass
    faithfulness: list[Verdict]  # empty for the no-retrieval arm


class PreferenceRecord(BaseModel):
    a: ArmName
    b: ArmName
    identical_answers: bool
    a_shown_first: PreferenceVerdict | None = None
    b_shown_first: PreferenceVerdict | None = None
    outcome: Literal["a", "b", "tie"]


class QueryComparison(BaseModel):
    slice_id: str
    query_id: str
    samples: list[str]
    question: str
    correctness_basis: Literal["reference", "gold_passages"]
    reference_answer: str | None
    gold_ids: list[str]
    hardness_score: float
    arms: dict[ArmName, ArmAnswer]
    preferences: list[PreferenceRecord] = []


class ArmSummary(BaseModel):
    sample: str
    subset: str
    metric: Metric
    arm: ArmName
    n: int
    mean: float
    ci_low: float
    ci_high: float


class PairedSummary(BaseModel):
    sample: str
    subset: str
    metric: Metric
    scores: str
    a: ArmName
    b: ArmName
    primary: bool
    n: int
    wins: int
    ties: int
    losses: int
    sign_test_p: float
    mean_diff: float
    ci_low: float
    ci_high: float
    sd_diff: float
    detectable_diff: float
    wins_needed: int | None
    identical_contexts: int
    identical_answers: int


class PreferenceSummary(BaseModel):
    sample: str
    subset: str
    a: ArmName
    b: ArmName
    n: int
    wins: int
    ties: int
    losses: int
    sign_test_p: float
    identical_answers: int


class PositionBias(BaseModel):
    pairs_judged: int
    first_slot_chosen: int
    second_slot_chosen: int
    tie_verdicts: int
    first_slot_p: float
    order_flips: int


class JudgeAgreement(BaseModel):
    subset: str
    metric: Metric
    n: int
    exact: float
    within_one: float
    quadratic_kappa: float | None
    mean_shift: float


class SliceInfo(BaseModel):
    slice_id: str
    arms: dict[ArmName, str]
    hardness_signal: str
    hardness_cutoff: float
    held_out_queries: int
    hard_pool: int
    hard_sample: list[str]
    control_sample: list[str]
    overlap: int
    reference_answers_available: int
    queries_total: int
    correctness_label: str


class AnswerQualityResult(BaseModel):
    seed: int
    top_k: int
    half: str
    generator_model: str
    judge_model: str
    judge_passes: int
    prompts: dict[str, str]
    slices: list[SliceInfo]
    unusable_verdicts: int
    truncated_answers: int
    token_cost_usd: float
    arm_ndcg_at_10: dict[str, dict[ArmName, float]]
    arm_scores: list[ArmSummary]
    comparisons: list[PairedSummary]
    preferences: list[PreferenceSummary]
    position_bias: PositionBias | None
    judge_agreement: list[JudgeAgreement]
    per_query: list[QueryComparison]


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test; ties carry no information and are dropped."""
    decided = wins + losses
    return float(binomtest(wins, decided, 0.5).pvalue) if decided else 1.0


def wins_needed(decided: int, alpha: float = 0.05) -> int | None:
    """Fewest wins out of ``decided`` non-tied Queries that the sign test calls significant."""
    for wins in range(decided // 2 + 1, decided + 1):
        if sign_test_p(wins, decided - wins) < alpha:
            return wins
    return None


def detectable_difference(sd: float, n: int) -> float:
    """Mean difference found with 80% power at two-sided alpha 0.05 (normal approximation)."""
    return (1.960 + 0.842) * sd / math.sqrt(n)


def quadratic_kappa(first: Sequence[int], second: Sequence[int]) -> float | None:
    """Quadratic-weighted Cohen's kappa; None when chance disagreement is zero."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    expected = float(np.mean((a[:, None] - b[None, :]) ** 2))
    return 1.0 - float(np.mean((a - b) ** 2)) / expected if expected > 0 else None


def resolve_preference(
    a_first: PreferenceVerdict, b_first: PreferenceVerdict
) -> Literal["a", "b", "tie"]:
    """An arm wins only if it is preferred in both presentation orders."""
    if a_first.preferred == "first" and b_first.preferred == "second":
        return "a"
    if a_first.preferred == "second" and b_first.preferred == "first":
        return "b"
    return "tie"


def position_bias(records: Sequence[PreferenceRecord]) -> PositionBias | None:
    judged = [
        (r.a_shown_first.preferred, r.b_shown_first.preferred)
        for r in records
        if r.a_shown_first is not None and r.b_shown_first is not None
    ]
    if not judged:
        return None
    flat = [choice for pair in judged for choice in pair]
    first, second = flat.count("first"), flat.count("second")
    return PositionBias(
        pairs_judged=len(judged),
        first_slot_chosen=first,
        second_slot_chosen=second,
        tie_verdicts=flat.count("tie"),
        first_slot_p=sign_test_p(first, second),
        order_flips=sum(1 for x, y in judged if x == y and x != "tie"),
    )


def _score(answer: ArmAnswer, metric: Metric, passes: Sequence[int]) -> float | None:
    verdicts = answer.correctness if metric == "correctness" else answer.faithfulness
    if len(verdicts) <= max(passes):
        return None
    scores = [verdicts[p].score for p in passes]
    usable = [s for s in scores if s is not None]
    return sum(usable) / len(usable) if len(usable) == len(scores) else None


def paired_summary(
    rows: Sequence[QueryComparison],
    *,
    sample: str,
    subset: str,
    metric: Metric,
    a: ArmName,
    b: ArmName,
    passes: Sequence[int] = (0,),
) -> PairedSummary | None:
    scored = [
        (row, _score(row.arms[a], metric, passes), _score(row.arms[b], metric, passes))
        for row in rows
    ]
    kept = [(row, x, y) for row, x, y in scored if x is not None and y is not None]
    if not kept:
        return None
    diffs = [x - y for _, x, y in kept]
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    mean, low, high = bootstrap_mean_ci(diffs)
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    return PairedSummary(
        sample=sample,
        subset=subset,
        metric=metric,
        scores="first pass" if tuple(passes) == (0,) else f"mean of {len(passes)} passes",
        a=a,
        b=b,
        primary=(sample, subset, metric, a, b, tuple(passes))
        == ("hard", "all", "correctness", *COMPARISONS[0], (0,)),
        n=len(kept),
        wins=wins,
        ties=len(diffs) - wins - losses,
        losses=losses,
        sign_test_p=sign_test_p(wins, losses),
        mean_diff=mean,
        ci_low=low,
        ci_high=high,
        sd_diff=sd,
        detectable_diff=detectable_difference(sd, len(diffs)),
        wins_needed=wins_needed(wins + losses),
        identical_contexts=sum(r.arms[a].context_ids == r.arms[b].context_ids for r, _, _ in kept),
        identical_answers=sum(r.arms[a].answer == r.arms[b].answer for r, _, _ in kept),
    )


def judge_agreement(
    rows: Sequence[QueryComparison], *, subset: str, metric: Metric
) -> JudgeAgreement | None:
    """Agreement between pass 1 and pass 2 over every answer judged twice."""
    pairs: list[tuple[int, int]] = []
    for row in rows:
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for answer in row.arms.values():
            verdicts = answer.correctness if metric == "correctness" else answer.faithfulness
            # Arms with the same answer and context share one cached judgment: count it once.
            identity = (
                answer.answer,
                tuple(sorted(answer.context_ids)) if metric == "faithfulness" else (),
            )
            if len(verdicts) < 2 or identity in seen:
                continue
            seen.add(identity)
            first, second = verdicts[0].score, verdicts[1].score
            if first is not None and second is not None:
                pairs.append((first, second))
    if not pairs:
        return None
    x, y = np.array(pairs).T
    return JudgeAgreement(
        subset=subset,
        metric=metric,
        n=len(pairs),
        exact=float(np.mean(x == y)),
        within_one=float(np.mean(np.abs(x - y) <= 1)),
        quadratic_kappa=quadratic_kappa(x.tolist(), y.tolist()),
        mean_shift=float(np.mean(y - x)),
    )


# --------------------------------------------------------------------------------------
# Study
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _QueryTask:
    plan: SlicePlan
    query_id: str
    samples: list[str]
    question: str
    reference: str | None
    gold_ids: list[str]
    hardness: float
    context_ids: dict[ArmName, list[str]]
    ndcg: dict[ArmName, float | None]
    texts: dict[str, str]

    def passages(self, arm: ArmName) -> list[str]:
        return [self.texts[c] for c in self.context_ids[arm]]

    def shuffled(self, ids: Sequence[str], seed: int, judge_pass: int) -> list[str]:
        """Judge-side passage order: seeded per pass, unrelated to the arm's ranking."""
        salt = f"judge-pass-{judge_pass}:{self.query_id}"
        return [self.texts[c] for c in seeded_order(ids, seed, salt)]


def _build_tasks(
    registry: RegistryConfig,
    cfg: StudyConfig,
    load_slice: Callable[[str], BenchmarkSlice],
) -> tuple[list[_QueryTask], list[SliceInfo]]:
    results_dir = registry.resolve_path(registry.paths.results_dir)
    tasks: list[_QueryTask] = []
    infos: list[SliceInfo] = []
    for plan in cfg.plans:
        benchmark = load_slice(plan.slice_id)
        references = load_reference_answers(registry, plan.slice_id)
        hardness = {q: row.ndcg_at_10 for q, row in plan.hardness.rows(results_dir).items()}
        queries = {q.query_id: q for q in benchmark.queries}
        if set(hardness) != set(queries):
            raise ValueError(f"{plan.hardness.file} does not cover the '{plan.slice_id}' queries")
        sample = sample_queries(
            hardness, slice_id=plan.slice_id, size=plan.sample_size, seed=cfg.seed, half=cfg.half
        )
        members = {"hard": sample.hard}
        if cfg.include_control:
            members["control"] = sample.control
        rankings: dict[ArmName, dict[str, QueryEvaluation]] = {
            arm: source.rows(results_dir)
            for arm in ARMS
            if (source := plan.arm(arm)) is not None
        }
        texts = {chunk.chunk_id: chunk.content for chunk in benchmark.corpus.chunks}
        selected = sorted({q for ids in members.values() for q in ids})
        for query_id in selected:
            query = queries[query_id]
            gold = list(query.golden_relevance_units)
            contexts: dict[ArmName, list[str]] = {"none": [], "oracle": gold}
            ndcg: dict[ArmName, float | None] = {"none": None, "oracle": None}
            for arm, rows in rankings.items():
                row = rows[query_id]
                if sorted(row.golden_relevance_units) != sorted(gold):
                    raise ValueError(f"Record of arm '{arm}' has other gold for '{query_id}'")
                contexts[arm] = row.retrieved_relevance_units[: cfg.top_k]
                if len(contexts[arm]) != cfg.top_k:
                    raise ValueError(f"Arm '{arm}' has fewer than {cfg.top_k} chunks: {query_id}")
                ndcg[arm] = row.ndcg_at_10
            tasks.append(
                _QueryTask(
                    plan=plan,
                    query_id=query_id,
                    samples=[name for name, ids in members.items() if query_id in ids],
                    question=query.text,
                    reference=references.get(query_id),
                    gold_ids=gold,
                    hardness=hardness[query_id],
                    context_ids=contexts,
                    ndcg=ndcg,
                    texts=texts,
                )
            )
        infos.append(
            SliceInfo(
                slice_id=plan.slice_id,
                arms={
                    "none": "no retrieval (closed book)",
                    "oracle": "all gold passages, in dataset order",
                    **{
                        arm: f"{source.description} ({source.file})"
                        for arm in ARMS
                        if (source := plan.arm(arm)) is not None
                    },
                },
                hardness_signal=f"nDCG@10 of {plan.hardness.description} ({plan.hardness.file})",
                hardness_cutoff=sample.hardness_cutoff,
                held_out_queries=sample.half_size,
                hard_pool=sample.hard_pool_size,
                hard_sample=sample.hard,
                control_sample=members.get("control", []),
                overlap=len(set(sample.hard) & set(members.get("control", []))),
                reference_answers_available=len(references),
                queries_total=len(queries),
                correctness_label=CORRECTNESS_LABELS[
                    "reference" if references else "gold_passages"
                ],
            )
        )
    return tasks, infos


def _parse_score(output: LLMOutput) -> Verdict:
    try:
        verdict = ScoreVerdict.model_validate_json(output.text)
    except ValidationError:
        return Verdict(score=None, justification=f"unusable judge output ({output.finish_reason})")
    return Verdict(score=verdict.score, justification=verdict.justification)


def _parse_preference(output: LLMOutput) -> PreferenceVerdict | None:
    try:
        return PreferenceVerdict.model_validate_json(output.text)
    except ValidationError:
        return None


def _preference_record(
    a: ArmName,
    b: ArmName,
    answers: dict[ArmName, str],
    verdicts: tuple[PreferenceVerdict | None, PreferenceVerdict | None] | None,
) -> PreferenceRecord:
    a_first, b_first = verdicts if verdicts is not None else (None, None)
    return PreferenceRecord(
        a=a,
        b=b,
        identical_answers=answers[a] == answers[b],
        a_shown_first=a_first,
        b_shown_first=b_first,
        outcome=resolve_preference(a_first, b_first) if a_first and b_first else "tie",
    )


def run_study(
    registry: RegistryConfig,
    completer: Completer,
    cfg: StudyConfig | None = None,
    *,
    load_slice: Callable[[str], BenchmarkSlice] | None = None,
) -> AnswerQualityResult:
    cfg = cfg or StudyConfig()
    generator, judge = registry.get_llm_model(cfg.generator), registry.get_llm_model(cfg.judge)
    if generator.model_id == judge.model_id:
        raise ValueError("Generator and judge must be different models")
    tasks, infos = _build_tasks(
        registry, cfg, load_slice or (lambda slice_id: load_benchmark_slice(registry, slice_id))
    )
    requests_by_key: dict[str, LLMRequest] = {}
    outputs_by_key: dict[str, LLMOutput] = {}

    def _ask(requests: Sequence[LLMRequest]) -> list[LLMOutput]:
        # Issue in a seeded order, so that call order does not follow arms or Queries either.
        by_key = {request.key: request for request in requests}
        ordered = [by_key[key] for key in seeded_order(list(by_key), cfg.seed, "call-order")]
        for request, output in zip(ordered, completer.complete_many(ordered), strict=True):
            requests_by_key[request.key], outputs_by_key[request.key] = request, output
        return [outputs_by_key[request.key] for request in requests]

    slots = [(task, arm) for task in tasks for arm in ARMS]
    generated = dict(
        zip(
            [(task.query_id, task.plan.slice_id, arm) for task, arm in slots],
            _ask(
                [
                    generation_request(generator, task.question, task.passages(arm))
                    for task, arm in slots
                ]
            ),
            strict=True,
        )
    )

    judge_requests: list[LLMRequest] = []
    judge_slots: list[tuple[str, str, ArmName, Metric]] = []
    for task, arm in slots:
        answer = generated[(task.query_id, task.plan.slice_id, arm)].text
        # The second pass measures judge reliability and is run on the hard sample only.
        for judge_pass in range(cfg.judge_passes if "hard" in task.samples else 1):
            judge_slots.append((task.query_id, task.plan.slice_id, arm, "correctness"))
            judge_requests.append(
                correctness_request(
                    judge,
                    task.question,
                    answer,
                    reference=task.reference,
                    gold_passages=task.shuffled(task.gold_ids, cfg.seed, judge_pass),
                    judge_pass=judge_pass,
                )
            )
            if arm != "none":
                judge_slots.append((task.query_id, task.plan.slice_id, arm, "faithfulness"))
                judge_requests.append(
                    faithfulness_request(
                        judge,
                        task.question,
                        task.shuffled(task.context_ids[arm], cfg.seed, judge_pass),
                        answer,
                        judge_pass,
                    )
                )
    verdicts: dict[tuple[str, str, ArmName, Metric], list[Verdict]] = {}
    for slot, output in zip(judge_slots, _ask(judge_requests), strict=True):
        verdicts.setdefault(slot, []).append(_parse_score(output))

    pair_slots: list[tuple[str, str, ArmName, ArmName]] = []
    pair_requests: list[LLMRequest] = []
    for task in tasks:
        if "hard" not in task.samples:
            continue
        for a, b in PREFERENCE_PAIRS:
            text_a = generated[(task.query_id, task.plan.slice_id, a)].text
            text_b = generated[(task.query_id, task.plan.slice_id, b)].text
            if text_a == text_b:
                continue
            pair_slots.append((task.query_id, task.plan.slice_id, a, b))
            for first, second in ((text_a, text_b), (text_b, text_a)):
                pair_requests.append(
                    preference_request(
                        judge,
                        task.question,
                        first,
                        second,
                        reference=task.reference,
                        gold_passages=task.shuffled(task.gold_ids, cfg.seed, 0),
                    )
                )
    parsed = [_parse_preference(output) for output in _ask(pair_requests)]
    preferences = {
        slot: (parsed[2 * i], parsed[2 * i + 1]) for i, slot in enumerate(pair_slots)
    }

    rows: list[QueryComparison] = []
    for task in tasks:
        slice_id, query_id = task.plan.slice_id, task.query_id
        label_of = {arm: label for label, arm in blind_labels(query_id, cfg.seed).items()}
        answers = {arm: generated[(query_id, slice_id, arm)].text for arm in ARMS}
        rows.append(
            QueryComparison(
                slice_id=slice_id,
                query_id=query_id,
                samples=task.samples,
                question=task.question,
                correctness_basis="gold_passages" if task.reference is None else "reference",
                reference_answer=task.reference,
                gold_ids=task.gold_ids,
                hardness_score=task.hardness,
                arms={
                    arm: ArmAnswer(
                        blind_label=label_of[arm],
                        context_ids=task.context_ids[arm],
                        ndcg_at_10=task.ndcg[arm],
                        answer=answers[arm],
                        finish_reason=generated[(query_id, slice_id, arm)].finish_reason,
                        correctness=verdicts[(query_id, slice_id, arm, "correctness")],
                        faithfulness=verdicts.get((query_id, slice_id, arm, "faithfulness"), []),
                    )
                    for arm in ARMS
                },
                preferences=[
                    _preference_record(a, b, answers, preferences.get((query_id, slice_id, a, b)))
                    for a, b in PREFERENCE_PAIRS
                ]
                if "hard" in task.samples
                else [],
            )
        )
    summary = summarize(rows, judge_passes=cfg.judge_passes)
    return AnswerQualityResult(
        seed=cfg.seed,
        top_k=cfg.top_k,
        half=cfg.half,
        generator_model=generator.model_id,
        judge_model=judge.model_id,
        judge_passes=cfg.judge_passes,
        prompts={
            GENERATION_PROMPT_VERSION: _GENERATION_SYSTEM,
            FAITHFULNESS_PROMPT_VERSION: _FAITHFULNESS_SYSTEM,
            CORRECTNESS_REFERENCE_PROMPT_VERSION: _CORRECTNESS_REFERENCE_SYSTEM,
            CORRECTNESS_PASSAGES_PROMPT_VERSION: _CORRECTNESS_PASSAGES_SYSTEM,
            PREFERENCE_PROMPT_VERSION: _PREFERENCE_SYSTEM,
        },
        slices=infos,
        unusable_verdicts=sum(
            v.score is None
            for row in rows
            for answer in row.arms.values()
            for v in (*answer.correctness, *answer.faithfulness)
        )
        + sum(p is None for p in parsed),
        truncated_answers=sum(o.finish_reason == "length" for o in generated.values()),
        token_cost_usd=sum(
            outputs_by_key[key].cost_usd(requests_by_key[key].spec)
            for key in sorted(outputs_by_key)
        ),
        per_query=rows,
        **summary,
    )


def summarize(rows: Sequence[QueryComparison], *, judge_passes: int) -> dict[str, Any]:
    """Aggregate per-query verdicts. Slices are reported separately and, labelled, together."""
    slice_ids = list(dict.fromkeys(row.slice_id for row in rows))
    groups: list[tuple[str, str, list[QueryComparison]]] = []
    for sample in ("hard", "control"):
        members = [row for row in rows if sample in row.samples]
        if not members:
            continue
        groups.append((sample, "all", members))
        groups += [(sample, s, [r for r in members if r.slice_id == s]) for s in slice_ids]

    arm_scores: list[ArmSummary] = []
    comparisons: list[PairedSummary] = []
    preferences: list[PreferenceSummary] = []
    agreement: list[JudgeAgreement] = []
    ndcg: dict[str, dict[ArmName, float]] = {}
    for sample, subset, members in groups:
        ndcg[f"{sample}/{subset}"] = {
            arm: float(np.mean(values))
            for arm in ARMS
            if (values := [v for r in members if (v := r.arms[arm].ndcg_at_10) is not None])
        }
        for metric in METRICS:
            for arm in ARMS:
                scores = [
                    s
                    for r in members
                    if (s := _score(r.arms[arm], metric, (0,))) is not None
                ]
                if scores:
                    mean, low, high = bootstrap_mean_ci(scores)
                    arm_scores.append(
                        ArmSummary(
                            sample=sample,
                            subset=subset,
                            metric=metric,
                            arm=arm,
                            n=len(scores),
                            mean=mean,
                            ci_low=low,
                            ci_high=high,
                        )
                    )
            pass_sets: list[tuple[int, ...]] = [(0,)]
            if sample == "hard" and judge_passes > 1:
                pass_sets.append(tuple(range(judge_passes)))
            for passes in pass_sets:
                for a, b in COMPARISONS:
                    row = paired_summary(
                        members,
                        sample=sample,
                        subset=subset,
                        metric=metric,
                        a=a,
                        b=b,
                        passes=passes,
                    )
                    if row is not None:
                        comparisons.append(row)
            if sample == "hard":
                agreed = judge_agreement(members, subset=subset, metric=metric)
                if agreed is not None:
                    agreement.append(agreed)
        for a, b in PREFERENCE_PAIRS:
            records = [p for r in members for p in r.preferences if (p.a, p.b) == (a, b)]
            if sample != "hard" or not records:
                continue
            outcomes = [p.outcome for p in records]
            wins, losses = outcomes.count("a"), outcomes.count("b")
            preferences.append(
                PreferenceSummary(
                    sample=sample,
                    subset=subset,
                    a=a,
                    b=b,
                    n=len(records),
                    wins=wins,
                    ties=outcomes.count("tie"),
                    losses=losses,
                    sign_test_p=sign_test_p(wins, losses),
                    identical_answers=sum(p.identical_answers for p in records),
                )
            )
    return {
        "arm_ndcg_at_10": ndcg,
        "arm_scores": arm_scores,
        "comparisons": comparisons,
        "preferences": preferences,
        "position_bias": position_bias([p for r in rows for p in r.preferences]),
        "judge_agreement": agreement,
    }


def result_json(result: AnswerQualityResult) -> str:
    return json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
