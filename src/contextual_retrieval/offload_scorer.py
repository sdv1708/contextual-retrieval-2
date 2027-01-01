"""Standalone open-weight Reranker scorer for exported Candidate Pool bundles (Stage V4c).

Plain Python: the module level uses only the standard library, and torch/transformers are imported
inside the scoring functions. The same file therefore serves as

* the shared bundle/score schema for the local CLI (``contextual_retrieval.offload``), and
* the GPU scorer: ``notebooks/v4c_colab_reranker.ipynb`` writes a verbatim copy and runs it.

    python offload_scorer.py --bundle pools.json.gz --output scores.json.gz

Scoring follows the Qwen3-Reranker model card ("Using Transformers"): a yes/no judgement prompt
whose score is P(yes) = softmax([logit_no, logit_yes])[yes]. Only the two needed rows of the output
head are applied, in float32, so half-precision runs do not round distinct scores into ties.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
BUNDLE_KIND = "cr2-candidate-pools"
SCORES_KIND = "cr2-rerank-scores"
SUPPORTED_RECIPE = "qwen3-yes-no"

PROMPT_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_BUNDLE_FIELDS = (
    "schema_version",
    "kind",
    "slice_id",
    "model",
    "pool_depths",
    "first_stage",
    "passages",
    "queries",
    "bundle_sha256",
)
_SCORES_FIELDS = (
    "schema_version",
    "kind",
    "bundle_sha256",
    "slice_id",
    "model",
    "pool_depths",
    "environment",
    "queries",
    "scores_sha256",
)
_MODEL_FIELDS = ("provider", "model_id", "revision", "recipe", "instruction", "max_length")
_QUERY_FIELDS = ("query_id", "text", "chunk_ids", "passage_ids")
_ROW_FIELDS = ("query_id", "query_sha256", "passage_ids", "margins", "tokens", "segments")


class BundleError(ValueError):
    """A bundle or score file is malformed, corrupted, or does not match its counterpart."""


# --------------------------------------------------------------------------------------
# Schema and integrity (standard library only)
# --------------------------------------------------------------------------------------


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def passage_id(text: str) -> str:
    return text_sha256(text)[:16]


def content_sha256(document: dict[str, Any], hash_field: str) -> str:
    """Hash every field of ``document`` except the one that stores the hash itself."""
    body = {key: value for key, value in document.items() if key != hash_field}
    return text_sha256(json.dumps(body, sort_keys=True, separators=(",", ":")))


def read_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        document = json.loads(raw.decode("utf-8"))
    except (OSError, EOFError, ValueError) as exc:
        raise BundleError(f"{path}: not a readable JSON/gzip file ({exc})") from exc
    if not isinstance(document, dict):
        raise BundleError(f"{path}: expected a JSON object")
    return document


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def segment_bounds(pool_size: int, depths: Sequence[int]) -> list[tuple[int, int]]:
    """Split a pool at every depth so each depth's latency is a sum of whole segments."""
    bounds: list[tuple[int, int]] = []
    start = 0
    for depth in sorted(depths):
        end = min(depth, pool_size)
        if end > start:
            bounds.append((start, end))
            start = end
    return bounds


def probability(margin: float) -> float:
    """P(yes) from logit_yes - logit_no, in float64."""
    if margin >= 0.0:
        return 1.0 / (1.0 + math.exp(-margin))
    odds = math.exp(margin)
    return odds / (1.0 + odds)


def _require_fields(section: Any, names: Sequence[str], what: str) -> None:
    if not isinstance(section, dict):
        raise BundleError(f"{what} must be a JSON object")
    missing = [name for name in names if name not in section]
    if missing:
        raise BundleError(f"{what} is missing fields: {', '.join(missing)}")


def _require_kind(document: dict[str, Any], kind: str, what: str) -> None:
    if document["kind"] != kind:
        raise BundleError(f"Not a {what} (kind={document['kind']!r}, expected {kind!r})")
    if document["schema_version"] != SCHEMA_VERSION:
        raise BundleError(
            f"Unsupported {what} schema_version {document['schema_version']!r} "
            f"(this code reads {SCHEMA_VERSION})"
        )


def validate_bundle(bundle: dict[str, Any]) -> None:
    _require_fields(bundle, _BUNDLE_FIELDS, "Bundle")
    _require_kind(bundle, BUNDLE_KIND, "Candidate Pool bundle")
    if content_sha256(bundle, "bundle_sha256") != bundle["bundle_sha256"]:
        raise BundleError("Bundle content does not match its bundle_sha256 (corrupted or edited)")
    _require_fields(bundle["model"], _MODEL_FIELDS, "Bundle model section")
    depths = bundle["pool_depths"]
    if not depths or depths != sorted(set(depths)) or depths[0] <= 0:
        raise BundleError(f"pool_depths must be increasing positive integers, got {depths}")

    passages = bundle["passages"]
    for pid, text in passages.items():
        if passage_id(text) != pid:
            raise BundleError(f"Passage {pid} does not match its content hash")
    seen: set[str] = set()
    for query in bundle["queries"]:
        _require_fields(query, _QUERY_FIELDS, "Bundle query")
        query_id = query["query_id"]
        if query_id in seen:
            raise BundleError(f"Duplicate query_id {query_id!r} in bundle")
        seen.add(query_id)
        if len(query["chunk_ids"]) != len(query["passage_ids"]):
            raise BundleError(f"Query {query_id!r}: chunk_ids and passage_ids differ in length")
        if len(set(query["chunk_ids"])) != len(query["chunk_ids"]):
            raise BundleError(f"Query {query_id!r}: duplicate chunk_ids in Candidate Pool")
        if len(query["chunk_ids"]) > depths[-1]:
            raise BundleError(f"Query {query_id!r}: pool is deeper than {depths[-1]}")
        unknown = [pid for pid in query["passage_ids"] if pid not in passages]
        if unknown:
            raise BundleError(f"Query {query_id!r}: unknown passage ids {unknown[:3]}")


def _validate_row(row: dict[str, Any], query: dict[str, Any], depths: Sequence[int]) -> None:
    query_id = query["query_id"]
    expected = query["passage_ids"][: depths[-1]]
    if row["query_sha256"] != text_sha256(query["text"]):
        raise BundleError(f"Query {query_id!r}: query text hash mismatch")
    if row["passage_ids"] != expected:
        raise BundleError(
            f"Query {query_id!r}: scored pairs do not match the Candidate Pool "
            f"({len(row['passage_ids'])} scored, {len(expected)} expected; "
            "pairs are missing, duplicated or reordered)"
        )
    if len(row["margins"]) != len(expected) or len(row["tokens"]) != len(expected):
        raise BundleError(f"Query {query_id!r}: margins/tokens do not cover every pair")
    if not all(isinstance(m, (int, float)) and math.isfinite(m) for m in row["margins"]):
        raise BundleError(f"Query {query_id!r}: non-finite score")
    if not all(isinstance(t, int) and t > 0 for t in row["tokens"]):
        raise BundleError(f"Query {query_id!r}: invalid token counts")
    segments = [(seg["start"], seg["end"]) for seg in row["segments"]]
    if segments != segment_bounds(len(expected), depths):
        raise BundleError(f"Query {query_id!r}: latency segments do not cover the pool")
    for seg in row["segments"]:
        if not (math.isfinite(seg["latency_ms"]) and seg["latency_ms"] > 0):
            raise BundleError(f"Query {query_id!r}: invalid latency")


def validate_scores(scores: dict[str, Any], bundle: dict[str, Any]) -> None:
    """Refuse a score file unless it covers exactly the (query, passage) pairs of ``bundle``."""
    _require_fields(scores, _SCORES_FIELDS, "Score file")
    _require_kind(scores, SCORES_KIND, "rerank score file")
    if content_sha256(scores, "scores_sha256") != scores["scores_sha256"]:
        raise BundleError("Score file does not match its scores_sha256 (corrupted or edited)")
    if scores["model"] != bundle["model"]:
        raise BundleError(
            f"Scores come from a different model configuration: {scores['model']} "
            f"!= bundle {bundle['model']}"
        )
    if scores["bundle_sha256"] != bundle["bundle_sha256"]:
        raise BundleError(
            f"Scores were computed for bundle {scores['bundle_sha256'][:12]}, "
            f"not {bundle['bundle_sha256'][:12]}"
        )
    if scores["slice_id"] != bundle["slice_id"]:
        raise BundleError("Scores and bundle name different Benchmark Slices")
    depths = scores["pool_depths"]
    if not depths or depths != bundle["pool_depths"][: len(depths)]:
        raise BundleError(f"Scored pool_depths {depths} are not a prefix of the bundle's depths")
    environment = scores["environment"]
    _require_fields(environment, ("device_type", "device_name", "dtype"), "Score environment")
    if environment["device_type"] not in ("cpu", "cuda") or not environment["device_name"]:
        raise BundleError("Score file does not state which device (cpu or cuda) produced it")

    rows: dict[str, dict[str, Any]] = {}
    for row in scores["queries"]:
        _require_fields(row, _ROW_FIELDS, "Score row")
        if row["query_id"] in rows:
            raise BundleError(f"Duplicate scores for query {row['query_id']!r}")
        rows[row["query_id"]] = row
    expected_ids = {query["query_id"] for query in bundle["queries"]}
    if set(rows) != expected_ids:
        absent = sorted(expected_ids - set(rows))
        extra = sorted(set(rows) - expected_ids)
        raise BundleError(
            f"Scored queries differ from the bundle: {len(absent)} missing {absent[:3]}, "
            f"{len(extra)} unexpected {extra[:3]}"
        )
    for query in bundle["queries"]:
        _validate_row(rows[query["query_id"]], query, depths)


# --------------------------------------------------------------------------------------
# Scoring (needs torch and transformers)
# --------------------------------------------------------------------------------------


def format_pair(instruction: str, query: str, document: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


class YesNoScorer:
    def __init__(self, model: dict[str, Any], device: str, dtype: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model["recipe"] != SUPPORTED_RECIPE:
            raise BundleError(f"Unsupported scoring recipe {model['recipe']!r}")
        self._torch: Any = torch
        self.config = model
        self.device = device
        self.dtype = dtype
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            model["model_id"], revision=model["revision"], padding_side="left"
        )
        loaded: Any = AutoModelForCausalLM.from_pretrained(
            model["model_id"], revision=model["revision"], dtype=getattr(torch, dtype)
        )
        self.lm = loaded.to(device).eval()
        self.prefix = self.tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
        self.answer_ids = [self.tokenizer.convert_tokens_to_ids(word) for word in ("no", "yes")]
        head = self.lm.get_output_embeddings().weight
        self._head = head[self.answer_ids].detach().float()

    def encode(self, query: str, documents: Sequence[str]) -> list[list[int]]:
        room = self.config["max_length"] - len(self.prefix) - len(self.suffix)
        encoded = self.tokenizer(
            [format_pair(self.config["instruction"], query, doc) for doc in documents],
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=room,
        )["input_ids"]
        return [self.prefix + list(ids) + self.suffix for ids in encoded]

    def _batch(self, sequences: Sequence[Sequence[int]]) -> Any:
        batch = self.tokenizer.pad(
            {"input_ids": [list(ids) for ids in sequences]}, padding=True, return_tensors="pt"
        )
        return batch.to(self.device)

    def margins(self, sequences: Sequence[Sequence[int]]) -> list[float]:
        with self._torch.inference_mode():
            output = self.lm.model(**self._batch(sequences), use_cache=False)
            no_yes = output.last_hidden_state[:, -1].float() @ self._head.T
            return [float(value) for value in (no_yes[:, 1] - no_yes[:, 0]).tolist()]

    def model_card_probabilities(self, sequences: Sequence[Sequence[int]]) -> list[float]:
        """The model card's own compute_logits(): full output head, log_softmax over [no, yes]."""
        torch = self._torch
        with torch.inference_mode():
            logits = self.lm(**self._batch(sequences)).logits[:, -1, :]
            pair = torch.stack([logits[:, i] for i in self.answer_ids], dim=1)
            return [float(v) for v in torch.nn.functional.log_softmax(pair, dim=1)[:, 1].exp()]


def make_batches(
    lengths: Sequence[int], *, batch_size: int, batch_tokens: int
) -> list[list[int]]:
    """Group pair indices by similar length, bounding both pair count and padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    for index in order:
        current = batches[-1] if batches else None
        if (
            current is not None
            and len(current) < batch_size
            and (len(current) + 1) * lengths[current[0]] <= batch_tokens
        ):
            current.append(index)
        else:
            batches.append([index])
    return batches


def describe_environment(scorer: YesNoScorer) -> dict[str, Any]:
    import torch
    import transformers

    cuda = scorer.device.startswith("cuda")
    cpu_name = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    return {
        "device_type": "cuda" if cuda else "cpu",
        "device_name": torch.cuda.get_device_name(scorer.device) if cuda else cpu_name,
        "dtype": scorer.dtype,
        "attention": str(getattr(scorer.lm.config, "_attn_implementation", "unknown")),
        "cpu_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
    }


def reference_check(bundle: dict[str, Any], scorer: YesNoScorer, pairs: int) -> dict[str, Any]:
    """Compare this run with the unmodified model-card recipe in float32 on a few pairs.

    Pairs are the rank-1 candidates of the first ``pairs`` queries: no labels are involved.
    """
    reference = YesNoScorer(bundle["model"], scorer.device, "float32")
    largest = 0.0
    checked = 0
    for query in [q for q in bundle["queries"] if q["passage_ids"]][:pairs]:
        sequence = scorer.encode(query["text"], [bundle["passages"][query["passage_ids"][0]]])
        ours = probability(scorer.margins(sequence)[0])
        largest = max(largest, abs(ours - reference.model_card_probabilities(sequence)[0]))
        checked += 1
    return {"pairs": checked, "reference_dtype": "float32", "max_abs_probability_diff": largest}


def _read_checkpoint(path: Path, header: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except ValueError as exc:
            if number == len(lines) - 1 and number > 0:
                break  # the process was killed while writing the last line
            raise BundleError(f"{path}: corrupted checkpoint line {number + 1}") from exc
        if number == 0:
            if entry != header:
                raise BundleError(
                    f"{path}: checkpoint belongs to a different run configuration; "
                    "delete it to start over"
                )
            continue
        done[(entry["query_id"], entry["start"])] = entry
    return done


def _score_segment(
    scorer: YesNoScorer,
    query_text: str,
    documents: Sequence[str],
    *,
    batch_size: int,
    batch_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sequences = scorer.encode(query_text, documents)
    lengths = [len(ids) for ids in sequences]
    margins = [0.0] * len(documents)
    for batch in make_batches(lengths, batch_size=batch_size, batch_tokens=batch_tokens):
        # margins() returns Python floats, so CUDA work is finished before the clock is read.
        for index, margin in zip(batch, scorer.margins([sequences[i] for i in batch])):  # noqa: B905
            margins[index] = margin
    if not all(math.isfinite(margin) for margin in margins):
        raise BundleError(f"Non-finite scores in {scorer.dtype}; rerun with dtype float32")
    return {
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "margins": margins,
        "tokens": lengths,
    }


def score_bundle(
    bundle: dict[str, Any],
    output_path: Path,
    *,
    device: str | None = None,
    dtype: str | None = None,
    max_depth: int | None = None,
    batch_size: int = 32,
    batch_tokens: int = 16384,
    reference_pairs: int = 16,
) -> dict[str, Any]:
    """Score every pair, checkpointing each pool segment so an interrupted run resumes."""
    import torch

    validate_bundle(bundle)
    depths = [d for d in bundle["pool_depths"] if max_depth is None or d <= max_depth]
    if not depths:
        raise BundleError(f"No pool depth of {bundle['pool_depths']} is <= {max_depth}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or ("float16" if device.startswith("cuda") else "float32")
    scorer = YesNoScorer(bundle["model"], device, dtype)
    environment = {
        **describe_environment(scorer),
        "batch_size": batch_size,
        "batch_tokens": batch_tokens,
    }

    header = {
        "bundle_sha256": bundle["bundle_sha256"],
        "model": bundle["model"],
        "environment": environment,
    }
    checkpoint = output_path.with_name(output_path.name + ".checkpoint.jsonl")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    resuming = checkpoint.exists() and checkpoint.stat().st_size > 0
    done = _read_checkpoint(checkpoint, header) if resuming else {}
    # Rewrite so that a half-written last line never precedes new entries.
    checkpoint.write_text(
        "".join(json.dumps(entry) + "\n" for entry in [header, *done.values()]), encoding="utf-8"
    )

    passages = bundle["passages"]
    queries = bundle["queries"]
    # Shallow segments of every query come first: a run stopped early still has whole depths.
    work = [
        (query, start, end)
        for level in range(len(depths))
        for query in queries
        for start, end in segment_bounds(len(query["passage_ids"]), depths)[level : level + 1]
        if (query["query_id"], start) not in done
    ]
    if done:
        print(f"resuming: {len(done)} segments already scored, {len(work)} to go", flush=True)
    limits = {"batch_size": batch_size, "batch_tokens": batch_tokens}
    if work:  # warm up kernels and caches so the first timed segment is representative
        query, start, end = work[0]
        warm = [passages[pid] for pid in query["passage_ids"][start:end]]
        _score_segment(scorer, query["text"], warm, **limits)

    scored_pairs = 0
    scored_tokens = 0
    began = time.perf_counter()
    with checkpoint.open("a", encoding="utf-8") as log:
        for position, (query, start, end) in enumerate(work, start=1):
            texts = [passages[pid] for pid in query["passage_ids"][start:end]]
            entry = {
                "query_id": query["query_id"],
                "start": start,
                "end": end,
                **_score_segment(scorer, query["text"], texts, **limits),
            }
            done[(query["query_id"], start)] = entry
            log.write(json.dumps(entry) + "\n")
            log.flush()
            scored_pairs += len(texts)
            scored_tokens += sum(entry["tokens"])
            if position % 10 == 0 or position == len(work):
                elapsed = time.perf_counter() - began
                print(
                    f"[{position}/{len(work)} segments] {scored_pairs} pairs, "
                    f"{scored_pairs / elapsed:.2f} pairs/s, {scored_tokens / elapsed:.0f} tok/s",
                    flush=True,
                )

    rows = []
    for query in queries:
        pool = query["passage_ids"][: depths[-1]]
        entries = [done[(query["query_id"], s)] for s, _ in segment_bounds(len(pool), depths)]
        rows.append(
            {
                "query_id": query["query_id"],
                "query_sha256": text_sha256(query["text"]),
                "passage_ids": pool,
                "margins": [m for entry in entries for m in entry["margins"]],
                "tokens": [t for entry in entries for t in entry["tokens"]],
                "segments": [
                    {key: entry[key] for key in ("start", "end", "latency_ms")}
                    for entry in entries
                ],
            }
        )
    max_length = bundle["model"]["max_length"]
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": SCORES_KIND,
        "bundle_sha256": bundle["bundle_sha256"],
        "slice_id": bundle["slice_id"],
        "model": bundle["model"],
        "pool_depths": depths,
        "environment": environment,
        "finished_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "pairs": sum(len(row["passage_ids"]) for row in rows),
        "pairs_at_max_length": sum(t >= max_length for row in rows for t in row["tokens"]),
        "reference_check": (
            reference_check(bundle, scorer, reference_pairs) if reference_pairs > 0 else None
        ),
        "queries": rows,
    }
    result["scores_sha256"] = content_sha256(result, "scores_sha256")
    validate_scores(result, bundle)
    write_json(output_path, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a Candidate Pool bundle.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--max-depth", type=int, default=None, help="score only depths up to this")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batch-tokens", type=int, default=16384, help="padded tokens per batch")
    parser.add_argument("--reference-pairs", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        result = score_bundle(
            read_json(args.bundle),
            args.output,
            device=args.device,
            dtype=args.dtype,
            max_depth=args.max_depth,
            batch_size=args.batch_size,
            batch_tokens=args.batch_tokens,
            reference_pairs=args.reference_pairs,
        )
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.output}: {result['pairs']} pairs on {result['environment']['device_name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
