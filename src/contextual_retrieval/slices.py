from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from contextual_retrieval.chunking import chunk_document
from contextual_retrieval.domain import BenchmarkSlice, Chunk, Corpus, Document, Query
from contextual_retrieval.registry import RegistryConfig, SliceSpec


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            tmp_path.write_bytes(response.read())
        tmp_path.replace(destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _resolve_passages_path(registry: RegistryConfig, spec: SliceSpec) -> Path | None:
    if not spec.passages_file:
        return None
    return registry.resolve_path(registry.paths.raw_data_dir) / spec.passages_file


def _resolve_slice_paths(registry: RegistryConfig, spec: SliceSpec) -> tuple[Path, Path]:
    if not spec.corpus_file or not spec.queries_file:
        raise ValueError(f"Benchmark slice '{spec.name}' has no local corpus/queries paths")
    raw_dir = registry.resolve_path(registry.paths.raw_data_dir)
    return raw_dir / spec.corpus_file, raw_dir / spec.queries_file


def ensure_slice_files(
    registry: RegistryConfig,
    slice_id: str,
    *,
    force: bool = False,
) -> tuple[Path, Path]:
    spec = registry.get_slice(slice_id)
    corpus_path, queries_path = _resolve_slice_paths(registry, spec)

    if force or not corpus_path.exists():
        if not spec.corpus_url:
            raise ValueError(f"No corpus_url configured for benchmark slice '{slice_id}'")
        _download_file(spec.corpus_url, corpus_path)
    if force or not queries_path.exists():
        if not spec.queries_url:
            raise ValueError(f"No queries_url configured for benchmark slice '{slice_id}'")
        _download_file(spec.queries_url, queries_path)
    passages_path = _resolve_passages_path(registry, spec)
    if passages_path is not None and (force or not passages_path.exists()):
        if not spec.passages_url:
            raise ValueError(f"No passages_url configured for benchmark slice '{slice_id}'")
        _download_file(spec.passages_url, passages_path)
    return corpus_path, queries_path


def _require_slice_files(corpus_path: Path, queries_path: Path) -> None:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_direct_codebase_slice(
    corpus_path: Path,
    queries_path: Path,
    *,
    slice_id: str = "direct-codebase",
    name: str = "Direct Codebase",
) -> BenchmarkSlice:
    _require_slice_files(corpus_path, queries_path)

    with corpus_path.open("r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    documents: list[Document] = []
    seen_chunk_ids: set[str] = set()
    chunk_lookup: dict[tuple[str, int], str] = {}

    for raw_doc in raw_docs:
        doc_id = str(raw_doc["doc_id"])
        doc_uuid = str(raw_doc["original_uuid"])
        doc_content = str(raw_doc.get("content", ""))

        doc_chunks: list[Chunk] = []
        for raw_chunk in raw_doc["chunks"]:
            chunk_id = str(raw_chunk["chunk_id"])
            original_index = int(raw_chunk["original_index"])
            if chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id in corpus: {chunk_id}")
            seen_chunk_ids.add(chunk_id)

            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_uuid=doc_uuid,
                original_index=original_index,
                content=str(raw_chunk["content"]),
            )
            doc_chunks.append(chunk)
            chunk_lookup[(doc_uuid, original_index)] = chunk_id

        documents.append(
            Document(
                doc_id=doc_id,
                doc_uuid=doc_uuid,
                content=doc_content,
                chunks=tuple(doc_chunks),
            )
        )

    queries: list[Query] = []
    for idx, raw_q in enumerate(_read_jsonl(queries_path)):
        golden_units: list[str] = []
        for pair in raw_q["golden_chunk_uuids"]:
            key = (str(pair[0]), int(pair[1]))
            if key not in chunk_lookup:
                raise ValueError(
                    f"Golden chunk {key} referenced by query #{idx} was not found in corpus"
                )
            resolved_id = chunk_lookup[key]
            if resolved_id not in golden_units:
                golden_units.append(resolved_id)

        queries.append(
            Query(
                query_id=f"q_{idx:04d}",
                text=str(raw_q["query"]),
                golden_relevance_units=tuple(golden_units),
            )
        )

    return BenchmarkSlice(
        slice_id=slice_id,
        name=name,
        relevance_unit="chunk",
        corpus=Corpus(slice_id=slice_id, documents=tuple(documents)),
        queries=tuple(queries),
    )


def _read_tabular_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
        return rows
    if suffix == ".jsonl":
        return _read_jsonl(path)
    raise ValueError(f"Unsupported raw slice file format '{path.suffix}' for {path}")


def load_bright_long_documents_slice(
    corpus_path: Path,
    queries_path: Path,
    *,
    slice_id: str = "reasoning",
    name: str = "Reasoning — BRIGHT/pony (long_documents)",
    chunk_size: int = 1600,
    chunk_overlap: int = 200,
) -> BenchmarkSlice:
    _require_slice_files(corpus_path, queries_path)

    raw_docs = _read_tabular_rows(corpus_path)
    documents: list[Document] = []
    seen_doc_ids: set[str] = set()

    for raw_doc in raw_docs:
        doc_id = str(raw_doc["id"])
        if doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id in corpus: {doc_id}")
        seen_doc_ids.add(doc_id)
        documents.append(
            chunk_document(
                doc_id,
                str(raw_doc["content"]),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    raw_queries = _read_tabular_rows(queries_path)
    queries: list[Query] = []
    seen_query_ids: set[str] = set()

    for idx, raw_q in enumerate(raw_queries):
        query_id = str(raw_q.get("id", f"q_{idx:04d}"))
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id in queries: {query_id}")
        seen_query_ids.add(query_id)

        gold_raw = raw_q.get("gold_ids_long")
        if not gold_raw:
            raise ValueError(f"Query '{query_id}' has no gold_ids_long entries")

        golden_units: list[str] = []
        for raw_gold_id in gold_raw:
            gold_id = str(raw_gold_id)
            if gold_id not in seen_doc_ids:
                raise ValueError(
                    f"Golden document '{gold_id}' referenced by query '{query_id}' "
                    "was not found in corpus"
                )
            if gold_id not in golden_units:
                golden_units.append(gold_id)

        queries.append(
            Query(
                query_id=query_id,
                text=str(raw_q["query"]),
                golden_relevance_units=tuple(golden_units),
            )
        )

    return BenchmarkSlice(
        slice_id=slice_id,
        name=name,
        relevance_unit="document",
        corpus=Corpus(slice_id=slice_id, documents=tuple(documents)),
        queries=tuple(queries),
    )


_PASSAGE_ID_PATTERN = re.compile(r"^(?P<stem>.+)_(?P<index>\d+)(?P<suffix>\.[A-Za-z0-9]+)$")


def split_bright_passage_id(passage_id: str) -> tuple[str, int]:
    """Map an official BRIGHT passage id (``<name>_<n>.txt``) to (parent long-doc id, n)."""
    match = _PASSAGE_ID_PATTERN.match(passage_id)
    if match is None:
        raise ValueError(f"BRIGHT passage id '{passage_id}' does not match '<name>_<n>.<ext>'")
    return match["stem"] + match["suffix"], int(match["index"])


def load_bright_passages_slice(
    long_documents_path: Path,
    queries_path: Path,
    passages_path: Path,
    *,
    slice_id: str = "reasoning-official",
    name: str = "Reasoning — BRIGHT/pony (official documents split)",
) -> BenchmarkSlice:
    """Official BRIGHT setting: every pre-split passage is one Chunk scored against ``gold_ids``.

    The matching ``long_documents`` page is attached as the parent Document so that
    contextualization stages (V1/V2) see real surrounding context. Retrieval and scoring
    stay at passage level, exactly as in the BRIGHT leaderboard protocol.
    """
    _require_slice_files(long_documents_path, queries_path)
    if not passages_path.exists():
        raise FileNotFoundError(f"Passages file not found: {passages_path}")

    parent_content: dict[str, str] = {}
    for raw_doc in _read_tabular_rows(long_documents_path):
        doc_id = str(raw_doc["id"])
        if doc_id in parent_content:
            raise ValueError(f"Duplicate doc_id in long documents: {doc_id}")
        parent_content[doc_id] = str(raw_doc["content"])

    grouped: dict[str, list[tuple[int, str, str]]] = {}
    all_passage_ids: set[str] = set()
    empty_passage_ids: set[str] = set()
    for raw_passage in _read_tabular_rows(passages_path):
        passage_id = str(raw_passage["id"])
        if passage_id in all_passage_ids:
            raise ValueError(f"Duplicate passage id in corpus: {passage_id}")
        all_passage_ids.add(passage_id)
        parent_id, index = split_bright_passage_id(passage_id)
        if parent_id not in parent_content:
            raise ValueError(
                f"Passage '{passage_id}' maps to parent '{parent_id}', "
                "which is missing from the long documents file"
            )
        content = str(raw_passage["content"])
        if not content.strip():
            # Embedding APIs reject empty inputs; an empty passage can never be retrieved.
            empty_passage_ids.add(passage_id)
            continue
        grouped.setdefault(parent_id, []).append((index, passage_id, content))

    documents: list[Document] = []
    for parent_id, passages in grouped.items():
        passages.sort(key=lambda item: item[0])
        documents.append(
            Document(
                doc_id=parent_id,
                content=parent_content[parent_id],
                chunks=tuple(
                    Chunk(
                        chunk_id=passage_id,
                        doc_id=parent_id,
                        original_index=index,
                        content=content,
                    )
                    for index, passage_id, content in passages
                ),
            )
        )

    queries: list[Query] = []
    seen_query_ids: set[str] = set()
    for idx, raw_q in enumerate(_read_tabular_rows(queries_path)):
        query_id = str(raw_q.get("id", f"q_{idx:04d}"))
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id in queries: {query_id}")
        seen_query_ids.add(query_id)

        excluded = [str(e) for e in (raw_q.get("excluded_ids") or []) if str(e) != "N/A"]
        if excluded:
            raise ValueError(
                f"Query '{query_id}' has excluded_ids {excluded}; per-query exclusion "
                "is not supported by this loader"
            )

        gold_raw = raw_q.get("gold_ids")
        if not gold_raw:
            raise ValueError(f"Query '{query_id}' has no gold_ids entries")
        golden_units: list[str] = []
        for raw_gold_id in gold_raw:
            gold_id = str(raw_gold_id)
            if gold_id in empty_passage_ids:
                raise ValueError(
                    f"Golden passage '{gold_id}' of query '{query_id}' is empty and not indexed"
                )
            if gold_id not in all_passage_ids:
                raise ValueError(
                    f"Golden passage '{gold_id}' referenced by query '{query_id}' "
                    "was not found in corpus"
                )
            if gold_id not in golden_units:
                golden_units.append(gold_id)

        queries.append(
            Query(
                query_id=query_id,
                text=str(raw_q["query"]),
                golden_relevance_units=tuple(golden_units),
            )
        )

    return BenchmarkSlice(
        slice_id=slice_id,
        name=name,
        relevance_unit="chunk",
        corpus=Corpus(slice_id=slice_id, documents=tuple(documents)),
        queries=tuple(queries),
    )


def load_benchmark_slice(
    registry: RegistryConfig,
    slice_id: str,
    *,
    auto_download: bool = False,
) -> BenchmarkSlice:
    spec = registry.get_slice(slice_id)
    corpus_path, queries_path = _resolve_slice_paths(registry, spec)
    passages_path = _resolve_passages_path(registry, spec)
    missing_passages = passages_path is not None and not passages_path.exists()
    if auto_download and (
        not corpus_path.exists() or not queries_path.exists() or missing_passages
    ):
        corpus_path, queries_path = ensure_slice_files(registry, slice_id)

    if spec.format == "bright_passages":
        if passages_path is None:
            raise ValueError(f"Benchmark slice '{slice_id}' has no passages_file configured")
        return load_bright_passages_slice(
            corpus_path,
            queries_path,
            passages_path,
            slice_id=slice_id,
            name=spec.name,
        )

    if spec.format == "anthropic_prechunked":
        return load_direct_codebase_slice(
            corpus_path,
            queries_path,
            slice_id=slice_id,
            name=spec.name,
        )

    if spec.format == "raw_documents":
        return load_bright_long_documents_slice(
            corpus_path,
            queries_path,
            slice_id=slice_id,
            name=spec.name,
            chunk_size=spec.chunk_size,
            chunk_overlap=spec.chunk_overlap,
        )

    raise ValueError(f"Unsupported benchmark slice format '{spec.format}' for '{slice_id}'")
