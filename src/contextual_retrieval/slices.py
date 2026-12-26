from __future__ import annotations

import json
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
    return corpus_path, queries_path


def load_direct_codebase_slice(
    corpus_path: Path,
    queries_path: Path,
    *,
    slice_id: str = "direct-codebase",
    name: str = "Direct Codebase",
) -> BenchmarkSlice:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")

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
    with queries_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            raw_q = json.loads(stripped)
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
        parsed: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    parsed.append(json.loads(stripped))
        return parsed
    raise ValueError(f"Unsupported raw slice file format '{path.suffix}' for {path}")


def load_raw_documents_slice(
    corpus_path: Path,
    queries_path: Path,
    *,
    slice_id: str = "reasoning",
    name: str = "Reasoning — BRIGHT/pony (long_documents)",
    chunk_size: int = 1600,
    chunk_overlap: int = 200,
) -> BenchmarkSlice:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")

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


def load_benchmark_slice(
    registry: RegistryConfig,
    slice_id: str,
    *,
    auto_download: bool = False,
) -> BenchmarkSlice:
    spec = registry.get_slice(slice_id)
    corpus_path, queries_path = _resolve_slice_paths(registry, spec)
    if auto_download and (not corpus_path.exists() or not queries_path.exists()):
        corpus_path, queries_path = ensure_slice_files(registry, slice_id)

    if spec.format == "anthropic_prechunked":
        loaded = load_direct_codebase_slice(
            corpus_path,
            queries_path,
            slice_id=slice_id,
            name=spec.name,
        )
        return loaded.model_copy(update={"relevance_unit": spec.relevance_unit})

    if spec.format == "raw_documents":
        loaded = load_raw_documents_slice(
            corpus_path,
            queries_path,
            slice_id=slice_id,
            name=spec.name,
            chunk_size=spec.chunk_size,
            chunk_overlap=spec.chunk_overlap,
        )
        return loaded.model_copy(update={"relevance_unit": spec.relevance_unit})

    raise ValueError(f"Unsupported benchmark slice format '{spec.format}' for '{slice_id}'")
