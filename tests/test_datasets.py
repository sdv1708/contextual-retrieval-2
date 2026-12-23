import json
from pathlib import Path

import pytest

from contextual_retrieval.datasets import load_direct_codebase_slice


def _write_fixture_dataset(tmp_path: Path) -> tuple[Path, Path]:
    corpus_path = tmp_path / "codebase_chunks.json"
    queries_path = tmp_path / "evaluation_set.jsonl"

    docs = [
        {
            "doc_id": "doc_1",
            "original_uuid": "uuid-doc-1",
            "content": "full document one content",
            "chunks": [
                {"chunk_id": "doc_1_chunk_0", "original_index": 0, "content": "chunk 1.0"},
                {"chunk_id": "doc_1_chunk_1", "original_index": 1, "content": "chunk 1.1"},
            ],
        },
        {
            "doc_id": "doc_2",
            "original_uuid": "uuid-doc-2",
            "content": "full document two content",
            "chunks": [
                {"chunk_id": "doc_2_chunk_0", "original_index": 0, "content": "chunk 2.0"},
            ],
        },
    ]
    corpus_path.write_text(json.dumps(docs), encoding="utf-8")

    queries = [
        {
            "query": "First question?",
            "answer": "First answer.",
            "golden_doc_uuids": ["uuid-doc-1"],
            "golden_chunk_uuids": [["uuid-doc-1", 1]],
        },
        {
            "query": "Multi-gold question?",
            "answer": "Second answer.",
            "golden_doc_uuids": ["uuid-doc-1", "uuid-doc-2"],
            "golden_chunk_uuids": [["uuid-doc-1", 0], ["uuid-doc-2", 0]],
        },
    ]
    queries_path.write_text(
        "\n".join(json.dumps(q) for q in queries) + "\n",
        encoding="utf-8",
    )
    return corpus_path, queries_path


def test_load_direct_codebase_slice_resolves_documents_chunks_and_goldens(tmp_path: Path) -> None:
    corpus_path, queries_path = _write_fixture_dataset(tmp_path)

    benchmark_slice = load_direct_codebase_slice(corpus_path, queries_path)

    assert benchmark_slice.slice_id == "direct-codebase"
    assert benchmark_slice.relevance_unit == "chunk"
    assert len(benchmark_slice.corpus.documents) == 2
    assert len(benchmark_slice.corpus.chunks) == 3

    chunk_1_1 = benchmark_slice.corpus.chunks[1]
    assert chunk_1_1.chunk_id == "doc_1_chunk_1"
    assert chunk_1_1.doc_id == "doc_1"
    assert chunk_1_1.doc_uuid == "uuid-doc-1"
    assert chunk_1_1.original_index == 1

    assert len(benchmark_slice.queries) == 2
    assert benchmark_slice.queries[0].query_id == "q_0000"
    assert benchmark_slice.queries[0].golden_relevance_units == ("doc_1_chunk_1",)
    assert benchmark_slice.queries[1].query_id == "q_0001"
    assert benchmark_slice.queries[1].golden_relevance_units == (
        "doc_1_chunk_0",
        "doc_2_chunk_0",
    )


def test_load_direct_codebase_slice_raises_on_missing_golden_chunk(tmp_path: Path) -> None:
    corpus_path, queries_path = _write_fixture_dataset(tmp_path)
    queries_path.write_text(
        json.dumps(
            {
                "query": "Broken query",
                "golden_chunk_uuids": [["uuid-does-not-exist", 99]],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Golden chunk"):
        load_direct_codebase_slice(corpus_path, queries_path)


def test_load_real_anthropic_dataset_when_downloaded() -> None:
    corpus_path = Path("data/raw/anthropic_codebase/codebase_chunks.json")
    queries_path = Path("data/raw/anthropic_codebase/evaluation_set.jsonl")
    if not (corpus_path.exists() and queries_path.exists()):
        pytest.skip("Real Anthropic dataset not downloaded locally")

    benchmark_slice = load_direct_codebase_slice(corpus_path, queries_path)

    assert len(benchmark_slice.corpus.documents) == 90
    assert len(benchmark_slice.corpus.chunks) == 737
    assert len(benchmark_slice.queries) == 248
    assert all(len(q.golden_relevance_units) >= 1 for q in benchmark_slice.queries)
