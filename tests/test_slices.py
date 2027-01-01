import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from contextual_retrieval.registry import SliceSpec
from contextual_retrieval.slices import (
    load_bright_long_documents_slice,
    load_bright_passages_slice,
    load_direct_codebase_slice,
)


def _write_fixture_slice_files(tmp_path: Path) -> tuple[Path, Path]:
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
            "golden_chunk_uuids": [["uuid-doc-1", 1]],
        },
        {
            "query": "Multi-gold question?",
            "golden_chunk_uuids": [["uuid-doc-1", 0], ["uuid-doc-2", 0]],
        },
    ]
    queries_path.write_text(
        "\n".join(json.dumps(q) for q in queries) + "\n",
        encoding="utf-8",
    )
    return corpus_path, queries_path


def test_load_direct_codebase_slice_resolves_documents_chunks_and_goldens(tmp_path: Path) -> None:
    corpus_path, queries_path = _write_fixture_slice_files(tmp_path)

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
    corpus_path, queries_path = _write_fixture_slice_files(tmp_path)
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


def test_load_real_direct_codebase_slice_when_downloaded() -> None:
    corpus_path = Path("data/raw/anthropic_codebase/codebase_chunks.json")
    queries_path = Path("data/raw/anthropic_codebase/evaluation_set.jsonl")
    if not (corpus_path.exists() and queries_path.exists()):
        pytest.skip("Real Direct Codebase slice files not downloaded locally")

    benchmark_slice = load_direct_codebase_slice(corpus_path, queries_path)

    assert len(benchmark_slice.corpus.documents) == 90
    assert len(benchmark_slice.corpus.chunks) == 737
    assert len(benchmark_slice.queries) == 248
    assert all(len(q.golden_relevance_units) >= 1 for q in benchmark_slice.queries)


def test_load_raw_documents_slice_parquet_chunks_and_resolves_gold_docs(tmp_path: Path) -> None:
    corpus_path = tmp_path / "long_documents.parquet"
    queries_path = tmp_path / "examples.parquet"

    long_content = "\n\n".join(f"Section {i}: " + ("pony capability " * 10) for i in range(4))
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "Pony/1_variables.txt", "content": long_content},
                {"id": "Pony/2_ops.txt", "content": "Short operators reference."},
            ]
        ),
        corpus_path,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "0",
                    "query": "How do variables and operators work?",
                    "gold_ids_long": [
                        "Pony/1_variables.txt",
                        "Pony/2_ops.txt",
                        "Pony/1_variables.txt",
                    ],
                    "excluded_ids": ["N/A"],
                },
                {
                    "id": "1",
                    "query": "Explain operators.",
                    "gold_ids_long": ["Pony/2_ops.txt"],
                    "excluded_ids": ["N/A"],
                },
            ]
        ),
        queries_path,
    )

    loaded = load_bright_long_documents_slice(
        corpus_path,
        queries_path,
        chunk_size=220,
        chunk_overlap=30,
    )

    assert loaded.slice_id == "reasoning"
    assert loaded.relevance_unit == "document"
    assert len(loaded.corpus.documents) == 2
    assert len(loaded.corpus.documents[0].chunks) >= 2
    assert len(loaded.corpus.documents[1].chunks) == 1

    known_doc_ids = {doc.doc_id for doc in loaded.corpus.documents}
    for doc in loaded.corpus.documents:
        for idx, chunk in enumerate(doc.chunks):
            assert chunk.doc_id == doc.doc_id
            assert chunk.chunk_id == f"{doc.doc_id}::chunk_{idx:04d}"
            assert chunk.original_index == idx
            assert chunk.doc_id in known_doc_ids

    assert len(loaded.queries) == 2
    assert loaded.queries[0].query_id == "0"
    assert loaded.queries[0].golden_relevance_units == (
        "Pony/1_variables.txt",
        "Pony/2_ops.txt",
    )
    assert loaded.queries[1].golden_relevance_units == ("Pony/2_ops.txt",)


def test_load_raw_documents_slice_jsonl_and_validation_errors(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    queries_path = tmp_path / "queries.jsonl"

    corpus_path.write_text(
        json.dumps({"id": "doc_a", "content": "Alpha body"}) + "\n",
        encoding="utf-8",
    )
    queries_path.write_text(
        json.dumps({"id": "q0", "query": "Find missing", "gold_ids_long": ["doc_missing"]}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Golden document"):
        load_bright_long_documents_slice(corpus_path, queries_path)

    corpus_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "doc_a", "content": "One"}),
                json.dumps({"id": "doc_a", "content": "Duplicate"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    queries_path.write_text(
        json.dumps({"id": "q0", "query": "Find alpha", "gold_ids_long": ["doc_a"]}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate doc_id"):
        load_bright_long_documents_slice(corpus_path, queries_path)


def test_slice_spec_rejects_mismatched_format_and_relevance_unit() -> None:
    with pytest.raises(ValueError, match="relevance_unit"):
        SliceSpec(name="Bad", format="raw_documents", relevance_unit="chunk")
    with pytest.raises(ValueError, match="relevance_unit"):
        SliceSpec(name="Bad", format="anthropic_prechunked", relevance_unit="document")


def test_load_real_bright_pony_slice_when_downloaded() -> None:
    corpus_path = Path("data/raw/bright_pony/long_documents.parquet")
    queries_path = Path("data/raw/bright_pony/examples.parquet")
    if not (corpus_path.exists() and queries_path.exists()):
        pytest.skip("Real BRIGHT/pony slice files not downloaded locally")

    loaded = load_bright_long_documents_slice(corpus_path, queries_path)

    assert loaded.relevance_unit == "document"
    assert len(loaded.corpus.documents) == 577
    assert len(loaded.corpus.chunks) > len(loaded.corpus.documents)
    assert len(loaded.queries) == 112
    doc_ids = {doc.doc_id for doc in loaded.corpus.documents}
    assert all(chunk.doc_id in doc_ids for chunk in loaded.corpus.chunks)
    assert all(len(q.golden_relevance_units) >= 1 for q in loaded.queries)
    assert all(
        gold_id in doc_ids for q in loaded.queries for gold_id in q.golden_relevance_units
    )


def _write_bright_passages_fixture(
    tmp_path: Path,
    *,
    passages: list[dict[str, str]] | None = None,
    queries: list[dict[str, object]] | None = None,
) -> tuple[Path, Path, Path]:
    long_path = tmp_path / "long_documents.parquet"
    queries_path = tmp_path / "examples.parquet"
    passages_path = tmp_path / "documents.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "Pony/a_b.txt", "content": "alpha one. alpha two. alpha three."},
                {"id": "Pony/c.txt", "content": "gamma only."},
            ]
        ),
        long_path,
    )
    pq.write_table(
        pa.Table.from_pylist(
            passages
            or [
                {"id": "Pony/a_b_10.txt", "content": "alpha three."},
                {"id": "Pony/a_b_2.txt", "content": "alpha two."},
                {"id": "Pony/a_b_1.txt", "content": "alpha one."},
                {"id": "Pony/c_1.txt", "content": "gamma only."},
                {"id": "Pony/c_2.txt", "content": "   "},
            ]
        ),
        passages_path,
    )
    pq.write_table(
        pa.Table.from_pylist(
            queries
            or [
                {
                    "id": "0",
                    "query": "which alpha?",
                    "gold_ids": ["Pony/a_b_2.txt", "Pony/c_1.txt"],
                    "gold_ids_long": ["Pony/a_b.txt"],
                    "excluded_ids": ["N/A"],
                }
            ]
        ),
        queries_path,
    )
    return long_path, queries_path, passages_path


def test_load_bright_passages_slice_uses_official_passages_with_parent_context(
    tmp_path: Path,
) -> None:
    loaded = load_bright_passages_slice(*_write_bright_passages_fixture(tmp_path))

    assert loaded.relevance_unit == "chunk"
    assert [doc.doc_id for doc in loaded.corpus.documents] == ["Pony/a_b.txt", "Pony/c.txt"]
    first = loaded.corpus.documents[0]
    assert first.content == "alpha one. alpha two. alpha three."
    # Passages are ordered numerically (1, 2, 10), never lexicographically, and never re-chunked.
    assert [c.chunk_id for c in first.chunks] == [
        "Pony/a_b_1.txt",
        "Pony/a_b_2.txt",
        "Pony/a_b_10.txt",
    ]
    assert [c.content for c in first.chunks] == ["alpha one.", "alpha two.", "alpha three."]
    # Whitespace-only passages cannot be embedded and are left out of the index.
    assert [c.chunk_id for c in loaded.corpus.documents[1].chunks] == ["Pony/c_1.txt"]
    assert loaded.queries[0].golden_relevance_units == ("Pony/a_b_2.txt", "Pony/c_1.txt")


def test_load_bright_passages_slice_rejects_unsupported_inputs(tmp_path: Path) -> None:
    def query(**overrides: object) -> list[dict[str, object]]:
        base: dict[str, object] = {
            "id": "0",
            "query": "q",
            "gold_ids": ["Pony/a_b_1.txt"],
            "gold_ids_long": ["Pony/a_b.txt"],
            "excluded_ids": ["N/A"],
        }
        return [{**base, **overrides}]

    cases: list[tuple[str, dict[str, object]]] = [
        ("excluded_ids", {"queries": query(excluded_ids=["Pony/c_1.txt"])}),
        ("not found in corpus", {"queries": query(gold_ids=["Pony/zzz_1.txt"])}),
        ("empty and not indexed", {"queries": query(gold_ids=["Pony/c_2.txt"])}),
        ("missing from the long", {"passages": [{"id": "Pony/zzz_1.txt", "content": "x"}]}),
        ("does not match", {"passages": [{"id": "Pony/c.txt", "content": "x"}]}),
    ]
    for idx, (message, kwargs) in enumerate(cases):
        case_dir = tmp_path / str(idx)
        case_dir.mkdir()
        paths = _write_bright_passages_fixture(case_dir, **kwargs)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=message):
            load_bright_passages_slice(*paths)


def test_slice_spec_bright_passages_requires_chunk_unit_and_passages_file() -> None:
    with pytest.raises(ValueError, match="passages_file"):
        SliceSpec(name="Bad", format="bright_passages", relevance_unit="chunk")
    with pytest.raises(ValueError, match="relevance_unit"):
        SliceSpec(
            name="Bad", format="bright_passages", relevance_unit="document", passages_file="p"
        )


def test_load_real_bright_pony_official_slice_when_downloaded() -> None:
    base = Path("data/raw/bright_pony")
    paths = (
        base / "long_documents.parquet",
        base / "examples.parquet",
        base / "documents.parquet",
    )
    if not all(path.exists() for path in paths):
        pytest.skip("Real BRIGHT/pony official passages not downloaded locally")

    loaded = load_bright_passages_slice(*paths)

    assert loaded.relevance_unit == "chunk"
    assert len(loaded.queries) == 112
    chunk_ids = {chunk.chunk_id for chunk in loaded.corpus.chunks}
    assert all(g in chunk_ids for q in loaded.queries for g in q.golden_relevance_units)
