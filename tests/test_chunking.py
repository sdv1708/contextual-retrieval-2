import pytest

from contextual_retrieval.chunking import chunk_document


def test_short_document_produces_single_deterministic_chunk() -> None:
    doc = chunk_document("Pony/1_variables.txt", "  Variables bind names to values.  ")

    assert doc.doc_id == "Pony/1_variables.txt"
    assert doc.doc_uuid is None
    assert len(doc.chunks) == 1
    chunk = doc.chunks[0]
    assert chunk.chunk_id == "Pony/1_variables.txt::chunk_0000"
    assert chunk.doc_id == "Pony/1_variables.txt"
    assert chunk.original_index == 0
    assert chunk.content == "Variables bind names to values."


def test_long_document_splits_within_bounds_with_overlap_and_parent_links() -> None:
    paragraphs = [f"Paragraph {i}: " + ("pony " * 12) for i in range(6)]
    content = "\n\n".join(paragraphs)

    doc_a = chunk_document("Pony/guide.txt", content, chunk_size=160, chunk_overlap=30)
    doc_b = chunk_document("Pony/guide.txt", content, chunk_size=160, chunk_overlap=30)

    assert doc_a == doc_b
    assert len(doc_a.chunks) >= 3
    for idx, chunk in enumerate(doc_a.chunks):
        assert chunk.chunk_id == f"Pony/guide.txt::chunk_{idx:04d}"
        assert chunk.doc_id == "Pony/guide.txt"
        assert chunk.original_index == idx
        assert 0 < len(chunk.content) <= 160

    for i in range(6):
        assert any(f"Paragraph {i}:" in chunk.content for chunk in doc_a.chunks)

    # Adjacent chunks carry overlapping tail text into the following chunk.
    for prev_chunk, next_chunk in zip(doc_a.chunks, doc_a.chunks[1:], strict=False):
        tail_token = prev_chunk.content.split()[-1]
        assert tail_token in next_chunk.content


def test_unbreakable_long_token_hard_splits_with_overlap() -> None:
    token = "a" * 50 + "b" * 50 + "c" * 50
    doc = chunk_document("Pony/raw.txt", token, chunk_size=60, chunk_overlap=10)

    assert len(doc.chunks) == 3
    assert all(len(c.content) <= 60 for c in doc.chunks)
    assert doc.chunks[0].content == "a" * 50 + "b" * 10
    assert doc.chunks[1].content == "b" * 50 + "c" * 10
    assert doc.chunks[2].content == "c" * 50


def test_empty_or_whitespace_document_produces_no_chunks() -> None:
    doc = chunk_document("Pony/empty.txt", "   \n\n\t  ")

    assert doc.doc_id == "Pony/empty.txt"
    assert doc.chunks == ()


def test_short_prefix_before_paragraph_break_never_emits_duplicate_subset() -> None:
    tail_block = "".join(f"{i:04d}" for i in range(500))
    content = ("x" * 210) + "\n\n" + tail_block
    doc = chunk_document("Pony/edge.txt", content, chunk_size=1600, chunk_overlap=200)

    assert len(doc.chunks) == 3
    for prev_chunk, next_chunk in zip(doc.chunks, doc.chunks[1:], strict=False):
        assert next_chunk.content not in prev_chunk.content


def test_invalid_chunk_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_document("doc", "hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document("doc", "hello", chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document("doc", "hello", chunk_size=100, chunk_overlap=100)
