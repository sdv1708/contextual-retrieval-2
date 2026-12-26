from __future__ import annotations

from contextual_retrieval.domain import Chunk, Document

_SPLIT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ")


def _find_split_boundary(text: str, min_pos: int, end: int) -> int | None:
    if min_pos >= end:
        return None
    for sep in _SPLIT_SEPARATORS:
        idx = text.rfind(sep, min_pos, end)
        if idx != -1:
            return idx
    return None


def _next_window_start(text: str, start: int, end: int, chunk_overlap: int) -> int:
    if chunk_overlap == 0:
        return end
    candidate = max(start + 1, end - chunk_overlap)
    # Snap overlap forward to a word boundary when one exists inside the overlap window.
    if candidate > start and not text[candidate - 1].isspace():
        ws = candidate
        while ws < end and not text[ws].isspace():
            ws += 1
        while ws < end and text[ws].isspace():
            ws += 1
        if ws < end:
            return ws
    return candidate


def chunk_document(
    doc_id: str,
    content: str,
    *,
    chunk_size: int = 1600,
    chunk_overlap: int = 200,
) -> Document:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {chunk_overlap}")

    text = content.strip()
    if not text:
        return Document(doc_id=doc_id, content=content, chunks=())

    pieces: list[str] = []
    start = 0
    prev_end = 0
    n = len(text)
    min_advance = chunk_overlap + 1

    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        end = min(start + chunk_size, n)
        if end < n:
            # Always advance past prev_end so a chunk never becomes a subset of the prior chunk.
            min_pos = max(start + min_advance, prev_end + 1)
            split_at = _find_split_boundary(text, min_pos, end)
            if split_at is not None:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= n:
            break
        prev_end = end
        while prev_end < n and text[prev_end].isspace():
            prev_end += 1
        start = _next_window_start(text, start, end, chunk_overlap)

    chunks = tuple(
        Chunk(
            chunk_id=f"{doc_id}::chunk_{idx:04d}",
            doc_id=doc_id,
            original_index=idx,
            content=piece,
        )
        for idx, piece in enumerate(pieces)
    )
    return Document(doc_id=doc_id, content=content, chunks=chunks)
