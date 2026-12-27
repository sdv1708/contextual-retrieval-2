from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from contextual_retrieval.domain import Chunk, CompressionConfig, RetrievedChunk

COMPRESSED_VECTORS_FILE = "dense_vectors.bin"
RESCORE_VECTORS_FILE = "rescore_vectors.f32"
COMPRESSION_META_FILE = "compression_meta.json"
_INT8_BLOCK_ROWS = 256


class _CompressedStoreMeta(BaseModel):
    config: CompressionConfig
    count: int
    scalar_offset: float = 0.0
    scalar_scale: float = 1.0
    chunk_ids: list[str]
    doc_ids: list[str]


def slice_matryoshka_vectors(
    vectors: Sequence[Sequence[float]],
    target_dim: int,
) -> npt.NDArray[np.float32]:
    """Truncate vectors to target_dim and L2-renormalize each row."""
    if target_dim <= 0:
        raise ValueError(f"target_dim must be positive, got {target_dim}")
    if not vectors:
        return np.zeros((0, target_dim), dtype=np.float32)

    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vector matrix, got shape {arr.shape}")
    if arr.shape[1] < target_dim:
        raise ValueError(
            f"Cannot slice to {target_dim}d from source dimension {arr.shape[1]}d"
        )

    sliced = np.ascontiguousarray(arr[:, :target_dim], dtype=np.float32)
    norms = np.linalg.norm(sliced.astype(np.float64), axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray((sliced / safe_norms).astype(np.float32))


def slice_matryoshka_vector(
    vector: Sequence[float],
    target_dim: int,
) -> npt.NDArray[np.float32]:
    """Truncate a single vector to target_dim and L2-renormalize it."""
    if target_dim <= 0:
        raise ValueError(f"target_dim must be positive, got {target_dim}")
    if len(vector) < target_dim:
        raise ValueError(
            f"Cannot slice query to {target_dim}d from source dimension {len(vector)}d"
        )
    vec = np.asarray(vector[:target_dim], dtype=np.float32)
    norm = float(np.linalg.norm(vec.astype(np.float64)))
    if norm == 0.0:
        return np.zeros(target_dim, dtype=np.float32)
    return np.ascontiguousarray((vec / np.float64(norm)).astype(np.float32))


def fit_scalar_quantizer(
    matrix: npt.NDArray[np.float32],
    quantile: float = 0.99,
) -> tuple[float, float]:
    """Fit asymmetric uint8 scalar quantization (offset, scale) with optional quantile clipping."""
    if not (0.5 < quantile <= 1.0):
        raise ValueError(f"scalar quantile must be in (0.5, 1.0], got {quantile}")
    if matrix.size == 0:
        return 0.0, 1.0

    if quantile < 1.0:
        tail = (1.0 - quantile) / 2.0
        bounds = np.quantile(matrix, [tail, 1.0 - tail])
        lo, hi = float(bounds[0]), float(bounds[1])
        if hi <= lo:
            lo, hi = float(matrix.min()), float(matrix.max())
    else:
        lo, hi = float(matrix.min()), float(matrix.max())

    if hi <= lo:
        return lo, 1.0
    return lo, (hi - lo) / 255.0


def quantize_scalar_u8(
    matrix: npt.NDArray[np.float32],
    offset: float,
    scale: float,
) -> npt.NDArray[np.uint8]:
    scaled = np.rint((matrix.astype(np.float64) - offset) / scale)
    return np.ascontiguousarray(np.clip(scaled, 0.0, 255.0).astype(np.uint8))


def quantize_binary_packed(matrix: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    return np.ascontiguousarray(np.packbits(matrix > 0.0, axis=1))


def _pad_bytes_to_u64(packed: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint64]:
    """Zero-pad trailing byte axis to an 8-byte boundary for fast 64-bit XOR+popcount."""
    n_bytes = packed.shape[-1]
    rem = n_bytes % 8
    if rem != 0:
        pad = 8 - rem
        pad_width = ((0, 0), (0, pad)) if packed.ndim == 2 else ((0, pad),)
        packed = np.pad(packed, pad_width, mode="constant", constant_values=0)
    return np.ascontiguousarray(packed).view(np.uint64)


def _select_top_k_indices(
    scores: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    chunk_ids: Sequence[str],
    k: int,
) -> npt.NDArray[np.intp]:
    """Select top-k indices in O(N) with exact (-score, chunk_id) boundary tie-breaking."""
    n = scores.shape[0]
    if k >= n:
        return np.arange(n, dtype=np.intp)
    # argpartition places the k-th largest element at index k - 1 of -scores.
    part = np.argpartition(-scores, k - 1)
    thresh = scores[int(part[k - 1])]
    above = np.flatnonzero(scores > thresh)
    remaining = k - above.shape[0]
    if remaining <= 0:
        return above[:k]
    tied = np.flatnonzero(scores == thresh)
    if tied.shape[0] > remaining:
        tied_sorted = sorted((int(idx) for idx in tied), key=lambda idx: chunk_ids[idx])
        chosen_tied = np.asarray(tied_sorted[:remaining], dtype=np.intp)
    else:
        chosen_tied = tied[:remaining]
    return np.concatenate((above, chosen_tied))


class CompressedDenseStore:
    """Disk-backed compressed dense vector store (float32, scalar int8, 1-bit binary + rescore)."""

    def __init__(
        self,
        collection_dir: Path,
        meta: _CompressedStoreMeta,
        *,
        f32_matrix: npt.NDArray[np.float32] | None = None,
        u8_matrix: npt.NDArray[np.uint8] | None = None,
        bin_matrix: npt.NDArray[np.uint8] | None = None,
        rescore_mm: np.memmap[tuple[int, ...], np.dtype[np.float32]] | None = None,
    ) -> None:
        self.collection_dir = collection_dir
        self._meta = meta
        self._config = meta.config
        self._count = meta.count
        self._chunk_ids = meta.chunk_ids
        self._doc_ids = meta.doc_ids
        self._f32 = f32_matrix
        self._u8 = u8_matrix
        self._u8_row_sums: npt.NDArray[np.float64] | None = (
            u8_matrix.sum(axis=1, dtype=np.float64) if u8_matrix is not None else None
        )
        block_rows = min(_INT8_BLOCK_ROWS, max(1, meta.count))
        self._int8_buf: npt.NDArray[np.float32] | None = (
            np.empty((block_rows, meta.config.dimensions), dtype=np.float32)
            if u8_matrix is not None
            else None
        )
        self._bin64: npt.NDArray[np.uint64] | None = (
            _pad_bytes_to_u64(bin_matrix) if bin_matrix is not None else None
        )
        self._rescore_mm = rescore_mm
        self._closed = False

    @property
    def config(self) -> CompressionConfig:
        return self._config

    @property
    def count(self) -> int:
        return self._count

    def __enter__(self) -> CompressedDenseStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        if self._rescore_mm is not None:
            mmap_obj = getattr(self._rescore_mm, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            self._rescore_mm = None

    @classmethod
    def build(
        cls,
        collection_dir: Path,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        config: CompressionConfig,
    ) -> CompressedDenseStore:
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) != vector count ({len(vectors)})")

        collection_dir.mkdir(parents=True, exist_ok=True)
        vec_path = collection_dir / COMPRESSED_VECTORS_FILE
        rescore_path = collection_dir / RESCORE_VECTORS_FILE
        meta_path = collection_dir / COMPRESSION_META_FILE

        mat = slice_matryoshka_vectors(vectors, config.dimensions)
        count = len(chunks)
        offset = 0.0
        scale = 1.0
        f32_mat: npt.NDArray[np.float32] | None = None
        u8_mat: npt.NDArray[np.uint8] | None = None
        bin_mat: npt.NDArray[np.uint8] | None = None

        if config.precision == "float32":
            mat.astype("<f4", copy=False).tofile(vec_path)
            f32_mat = mat
        elif config.precision == "int8":
            offset, scale = fit_scalar_quantizer(mat, quantile=config.scalar_quantile)
            u8_mat = quantize_scalar_u8(mat, offset, scale)
            u8_mat.tofile(vec_path)
        else:
            bin_mat = quantize_binary_packed(mat)
            bin_mat.tofile(vec_path)

        rescore_mm: np.memmap[tuple[int, ...], np.dtype[np.float32]] | None = None
        if config.rescore:
            mat.astype("<f4", copy=False).tofile(rescore_path)
            if count > 0:
                rescore_mm = np.memmap(
                    rescore_path,
                    dtype=np.dtype("<f4"),
                    mode="r",
                    shape=(count, config.dimensions),
                )
        elif rescore_path.exists():
            rescore_path.unlink()

        meta = _CompressedStoreMeta(
            config=config,
            count=count,
            scalar_offset=offset,
            scalar_scale=scale,
            chunk_ids=[c.chunk_id for c in chunks],
            doc_ids=[c.doc_id for c in chunks],
        )
        meta_path.write_text(meta.model_dump_json(), encoding="utf-8")

        return cls(
            collection_dir,
            meta,
            f32_matrix=f32_mat,
            u8_matrix=u8_mat,
            bin_matrix=bin_mat,
            rescore_mm=rescore_mm,
        )

    @classmethod
    def load(cls, collection_dir: Path) -> CompressedDenseStore:
        meta_path = collection_dir / COMPRESSION_META_FILE
        vec_path = collection_dir / COMPRESSED_VECTORS_FILE
        rescore_path = collection_dir / RESCORE_VECTORS_FILE

        meta = _CompressedStoreMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        cfg = meta.config
        count = meta.count
        dim = cfg.dimensions

        f32_mat: npt.NDArray[np.float32] | None = None
        u8_mat: npt.NDArray[np.uint8] | None = None
        bin_mat: npt.NDArray[np.uint8] | None = None

        if cfg.precision == "float32":
            raw = np.fromfile(vec_path, dtype=np.dtype("<f4"))
            f32_mat = np.ascontiguousarray(raw.reshape((count, dim)), dtype=np.float32)
        elif cfg.precision == "int8":
            raw_u8 = np.fromfile(vec_path, dtype=np.uint8)
            u8_mat = np.ascontiguousarray(raw_u8.reshape((count, dim)))
        else:
            packed_cols = (dim + 7) // 8
            raw_bin = np.fromfile(vec_path, dtype=np.uint8)
            bin_mat = np.ascontiguousarray(raw_bin.reshape((count, packed_cols)))

        rescore_mm: np.memmap[tuple[int, ...], np.dtype[np.float32]] | None = None
        if cfg.rescore and count > 0:
            rescore_mm = np.memmap(
                rescore_path,
                dtype=np.dtype("<f4"),
                mode="r",
                shape=(count, dim),
            )

        return cls(
            collection_dir,
            meta,
            f32_matrix=f32_mat,
            u8_matrix=u8_mat,
            bin_matrix=bin_mat,
            rescore_mm=rescore_mm,
        )

    def _score_int8(self, query: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        assert self._u8 is not None
        assert self._u8_row_sums is not None
        assert self._int8_buf is not None

        offset = self._meta.scalar_offset
        scale = self._meta.scalar_scale
        q_u8 = quantize_scalar_u8(query, offset, scale).astype(np.float32)

        dots = np.empty(self._count, dtype=np.float32)
        buf = self._int8_buf
        block = buf.shape[0]
        for start in range(0, self._count, block):
            end = min(start + block, self._count)
            view = buf[: end - start]
            np.copyto(view, self._u8[start:end], casting="unsafe")
            np.matmul(view, q_u8, out=dots[start:end])

        q_sum = float(q_u8.sum(dtype=np.float64))
        dim = float(self._config.dimensions)
        return (
            (scale * scale) * dots.astype(np.float64)
            + (scale * offset) * (self._u8_row_sums + q_sum)
            + dim * (offset * offset)
        )

    def _score_binary(self, query: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        assert self._bin64 is not None
        q_packed = np.packbits(query > 0.0)
        q_u64 = _pad_bytes_to_u64(q_packed)
        hamming = np.bitwise_count(np.bitwise_xor(self._bin64, q_u64)).sum(axis=1)
        return 1.0 - (2.0 * hamming.astype(np.float64)) / float(self._config.dimensions)

    def _rank_candidates(
        self,
        indices: npt.NDArray[np.intp],
        scores: npt.NDArray[np.float32] | npt.NDArray[np.float64],
        limit: int,
    ) -> list[RetrievedChunk]:
        ranked = sorted(
            (
                (float(scores[pos]), self._chunk_ids[int(idx)], self._doc_ids[int(idx)])
                for pos, idx in enumerate(indices)
            ),
            key=lambda item: (-item[0], item[1]),
        )[:limit]
        return [
            RetrievedChunk(chunk_id=cid, doc_id=did, score=score)
            for score, cid, did in ranked
        ]

    def search(self, query_vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        if self._closed:
            raise RuntimeError("Cannot search a closed CompressedDenseStore")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        if self._count == 0:
            return []

        q = slice_matryoshka_vector(query_vector, self._config.dimensions)
        if self._config.precision == "float32":
            assert self._f32 is not None
            first_scores: npt.NDArray[np.float32] | npt.NDArray[np.float64] = self._f32 @ q
        elif self._config.precision == "int8":
            first_scores = self._score_int8(q)
        else:
            first_scores = self._score_binary(q)

        effective_limit = min(limit, self._count)

        if not self._config.rescore:
            top_indices = _select_top_k_indices(first_scores, self._chunk_ids, effective_limit)
            return self._rank_candidates(top_indices, first_scores[top_indices], effective_limit)

        if self._rescore_mm is None:
            raise RuntimeError("Rescore vector file is not available on this store")
        cand_k = min(
            self._count,
            max(effective_limit, math.ceil(effective_limit * self._config.oversampling)),
        )
        cand_indices = _select_top_k_indices(first_scores, self._chunk_ids, cand_k)
        cand_vecs = np.asarray(self._rescore_mm[cand_indices], dtype=np.float32)
        exact_scores = cand_vecs @ q
        return self._rank_candidates(cand_indices, exact_scores, effective_limit)
