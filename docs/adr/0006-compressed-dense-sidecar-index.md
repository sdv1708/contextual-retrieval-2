# Sidecar CompressedDenseStore for Stage V3c inside local Qdrant collections

Amends [ADR 0002](0002-qdrant-local-search-engine.md) for **Compressed Index** benchmarking (Stage V3c).

## Context

`qdrant-client` (v1.21.0) in-process local mode (`QdrantClient(path=...)`) explicitly ignores `quantization_config`, `datatype`, and `SearchParams.quantization` (`rescore` / `oversampling`), storing all dense vectors as pickled Python `float` lists in `storage.sqlite` and running brute-force `float32` NumPy scans. Benchmarking `int8` and `binary` quantization naively against `QdrantLocal` would measure zero byte reduction and identical `float32` scores.

## Decision

When a collection is configured with `CompressionConfig`, `QdrantLocalIndex` delegates dense storage and search to a disk-backed sidecar `CompressedDenseStore` stored inside the same `qdrant_storage/collection/<name>/` directory:

- `dense_vectors.bin`: contiguous packed binary payload (`<f4` for `float32`, `uint8` for scalar `int8`, bit-packed `uint8` for 1-bit `binary`).
- `compression_meta.json`: compact JSON metadata (chunk/doc IDs, dimensions, quantizer offset/scale).
- `rescore_vectors.f32`: full-precision `float32` array written only when `rescore=True`, accessed lazily via `np.memmap` for oversampled candidate rescoring.
- Sparse vectors (`bm25s`, `SPLADE++`, `miniCOIL` with `Modifier.IDF`) remain in Qdrant's local collection inside the same directory for hybrid composition.

## Consequences

- Physical byte savings (`vector_bytes`, `index_bytes`, `rescore_bytes`, `total_bytes`) are measured directly via `stat().st_size` on disk, never estimated.
- Quantization degradation (`rescore=False`) and oversampled rescoring recovery (`rescore=True`) are genuine and deterministic.
- **Cross-stage comparability caveat**: `CompressedDenseStore`'s `float32` baseline uses contiguous binary `<f4` storage and BLAS dot products rather than `QdrantLocal`'s pickled SQLite blobs, so Stage V3c memory/latency comparisons are apples-to-apples **within** the compression sweep (against V3c's own uncompressed `float32` baseline), not directly against V0–V2's pickled SQLite collection sizes.
