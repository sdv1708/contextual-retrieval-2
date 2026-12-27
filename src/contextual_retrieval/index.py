from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    Vector,
    VectorParams,
)

from contextual_retrieval.compression import (
    COMPRESSED_VECTORS_FILE,
    COMPRESSION_META_FILE,
    RESCORE_VECTORS_FILE,
    CompressedDenseStore,
)
from contextual_retrieval.domain import (
    Chunk,
    CompressionConfig,
    RetrievedChunk,
    SparseVectorData,
    StorageFootprint,
)
from contextual_retrieval.registry import DistanceMetric

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
_POINT_NAMESPACE = uuid.UUID("7f3b9c84-51a6-4f63-9c2d-9f4b3e7f8c01")

_DISTANCE_MAP: dict[DistanceMetric, Distance] = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
}


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def _points_to_retrieved_chunks(points: Sequence[ScoredPoint]) -> list[RetrievedChunk]:
    results: list[RetrievedChunk] = []
    for point in points:
        payload = point.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=str(payload["chunk_id"]),
                doc_id=str(payload["doc_id"]),
                score=float(point.score),
            )
        )
    return results


_SQLITE_TRANSIENT_SUFFIXES = ("-journal", "-wal", "-shm")


def measure_directory_storage(directory: Path) -> StorageFootprint:
    if not directory.exists():
        raise FileNotFoundError(f"Qdrant collection storage not found: {directory}")

    vector_bytes = 0
    index_bytes = 0
    rescore_bytes = 0
    for f in directory.rglob("*"):
        if not f.is_file() or f.name.endswith(_SQLITE_TRANSIENT_SUFFIXES):
            continue
        size = f.stat().st_size
        if f.name == RESCORE_VECTORS_FILE:
            rescore_bytes += size
        else:
            index_bytes += size
            if f.name == COMPRESSED_VECTORS_FILE:
                vector_bytes += size
    return StorageFootprint(
        vector_bytes=vector_bytes,
        index_bytes=index_bytes,
        rescore_bytes=rescore_bytes,
        total_bytes=index_bytes + rescore_bytes,
    )


def measure_collection_storage(storage_dir: Path, collection_name: str) -> StorageFootprint:
    return measure_directory_storage(storage_dir / "collection" / collection_name)


def measure_collection_memory_mb(storage_dir: Path, collection_name: str) -> float:
    return measure_collection_storage(storage_dir, collection_name).index_memory_mb


class QdrantLocalIndex:
    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = storage_dir
        if self.storage_dir is None:
            self._client = QdrantClient(":memory:")
        else:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self.storage_dir))
        self._compressed_stores: dict[str, CompressedDenseStore] = {}
        self._pending_compression: dict[str, CompressionConfig] = {}

    def __enter__(self) -> QdrantLocalIndex:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        for store in self._compressed_stores.values():
            store.close()
        self._compressed_stores.clear()
        self._pending_compression.clear()
        self._client.close()

    def _collection_dir(self, collection_name: str) -> Path | None:
        if self.storage_dir is None:
            return None
        return self.storage_dir / "collection" / collection_name

    def _close_compressed(self, collection_name: str) -> None:
        existing = self._compressed_stores.pop(collection_name, None)
        if existing is not None:
            existing.close()
        self._pending_compression.pop(collection_name, None)

    def recreate_collection(
        self,
        collection_name: str,
        dimensions: int | None = None,
        *,
        distance: DistanceMetric = "cosine",
        enable_sparse: bool = False,
        sparse_idf: bool = False,
        compression: CompressionConfig | None = None,
    ) -> None:
        if compression is not None and self.storage_dir is None:
            raise ValueError("Compressed collections require a persistent storage_dir")
        if compression is not None and distance != "cosine":
            raise ValueError(
                f"Compressed dense collections require distance='cosine', got '{distance}'"
            )
        if (
            compression is not None
            and dimensions is not None
            and dimensions != compression.dimensions
        ):
            raise ValueError(
                f"dimensions ({dimensions}) != compression.dimensions ({compression.dimensions})"
            )
        if dimensions is None and compression is None and not enable_sparse:
            raise ValueError("Collection must enable dense dimensions, sparse vectors, or both")

        self._close_compressed(collection_name)
        if self._client.collection_exists(collection_name):
            self._client.delete_collection(collection_name)

        collection_dir = self._collection_dir(collection_name)
        if collection_dir is not None:
            for fname in (COMPRESSED_VECTORS_FILE, RESCORE_VECTORS_FILE, COMPRESSION_META_FILE):
                (collection_dir / fname).unlink(missing_ok=True)

        sparse_cfg: dict[str, SparseVectorParams] | None = (
            {
                SPARSE_VECTOR_NAME: (
                    SparseVectorParams(modifier=Modifier.IDF)
                    if sparse_idf
                    else SparseVectorParams()
                )
            }
            if enable_sparse
            else None
        )

        if compression is not None:
            if sparse_cfg is not None:
                self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config={},
                    sparse_vectors_config=sparse_cfg,
                )
            elif collection_dir is not None:
                collection_dir.mkdir(parents=True, exist_ok=True)
            self._pending_compression[collection_name] = compression
            return

        vectors_config: dict[str, VectorParams] = {}
        if dimensions is not None:
            vectors_config[DENSE_VECTOR_NAME] = VectorParams(
                size=dimensions,
                distance=_DISTANCE_MAP[distance],
            )
        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_cfg,
        )

    def index_chunks(
        self,
        collection_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]] | None = None,
        *,
        sparse_vectors: Sequence[SparseVectorData] | None = None,
        batch_size: int = 128,
    ) -> None:
        if vectors is None and sparse_vectors is None:
            raise ValueError("index_chunks requires dense vectors, sparse_vectors, or both")
        if vectors is not None and len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) != vector count ({len(vectors)})")
        if sparse_vectors is not None and len(chunks) != len(sparse_vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) != sparse vector count ({len(sparse_vectors)})"
            )

        compression = self._pending_compression.get(collection_name)
        collection_dir = self._collection_dir(collection_name)
        if compression is not None:
            if vectors is None:
                raise ValueError("Compressed collection requires dense vectors in index_chunks")
            if collection_dir is None:
                raise ValueError("Compressed collections require a persistent storage_dir")
            store = CompressedDenseStore.build(
                collection_dir,
                chunks,
                vectors,
                compression,
            )
            self._pending_compression.pop(collection_name, None)
            self._compressed_stores[collection_name] = store
            if sparse_vectors is None:
                return
            vectors = None
        elif (
            collection_name in self._compressed_stores
            or (
                collection_dir is not None
                and (collection_dir / COMPRESSION_META_FILE).exists()
            )
        ):
            raise ValueError(
                f"Compressed collection '{collection_name}' is already indexed; "
                "call recreate_collection before re-indexing"
            )

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            points: list[PointStruct] = []
            for offset, chunk in enumerate(chunks[start:end]):
                idx = start + offset
                point_vectors: dict[str, Vector] = {}
                if vectors is not None:
                    point_vectors[DENSE_VECTOR_NAME] = list(vectors[idx])
                if sparse_vectors is not None:
                    sv = sparse_vectors[idx]
                    point_vectors[SPARSE_VECTOR_NAME] = SparseVector(
                        indices=list(sv.indices),
                        values=list(sv.values),
                    )
                points.append(
                    PointStruct(
                        id=_chunk_point_id(chunk.chunk_id),
                        vector=point_vectors,
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "original_index": chunk.original_index,
                        },
                    )
                )
            self._client.upsert(collection_name=collection_name, points=points)

    def _get_compressed_store(self, collection_name: str) -> CompressedDenseStore | None:
        store = self._compressed_stores.get(collection_name)
        if store is not None:
            return store
        collection_dir = self._collection_dir(collection_name)
        if collection_dir is not None and (collection_dir / COMPRESSION_META_FILE).exists():
            store = CompressedDenseStore.load(collection_dir)
            self._compressed_stores[collection_name] = store
            return store
        return None

    def search_dense(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
    ) -> list[RetrievedChunk]:
        store = self._get_compressed_store(collection_name)
        if store is not None:
            return store.search(query_vector, limit)
        response = self._client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
        )
        return _points_to_retrieved_chunks(response.points)

    def search_sparse(
        self,
        collection_name: str,
        query_sparse: SparseVectorData,
        limit: int,
    ) -> list[RetrievedChunk]:
        if not query_sparse.indices:
            return []
        response = self._client.query_points(
            collection_name=collection_name,
            query=SparseVector(
                indices=list(query_sparse.indices),
                values=list(query_sparse.values),
            ),
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
        )
        return _points_to_retrieved_chunks(response.points)
