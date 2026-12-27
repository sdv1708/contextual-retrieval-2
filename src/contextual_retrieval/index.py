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

from contextual_retrieval.domain import Chunk, RetrievedChunk, SparseVectorData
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


def measure_collection_memory_mb(storage_dir: Path, collection_name: str) -> float:
    collection_dir = storage_dir / "collection" / collection_name
    if not collection_dir.exists():
        raise FileNotFoundError(f"Qdrant collection storage not found: {collection_dir}")
    total_bytes = sum(
        f.stat().st_size
        for f in collection_dir.rglob("*")
        if f.is_file() and not f.name.endswith(_SQLITE_TRANSIENT_SUFFIXES)
    )
    return total_bytes / (1024.0 * 1024.0)


class QdrantLocalIndex:
    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = storage_dir
        if self.storage_dir is None:
            self._client = QdrantClient(":memory:")
        else:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self.storage_dir))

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
        self._client.close()

    def recreate_collection(
        self,
        collection_name: str,
        dimensions: int | None = None,
        *,
        distance: DistanceMetric = "cosine",
        enable_sparse: bool = False,
        sparse_idf: bool = False,
    ) -> None:
        if dimensions is None and not enable_sparse:
            raise ValueError("Collection must enable dense dimensions, sparse vectors, or both")

        if self._client.collection_exists(collection_name):
            self._client.delete_collection(collection_name)

        vectors_config: dict[str, VectorParams] = {}
        if dimensions is not None:
            vectors_config[DENSE_VECTOR_NAME] = VectorParams(
                size=dimensions,
                distance=_DISTANCE_MAP[distance],
            )
        sparse_vectors_config: dict[str, SparseVectorParams] | None = (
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
        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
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

    def search_dense(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
    ) -> list[RetrievedChunk]:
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
