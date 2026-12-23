from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from contextual_retrieval.domain import Chunk, RetrievedChunk
from contextual_retrieval.registry import DistanceMetric

DENSE_VECTOR_NAME = "dense"
_POINT_NAMESPACE = uuid.UUID("7f3b9c84-51a6-4f63-9c2d-9f4b3e7f8c01")

_DISTANCE_MAP: dict[DistanceMetric, Distance] = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
}


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def measure_collection_memory_mb(storage_dir: Path, collection_name: str) -> float:
    collection_dir = storage_dir / "collection" / collection_name
    if not collection_dir.exists():
        raise FileNotFoundError(f"Qdrant collection storage not found: {collection_dir}")
    total_bytes = sum(f.stat().st_size for f in collection_dir.rglob("*") if f.is_file())
    return total_bytes / (1024.0 * 1024.0)


class QdrantLocalIndex:
    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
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
        dimensions: int,
        *,
        distance: DistanceMetric = "cosine",
    ) -> None:
        if self._client.collection_exists(collection_name):
            self._client.delete_collection(collection_name)
        self._client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=dimensions,
                    distance=_DISTANCE_MAP[distance],
                ),
            },
        )

    def index_chunks(
        self,
        collection_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        batch_size: int = 128,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) != vector count ({len(vectors)})")

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            points = [
                PointStruct(
                    id=_chunk_point_id(chunk.chunk_id),
                    vector={DENSE_VECTOR_NAME: list(vector)},
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "original_index": chunk.original_index,
                    },
                )
                for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
            ]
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
        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload["chunk_id"]),
                    doc_id=str(payload["doc_id"]),
                    score=float(point.score),
                )
            )
        return results
