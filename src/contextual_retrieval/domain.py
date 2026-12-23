from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RelevanceUnitType = Literal["chunk", "document"]
InputType = Literal["document", "query"]


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    doc_uuid: str
    original_index: int
    content: str


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_uuid: str
    content: str
    chunks: tuple[Chunk, ...]


class Corpus(BaseModel):
    model_config = ConfigDict(frozen=True)

    slice_id: str
    documents: tuple[Document, ...]

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(chunk for doc in self.documents for chunk in doc.chunks)


class Query(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_id: str
    text: str
    golden_relevance_units: tuple[str, ...]
    golden_doc_uuids: tuple[str, ...] = ()
    answer: str | None = None


class BenchmarkSlice(BaseModel):
    model_config = ConfigDict(frozen=True)

    slice_id: str
    name: str
    relevance_unit: RelevanceUnitType
    corpus: Corpus
    queries: tuple[Query, ...]


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    doc_uuid: str
    score: float


class QueryRanking(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_id: str
    retrieved_relevance_units: tuple[str, ...]
    golden_relevance_units: tuple[str, ...]
    latency_ms: float
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()


class EmbeddingBatch(BaseModel):
    vectors: list[list[float]]
    total_tokens: int


class EmbeddingStats(BaseModel):
    cache_hits: int = 0
    cache_misses: int = 0
    external_calls: int = 0
    total_tokens: int = 0
    uncached_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_run_cost_usd: float = 0.0


class RetrievalMetrics(BaseModel):
    ndcg_at_10: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float


class LatencyMetrics(BaseModel):
    p50_ms: float
    p95_ms: float
    mean_ms: float


class QueryEvaluation(BaseModel):
    query_id: str
    golden_relevance_units: list[str]
    retrieved_relevance_units: list[str]
    ndcg_at_10: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    latency_ms: float


class RunResult(BaseModel):
    stage: str
    slice_id: str
    slice_name: str
    relevance_unit: RelevanceUnitType
    embedding_model: str
    dimensions: int
    corpus_documents: int
    corpus_chunks: int
    query_count: int
    top_k: int
    metrics: RetrievalMetrics
    latency: LatencyMetrics
    index_memory_mb: float
    index_vector_bytes: int
    embedding_stats: EmbeddingStats
    estimated_api_cost_usd: float
    actual_run_cost_usd: float
    timestamp_utc: str
    per_query: list[QueryEvaluation] = Field(default_factory=list)
