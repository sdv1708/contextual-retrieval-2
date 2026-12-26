from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RelevanceUnitType = Literal["chunk", "document"]
InputType = Literal["document", "query"]


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    original_index: int
    content: str
    doc_uuid: str | None = None


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    content: str
    chunks: tuple[Chunk, ...]
    doc_uuid: str | None = None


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
    score: float


class QueryRanking(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_id: str
    retrieved_relevance_units: tuple[str, ...]
    golden_relevance_units: tuple[str, ...]
    latency_ms: float


class EmbeddingBatch(BaseModel):
    vectors: list[list[float]]
    total_tokens: int


class ContextualizedEmbeddingBatch(BaseModel):
    document_vectors: list[list[list[float]]]
    total_tokens: int


class EmbeddingStats(BaseModel):
    cache_hits: int = 0
    cache_misses: int = 0
    external_calls: int = 0
    total_tokens: int = 0
    uncached_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_run_cost_usd: float = 0.0

    def combine(self, other: EmbeddingStats) -> EmbeddingStats:
        return EmbeddingStats(
            cache_hits=self.cache_hits + other.cache_hits,
            cache_misses=self.cache_misses + other.cache_misses,
            external_calls=self.external_calls + other.external_calls,
            total_tokens=self.total_tokens + other.total_tokens,
            uncached_tokens=self.uncached_tokens + other.uncached_tokens,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
            actual_run_cost_usd=self.actual_run_cost_usd + other.actual_run_cost_usd,
        )


class RetrievalMetrics(BaseModel):
    ndcg_at_10: float
    recall_at_1: float | None = None
    hit_at_1: float | None = None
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
    recall_at_1: float | None = None
    hit_at_1: float | None = None
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    latency_ms: float


class ContextGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    context: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int


class ContextStats(BaseModel):
    model_id: str
    cache_hits: int = 0
    cache_misses: int = 0
    external_calls: int = 0
    prompt_cache_hit_calls: int = 0
    total_input_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_run_cost_usd: float = 0.0


class IngestionStats(BaseModel):
    context_latency_s: float = 0.0
    embedding_latency_s: float = 0.0
    indexing_latency_s: float = 0.0
    total_latency_s: float = 0.0
    estimated_cost_usd: float = 0.0
    actual_run_cost_usd: float = 0.0


class MetricLift(BaseModel):
    baseline_stage: str
    ndcg_at_10_delta: float
    recall_at_5_delta: float
    recall_at_10_delta: float
    mrr_at_10_delta: float


class StageV1CostEstimate(BaseModel):
    slice_id: str
    slice_name: str
    context_model: str
    embedding_model: str
    total_documents: int
    total_chunks: int
    unique_context_pairs: int
    llm_cache_hits: int
    llm_cache_misses: int
    projected_prompt_cache_hits: int
    llm_uncached_input_tokens: int
    llm_cached_input_tokens: int
    llm_projected_output_tokens: int
    embedding_cache_hits: int
    embedding_cache_misses: int
    embedding_uncached_tokens: int
    projected_llm_cost_usd: float
    projected_embedding_cost_usd: float
    projected_total_cost_usd: float

    @property
    def has_paid_work(self) -> bool:
        return self.llm_cache_misses > 0 or self.embedding_cache_misses > 0


class StageV2CostEstimate(BaseModel):
    slice_id: str
    slice_name: str
    embedding_model: str
    total_documents: int
    total_chunks: int
    unique_document_groups: int
    document_cache_hits: int
    document_cache_misses: int
    chunk_cache_hits: int
    chunk_cache_misses: int
    query_cache_hits: int
    query_cache_misses: int
    document_uncached_tokens: int
    query_uncached_tokens: int
    total_uncached_tokens: int
    projected_document_cost_usd: float
    projected_query_cost_usd: float
    projected_total_cost_usd: float

    @property
    def has_paid_work(self) -> bool:
        return self.document_cache_misses > 0 or self.query_cache_misses > 0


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
    embedding_stats: EmbeddingStats
    estimated_api_cost_usd: float
    actual_run_cost_usd: float
    timestamp_utc: str
    context_model: str | None = None
    context_stats: ContextStats | None = None
    ingestion: IngestionStats | None = None
    lift_vs_baseline: MetricLift | None = None
    per_query: list[QueryEvaluation] = Field(default_factory=list)
