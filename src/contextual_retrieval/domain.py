from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RelevanceUnitType = Literal["chunk", "document"]
InputType = Literal["document", "query"]
DenseStage = Literal["v0", "v1", "v2"]
FusionStrategy = Literal["rrf", "linear"]
PrecisionMode = Literal["float32", "int8", "binary"]
RetrievalMode = Literal[
    "dense",
    "bm25s",
    "bm25s_rrf",
    "bm25s_linear",
    "learned_sparse",
    "rrf",
    "linear",
    "hybrid_baseline",
    "rerank",
    "escalation",
]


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


class CandidateRationale(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    score: float
    rationale: str


class RerankDiagnostics(BaseModel):
    """How well-formed one listwise LLM response was, before repair or fallback."""

    model_config = ConfigDict(frozen=True)

    returned_items: int = Field(default=0, ge=0)
    valid_items: int = Field(default=0, ge=0)
    dropped_out_of_range: int = Field(default=0, ge=0)
    dropped_duplicates: int = Field(default=0, ge=0)
    dropped_non_finite: int = Field(default=0, ge=0)
    clamped_scores: int = Field(default=0, ge=0)
    # Adjacent pairs whose scores contradict the listed order (resolved in favour of the score).
    order_inversions: int = Field(default=0, ge=0)
    fallback_reason: str | None = None

    @property
    def repaired(self) -> bool:
        return self.fallback_reason is None and (
            self.dropped_out_of_range
            + self.dropped_duplicates
            + self.dropped_non_finite
            + self.clamped_scores
            > 0
        )


class RerankResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    hits: tuple[RetrievedChunk, ...]
    chunks: tuple[Chunk, ...]
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_summary: str | None = None
    rationales: tuple[CandidateRationale, ...] = ()
    fallback_used: bool = False
    diagnostics: RerankDiagnostics | None = None


class RerankStats(BaseModel):
    model_id: str
    cache_hits: int = 0
    cache_misses: int = 0
    external_calls: int = 0
    total_tokens: int = 0
    uncached_tokens: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    fallback_calls: int = 0
    repaired_calls: int = 0
    estimated_cost_usd: float = 0.0
    actual_run_cost_usd: float = 0.0

    def combine(self, other: RerankStats) -> RerankStats:
        return RerankStats(
            model_id=self.model_id,
            cache_hits=self.cache_hits + other.cache_hits,
            cache_misses=self.cache_misses + other.cache_misses,
            external_calls=self.external_calls + other.external_calls,
            total_tokens=self.total_tokens + other.total_tokens,
            uncached_tokens=self.uncached_tokens + other.uncached_tokens,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            fallback_calls=self.fallback_calls + other.fallback_calls,
            repaired_calls=self.repaired_calls + other.repaired_calls,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
            actual_run_cost_usd=self.actual_run_cost_usd + other.actual_run_cost_usd,
        )


class SparseVectorData(BaseModel):
    model_config = ConfigDict(frozen=True)

    indices: tuple[int, ...]
    values: tuple[float, ...]

    @model_validator(mode="after")
    def _validate_lengths(self) -> SparseVectorData:
        if len(self.indices) != len(self.values):
            raise ValueError(
                f"Sparse vector indices ({len(self.indices)}) != values ({len(self.values)})"
            )
        return self


class FusionConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy: FusionStrategy
    rrf_k: int = Field(default=60, gt=0)
    dense_weight: float = Field(default=0.7, ge=0.0)
    sparse_weight: float = Field(default=0.3, ge=0.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> FusionConfig:
        if self.dense_weight + self.sparse_weight <= 0.0:
            raise ValueError("dense_weight + sparse_weight must be positive")
        return self

    @property
    def normalized_weights(self) -> tuple[float, float]:
        total = self.dense_weight + self.sparse_weight
        return self.dense_weight / total, self.sparse_weight / total

    def format_summary(self) -> str:
        if self.strategy == "rrf":
            return f"rrf (k={self.rrf_k})"
        return f"linear (dense={self.dense_weight:g}, sparse={self.sparse_weight:g})"

    def format_mode_label(self) -> str:
        if self.strategy == "rrf":
            return f"Hybrid RRF (k={self.rrf_k})"
        w_d, w_s = self.normalized_weights
        return f"Hybrid Linear ({w_d:.2f}/{w_s:.2f})"


class CompressionConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    dimensions: int = Field(gt=0)
    precision: PrecisionMode = "float32"
    rescore: bool = False
    oversampling: float = Field(default=3.0, ge=1.0)
    scalar_quantile: float = Field(default=0.99, gt=0.5, le=1.0)

    @model_validator(mode="after")
    def _validate_compression(self) -> CompressionConfig:
        if self.precision == "float32" and self.rescore:
            raise ValueError("rescore is only applicable to quantized modes (int8, binary)")
        return self

    def format_label(self) -> str:
        if self.precision == "float32":
            return f"{self.dimensions}d float32"
        if self.rescore:
            return f"{self.dimensions}d {self.precision} +rescore ({self.oversampling:g}x)"
        return f"{self.dimensions}d {self.precision}"

    def config_id(self) -> str:
        if self.precision == "float32":
            return f"{self.dimensions}d_float32"
        suffix = "rescore" if self.rescore else "raw"
        return f"{self.dimensions}d_{self.precision}_{suffix}"


class StorageFootprint(BaseModel):
    model_config = ConfigDict(frozen=True)

    vector_bytes: int = Field(default=0, ge=0)
    index_bytes: int = Field(ge=0)
    rescore_bytes: int = Field(default=0, ge=0)
    total_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_totals(self) -> StorageFootprint:
        if self.total_bytes != self.index_bytes + self.rescore_bytes:
            raise ValueError(
                f"total_bytes ({self.total_bytes}) != index_bytes + rescore_bytes "
                f"({self.index_bytes + self.rescore_bytes})"
            )
        return self

    @property
    def vector_memory_mb(self) -> float:
        return self.vector_bytes / (1024.0 * 1024.0)

    @property
    def index_memory_mb(self) -> float:
        return self.index_bytes / (1024.0 * 1024.0)

    @property
    def rescore_storage_mb(self) -> float:
        return self.rescore_bytes / (1024.0 * 1024.0)

    @property
    def total_storage_mb(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)


class CompressionEvaluation(BaseModel):
    config: CompressionConfig
    label: str
    retrieval_mode: RetrievalMode = "dense"
    candidate_pool_size: int
    metrics: RetrievalMetrics
    latency: LatencyMetrics
    storage: StorageFootprint
    index_memory_mb: float
    memory_savings_ratio: float
    ndcg_retention_pct: float
    recall_10_retention_pct: float
    indexing_latency_s: float = 0.0
    sparse_encoder: str | None = None
    fusion_config: FusionConfig | None = None
    lift_vs_baseline: MetricLift | None = None
    per_query: list[QueryEvaluation] = Field(default_factory=list)


class SparseEmbeddingStats(BaseModel):
    model_id: str
    cache_hits: int = 0
    cache_misses: int = 0
    inference_batches: int = 0
    encoding_latency_s: float = 0.0

    def combine(self, other: SparseEmbeddingStats) -> SparseEmbeddingStats:
        return SparseEmbeddingStats(
            model_id=self.model_id,
            cache_hits=self.cache_hits + other.cache_hits,
            cache_misses=self.cache_misses + other.cache_misses,
            inference_batches=self.inference_batches + other.inference_batches,
            encoding_latency_s=self.encoding_latency_s + other.encoding_latency_s,
        )


class ModeEvaluation(BaseModel):
    mode: RetrievalMode
    label: str
    candidate_pool_size: int
    metrics: RetrievalMetrics
    latency: LatencyMetrics
    index_memory_mb: float
    indexing_latency_s: float = 0.0
    sparse_encoder: str | None = None
    fusion_config: FusionConfig | None = None
    lift_vs_dense: MetricLift | None = None
    lift_vs_bm25s: MetricLift | None = None
    reranker_model: str | None = None
    added_latency: LatencyMetrics | None = None
    lift_vs_first_stage: MetricLift | None = None
    rerank_stats: RerankStats | None = None
    per_query_cost_usd: float | None = None
    per_query: list[QueryEvaluation] = Field(default_factory=list)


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
    reasoning_summary: str | None = None
    top_rationales: list[CandidateRationale] | None = None
    rerank_diagnostics: RerankDiagnostics | None = None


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


class RerankDepthCostEstimate(BaseModel):
    candidate_pool_size: int
    cache_hits: int
    cache_misses: int
    uncached_tokens: int
    uncached_input_tokens: int = 0
    uncached_output_tokens: int = 0
    projected_cost_usd: float
    projected_per_query_cost_usd: float


class StageV4CostEstimate(BaseModel):
    stage: str = "v4a"
    slice_id: str
    slice_name: str
    dense_stage: DenseStage
    sparse_encoder: str
    reranker_model: str
    query_count: int
    depth_estimates: list[RerankDepthCostEstimate]
    dense_cost_estimate: StageV1CostEstimate | StageV2CostEstimate | None = None
    dense_has_paid_work: bool = False
    projected_dense_cost_usd: float = 0.0
    projected_rerank_cost_usd: float = 0.0
    projected_total_cost_usd: float = 0.0
    rerank_cache_checked: bool = True

    @property
    def has_paid_work(self) -> bool:
        dense_paid = self.dense_has_paid_work or (
            self.dense_cost_estimate is not None and self.dense_cost_estimate.has_paid_work
        )
        return dense_paid or any(d.cache_misses > 0 for d in self.depth_estimates)


StageV4aCostEstimate = StageV4CostEstimate
StageV4bCostEstimate = StageV4CostEstimate


class SubQueryPlan(BaseModel):
    """One Escalation Loop LLM output: what the weak hits miss, and 2-3 targeted sub-queries."""

    model_config = ConfigDict(frozen=True)

    diagnosis: str
    sub_queries: tuple[str, ...]
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    fallback_used: bool = False


class ConfidenceSignals(BaseModel):
    """Reranker-only inputs of the Confidence Gate (no labels, no LLM)."""

    model_config = ConfigDict(frozen=True)

    top1_score: float
    score_margin: float


class GateThresholds(BaseModel):
    """Confident iff top1_score >= top1 AND score_margin >= margin; otherwise escalate."""

    model_config = ConfigDict(frozen=True)

    top1: float = Field(default=0.0, ge=0.0)
    margin: float = Field(default=0.0, ge=0.0)


class EscalationCallStats(BaseModel):
    """External (non-cached) calls made by this invocation; all zero on a cache replay."""

    llm_external_calls: int = 0
    llm_cache_hits: int = 0
    llm_fallbacks: int = 0
    search_executions: int = 0
    search_cache_hits: int = 0
    embedding_external_calls: int = 0
    sparse_inference_batches: int = 0
    rerank_external_calls: int = 0
    rerank_cache_hits: int = 0
    llm_actual_cost_usd: float = 0.0
    embedding_actual_cost_usd: float = 0.0


class EscalationTrace(BaseModel):
    query_id: str
    split: Literal["dev", "test"]
    signals: ConfidenceSignals
    escalated: bool
    base_ndcg_at_10: float
    escalated_ndcg_at_10: float | None = None
    diagnosis: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    llm_fallback: bool = False
    new_candidates: int = 0
    merged_pool_size: int = 0
    base_latency_ms: float = 0.0
    llm_ms: float = 0.0
    sub_query_embed_ms: float = 0.0
    sub_query_sparse_ms: float = 0.0
    re_search_ms: float = 0.0
    final_rerank_ms: float = 0.0
    incremental_cost_usd: float = 0.0


class ThresholdPoint(BaseModel):
    thresholds: GateThresholds
    escalated_queries: int
    escalation_rate: float
    rescued_queries: int
    regressed_queries: int
    metrics: RetrievalMetrics
    ndcg_lift_vs_base: float
    random_gate_expected_ndcg: float
    latency: LatencyMetrics
    incremental_cost_per_query_usd: float
    dev_ndcg_at_10: float
    test_ndcg_at_10: float
    pareto_optimal: bool = False


class ArmScore(BaseModel):
    arm: str
    subset: Literal["all", "dev", "test"]
    n_queries: int
    escalation_rate: float | None = None
    metrics: RetrievalMetrics
    ndcg_ci_low: float
    ndcg_ci_high: float
    latency: LatencyMetrics | None = None
    incremental_cost_per_query_usd: float = 0.0
    achievable: bool = True


class ArmComparison(BaseModel):
    """Paired nDCG@10 difference (a minus b) with a bootstrap CI and a sign-flip p-value."""

    a: str
    b: str
    subset: Literal["all", "dev", "test"]
    n_queries: int
    diff: float
    ci_low: float
    ci_high: float
    p_value: float


class GateSignalSummary(BaseModel):
    """Does a gate signal carry information about quality, or about the gain of escalating?"""

    signal: Literal["top1_score", "score_margin"]
    percentiles: dict[str, float]
    percentiles_base_above_median: dict[str, float]
    percentiles_base_not_above_median: dict[str, float]
    n_above_median: int
    n_not_above_median: int
    base_ndcg_median: float
    at_median_counts_as_above: bool = False
    auc_above_median: float
    spearman_vs_base_ndcg: float
    spearman_vs_base_ndcg_ci: tuple[float, float]
    spearman_vs_escalation_gain: float | None = None
    spearman_vs_escalation_gain_ci: tuple[float, float] | None = None


class RandomGateControl(BaseModel):
    subset: Literal["all", "test"]
    escalated_queries: int
    seeds: int
    mean_ndcg_at_10: float
    p2_5_ndcg_at_10: float
    p97_5_ndcg_at_10: float
    gate_ndcg_at_10: float
    share_of_seeds_at_or_above_gate: float


class RepeatedSplitCheck(BaseModel):
    """Threshold selection repeated over random 50/50 splits; means of held-out nDCG@10."""

    repeats: int
    mean_test_base: float
    mean_test_gated: float
    mean_test_random_gate: float
    mean_test_escalate_all: float
    mean_test_escalation_rate: float
    share_gated_above_base: float
    share_gated_above_random: float


class HubCheck(BaseModel):
    hub_unit: str
    queries_with_hub_gold: int
    arm: str
    subset: Literal["all", "dev", "test"]
    rank1_is_hub_rate: float
    ndcg_at_10: float
    ndcg_at_10_without_hub: float
    n_queries_without_hub: int


class EscalationReport(BaseModel):
    escalation_model: str
    prompt_version: str
    initial_rerank_depth: int
    merged_pool_size: int
    sub_query_pool_size: int
    first_stage_pool_size: int
    max_hops: Literal[1] = 1
    thresholds: GateThresholds
    threshold_source: Literal["dev_selected", "user"]
    escalation_rate: float
    rescued_queries: list[str]
    regressed_queries: list[str]
    incremental_cost_per_query_usd: float
    call_stats: EscalationCallStats
    llm_estimated_cost_usd: float
    dev_query_ids: list[str]
    test_query_ids: list[str]
    sweep: list[ThresholdPoint] = Field(default_factory=list)
    arms: list[ArmScore] = Field(default_factory=list)
    comparisons: list[ArmComparison] = Field(default_factory=list)
    signals: list[GateSignalSummary] = Field(default_factory=list)
    random_gate: list[RandomGateControl] = Field(default_factory=list)
    repeated_split: RepeatedSplitCheck | None = None
    hub_checks: list[HubCheck] = Field(default_factory=list)
    hub_free_comparisons: list[ArmComparison] = Field(default_factory=list)
    traces: list[EscalationTrace] = Field(default_factory=list)


class StageV5CostEstimate(BaseModel):
    slice_id: str
    slice_name: str
    base: StageV4CostEstimate
    escalation_model: str
    projected_escalations: int
    exact: bool
    llm_cache_hits: int
    llm_cache_misses: int
    llm_input_tokens: int
    llm_output_tokens: int
    projected_llm_cost_usd: float
    projected_final_rerank_cost_usd: float
    projected_total_cost_usd: float
    pending_final_reranks: int

    @property
    def has_paid_work(self) -> bool:
        return (
            self.base.has_paid_work or self.llm_cache_misses > 0 or self.pending_final_reranks > 0
        )


class RerankOffloadInfo(BaseModel):
    """Where offloaded (Stage V4c) scores came from; latencies are kept apart per device."""

    score_device: Literal["cpu", "cuda"]
    model_revision: str
    scoring_recipe: str
    instruction: str
    bundle_sha256: str
    scores_sha256: str
    cpu_environment: dict[str, Any] | None = None
    gpu_environment: dict[str, Any] | None = None
    cpu_latency_by_depth: dict[int, LatencyMetrics] | None = None
    gpu_latency_by_depth: dict[int, LatencyMetrics] | None = None
    gpu_latency_status: Literal["measured", "not measured"] = "not measured"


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
    dense_stage: DenseStage | None = None
    sparse_encoder: str | None = None
    sparse_stats: SparseEmbeddingStats | None = None
    retrieval_mode: RetrievalMode | None = None
    fusion_config: FusionConfig | None = None
    candidate_pool_size: int | None = None
    reranker_model: str | None = None
    rerank_stats: RerankStats | None = None
    added_latency: LatencyMetrics | None = None
    per_query_cost_usd: float | None = None
    rerank_pool_depths: list[int] | None = None
    lift_vs_first_stage: MetricLift | None = None
    rerank_offload: RerankOffloadInfo | None = None
    mode_comparisons: list[ModeEvaluation] | None = None
    compression_config: CompressionConfig | None = None
    compression_sweeps: list[CompressionEvaluation] | None = None
    escalation: EscalationReport | None = None
    per_query: list[QueryEvaluation] = Field(default_factory=list)
