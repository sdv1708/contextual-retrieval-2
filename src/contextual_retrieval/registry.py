from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contextual_retrieval.domain import (
    DenseStage,
    FusionStrategy,
    PrecisionMode,
    RelevanceUnitType,
)

DEFAULT_REGISTRY_PATH = Path("config/registry.toml")
DistanceMetric = Literal["cosine", "dot", "euclid"]
SliceFormat = Literal["anthropic_prechunked", "raw_documents", "bright_passages"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
BM25Method = Literal["lucene", "robertson", "atire"]
SparseEncoderProvider = Literal["bm25s", "fastembed"]
RerankerProvider = Literal["voyage", "openai", "open_weight"]
RankingPolicy = Literal["up_to", "exact"]


class PathsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    raw_data_dir: Path
    cache_dir: Path
    qdrant_dir: Path
    results_dir: Path


class DefaultsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage: str
    slice: str
    top_k: int = Field(gt=0)
    candidate_pool_size: int = Field(gt=0)


class IndexConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    distance: DistanceMetric = "cosine"
    upsert_batch_size: int = Field(default=128, gt=0)


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    model_id: str
    dimensions: int = Field(gt=0)
    cost_per_million_tokens_usd: float = Field(ge=0.0)
    max_batch_size: int = Field(gt=0)
    max_retries: int = Field(default=3, ge=0)
    contextualized: bool = False
    max_tokens_per_document: int = Field(default=28_000, gt=0)
    max_tokens_per_batch: int = Field(default=96_000, gt=0)
    max_chunks_per_batch: int = Field(default=16_000, gt=0)
    tiktoken_encoding: str = "o200k_base"


class LLMModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    model_id: str
    input_cost_per_million_tokens_usd: float = Field(ge=0.0)
    cached_input_cost_per_million_tokens_usd: float = Field(ge=0.0)
    output_cost_per_million_tokens_usd: float = Field(ge=0.0)
    max_output_tokens: int = Field(default=256, gt=0)
    expected_output_tokens: int = Field(default=75, gt=0)
    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = Field(default=None, ge=0.0)  # used by answer_quality only
    prompt_cache_min_tokens: int = Field(default=1024, gt=0)
    prompt_cache_granularity_tokens: int = Field(default=128, gt=0)
    max_concurrency: int = Field(default=8, gt=0)
    max_retries: int = Field(default=3, ge=0)
    tiktoken_encoding: str = "o200k_base"


class SparseEncoderSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: SparseEncoderProvider = "bm25s"
    model_id: str | None = None
    batch_size: int = Field(default=32, gt=0)
    requires_idf: bool = False
    threads: int | None = Field(default=None, gt=0)
    avg_len: float | None = Field(default=None, gt=0.0)
    method: BM25Method = "lucene"
    k1: float = Field(default=1.5, gt=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    stopwords: str | tuple[str, ...] | None = "en"
    token_pattern: str = r"(?u)\b\w\w+\b"

    @model_validator(mode="after")
    def _validate_sparse_encoder_spec(self) -> SparseEncoderSpec:
        if self.provider == "fastembed" and not (self.model_id and self.model_id.strip()):
            raise ValueError("FastEmbed sparse encoder requires a non-empty model_id")
        return self

    def fastembed_bm25_params(self) -> dict[str, float]:
        """Return BM25 hyperparameters for FastEmbed models that use them (e.g. miniCOIL)."""
        is_minicoil = bool(self.model_id and "minicoil" in self.model_id.lower())
        if not is_minicoil and self.avg_len is None:
            return {}
        params: dict[str, float] = {"k1": self.k1, "b": self.b}
        if self.avg_len is not None:
            params["avg_len"] = self.avg_len
        return params


class RerankerSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: RerankerProvider
    model_id: str
    cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    input_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    cached_input_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    max_documents: int = Field(default=1000, gt=0)
    max_tokens_per_request: int = Field(default=600_000, gt=0)
    max_tokens_per_pair: int = Field(default=32_000, gt=0)
    max_query_tokens: int = Field(default=8_000, gt=0)
    truncation: bool = True
    max_output_tokens: int = Field(default=8192, gt=0)
    max_ranked_candidates: int = Field(default=20, gt=0)
    expected_output_tokens_per_candidate: int = Field(default=28, gt=0)
    expected_reasoning_tokens: int = Field(default=0, ge=0)
    reasoning_effort: ReasoningEffort | None = None
    # LLM rerankers only: "up_to" lets the model stop early (unranked candidates keep first-stage
    # order below the ranked ones); "exact" demands min(N, max_ranked_candidates) ranked items.
    ranking_policy: RankingPolicy = "up_to"
    # LLM rerankers only: present candidates in a seeded per-query shuffle instead of first-stage
    # order, to measure position bias. Ties and unranked candidates still use first-stage order.
    presentation_seed: int | None = None
    max_concurrency: int = Field(default=1, gt=0)
    max_retries: int = Field(default=3, ge=0)
    tiktoken_encoding: str = "o200k_base"
    # Open-weight rerankers only (Stage V4c): what must be fixed for scores to be reproducible.
    revision: str | None = None
    scoring_recipe: str | None = None
    instruction: str | None = None

    @model_validator(mode="after")
    def _validate_open_weight_spec(self) -> RerankerSpec:
        if self.provider == "open_weight" and not (
            self.revision and self.scoring_recipe and self.instruction
        ):
            raise ValueError("open_weight rerankers require revision, scoring_recipe, instruction")
        return self

    def calculate_cost_usd(
        self,
        *,
        total_tokens: int = 0,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> float:
        if self.provider == "openai":
            uncached_input = max(0, input_tokens - cached_input_tokens)
            return (
                (uncached_input / 1_000_000.0) * self.input_cost_per_million_tokens_usd
                + (cached_input_tokens / 1_000_000.0)
                * self.cached_input_cost_per_million_tokens_usd
                + (output_tokens / 1_000_000.0) * self.output_cost_per_million_tokens_usd
            )
        return (total_tokens / 1_000_000.0) * self.cost_per_million_tokens_usd


class StageSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    embedding_model: str
    default_slice: str | None = None
    context_model: str | None = None
    dense_stage: DenseStage | None = None
    sparse_encoder: str | None = None
    fusion_strategy: FusionStrategy | None = None
    rrf_k: int = Field(default=60, gt=0)
    dense_weight: float = Field(default=0.7, ge=0.0)
    sparse_weight: float = Field(default=0.3, ge=0.0)
    candidate_pool_size: int | None = Field(default=None, gt=0)
    matryoshka_dimensions: tuple[int, ...] = ()
    precisions: tuple[PrecisionMode, ...] = ()
    rescore_modes: tuple[bool, ...] = ()
    oversampling: float = Field(default=3.0, ge=1.0)
    scalar_quantile: float = Field(default=0.99, gt=0.5, le=1.0)
    reranker_model: str | None = None
    rerank_pool_depths: tuple[int, ...] | None = None
    escalation_model: str | None = None
    merged_pool_size: int | None = Field(default=None, gt=0)
    sub_query_pool_size: int | None = Field(default=None, gt=0)
    gate_top1_grid: tuple[float, ...] = ()
    gate_margin_grid: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _validate_stage_spec(self) -> StageSpec:
        if self.dense_weight + self.sparse_weight <= 0.0:
            raise ValueError("dense_weight + sparse_weight must be positive")
        if any(dim <= 0 for dim in self.matryoshka_dimensions):
            raise ValueError("matryoshka_dimensions must contain positive integers")
        if self.rerank_pool_depths is not None:
            if not self.rerank_pool_depths:
                raise ValueError("rerank_pool_depths must not be empty")
            if any(depth <= 0 for depth in self.rerank_pool_depths):
                raise ValueError("rerank_pool_depths entries must be positive")
        return self


class SliceSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    format: SliceFormat = "anthropic_prechunked"
    relevance_unit: RelevanceUnitType
    corpus_file: str | None = None
    queries_file: str | None = None
    corpus_url: str | None = None
    queries_url: str | None = None
    passages_file: str | None = None
    passages_url: str | None = None
    chunk_size: int = Field(default=1600, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    candidate_pool_size: int | None = Field(default=None, gt=0)
    # Evaluation-only: the unit whose dominance the Stage V5 hub check measures.
    diagnostic_hub_unit: str | None = None

    @model_validator(mode="after")
    def _validate_slice_spec(self) -> SliceSpec:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )
        expected_unit: RelevanceUnitType = (
            "document" if self.format == "raw_documents" else "chunk"
        )
        if self.relevance_unit != expected_unit:
            raise ValueError(
                f"Slice format '{self.format}' requires relevance_unit='{expected_unit}', "
                f"got '{self.relevance_unit}'"
            )
        if self.format == "bright_passages" and not self.passages_file:
            raise ValueError("Slice format 'bright_passages' requires passages_file")
        return self


def _lookup[T](mapping: Mapping[str, T], key: str, kind: str) -> T:
    if key not in mapping:
        available = ", ".join(sorted(mapping))
        raise KeyError(f"Unknown {kind} '{key}'. Available {kind}s: {available}")
    return mapping[key]


class RegistryConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_dir: Path
    paths: PathsConfig
    defaults: DefaultsConfig
    index: IndexConfig = Field(default_factory=IndexConfig)
    stages: dict[str, StageSpec]
    models: dict[str, ModelSpec]
    llm_models: dict[str, LLMModelSpec] = Field(default_factory=dict)
    sparse_encoders: dict[str, SparseEncoderSpec] = Field(default_factory=dict)
    rerankers: dict[str, RerankerSpec] = Field(default_factory=dict)
    slices: dict[str, SliceSpec]

    @model_validator(mode="before")
    @classmethod
    def _inherit_dense_stage_embedding_model(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw_stages = data.get("stages")
        if not isinstance(raw_stages, dict):
            return data
        stages = {k: dict(v) if isinstance(v, dict) else v for k, v in raw_stages.items()}
        for spec in stages.values():
            if not isinstance(spec, dict):
                continue
            dense_ref = spec.get("dense_stage")
            if dense_ref and "embedding_model" not in spec:
                parent = stages.get(dense_ref)
                if isinstance(parent, dict) and "embedding_model" in parent:
                    spec["embedding_model"] = parent["embedding_model"]
        return {**data, "stages": stages}

    def resolve_path(self, rel_or_abs: Path) -> Path:
        if rel_or_abs.is_absolute():
            return rel_or_abs
        return (self.base_dir / rel_or_abs).resolve()

    def get_model(self, name: str) -> ModelSpec:
        return _lookup(self.models, name, "model")

    def get_llm_model(self, name: str) -> LLMModelSpec:
        return _lookup(self.llm_models, name, "LLM model")

    def get_sparse_encoder(self, name: str) -> SparseEncoderSpec:
        return _lookup(self.sparse_encoders, name, "sparse encoder")

    def get_reranker(self, name: str) -> RerankerSpec:
        return _lookup(self.rerankers, name, "reranker")

    def get_stage(self, stage_id: str) -> StageSpec:
        return _lookup(self.stages, stage_id, "stage")

    def get_slice(self, slice_id: str) -> SliceSpec:
        return _lookup(self.slices, slice_id, "benchmark slice")

    def initial_candidate_limit(
        self,
        slice_id: str,
        relevance_unit: RelevanceUnitType,
        *,
        stage_id: str | None = None,
    ) -> int:
        top_k = self.defaults.top_k
        slice_spec = self.slices.get(slice_id)
        if slice_spec is not None and slice_spec.candidate_pool_size is not None:
            limit = max(top_k, slice_spec.candidate_pool_size)
        elif relevance_unit == "document":
            limit = max(top_k * 5, self.defaults.candidate_pool_size)
        else:
            limit = max(top_k, self.defaults.candidate_pool_size)

        if stage_id is not None and stage_id in self.stages:
            stage_pool = self.stages[stage_id].candidate_pool_size
            if stage_pool is not None:
                limit = max(limit, stage_pool)
        return limit


def load_registry(path: Path | None = None) -> RegistryConfig:
    registry_path = (path or DEFAULT_REGISTRY_PATH).resolve()
    if not registry_path.exists():
        raise FileNotFoundError(f"Configuration registry not found at {registry_path}")

    with registry_path.open("rb") as f:
        raw = tomllib.load(f)

    # Resolve project-relative paths from repo root when config lives under config/.
    base_dir = (
        registry_path.parent.parent
        if registry_path.parent.name == "config"
        else registry_path.parent
    )
    return RegistryConfig.model_validate({"base_dir": base_dir, **raw})
