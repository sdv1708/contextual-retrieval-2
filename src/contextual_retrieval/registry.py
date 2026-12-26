from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contextual_retrieval.domain import RelevanceUnitType

DEFAULT_REGISTRY_PATH = Path("config/registry.toml")
DistanceMetric = Literal["cosine", "dot", "euclid"]
SliceFormat = Literal["anthropic_prechunked", "raw_documents"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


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
    prompt_cache_min_tokens: int = Field(default=1024, gt=0)
    prompt_cache_granularity_tokens: int = Field(default=128, gt=0)
    max_concurrency: int = Field(default=8, gt=0)
    max_retries: int = Field(default=3, ge=0)
    tiktoken_encoding: str = "o200k_base"


class StageSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    embedding_model: str
    context_model: str | None = None


class SliceSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    format: SliceFormat = "anthropic_prechunked"
    relevance_unit: RelevanceUnitType
    corpus_file: str | None = None
    queries_file: str | None = None
    corpus_url: str | None = None
    queries_url: str | None = None
    chunk_size: int = Field(default=1600, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    candidate_pool_size: int | None = Field(default=None, gt=0)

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
    slices: dict[str, SliceSpec]

    def resolve_path(self, rel_or_abs: Path) -> Path:
        if rel_or_abs.is_absolute():
            return rel_or_abs
        return (self.base_dir / rel_or_abs).resolve()

    def get_model(self, name: str) -> ModelSpec:
        return _lookup(self.models, name, "model")

    def get_llm_model(self, name: str) -> LLMModelSpec:
        return _lookup(self.llm_models, name, "LLM model")

    def get_stage(self, stage_id: str) -> StageSpec:
        return _lookup(self.stages, stage_id, "stage")

    def get_slice(self, slice_id: str) -> SliceSpec:
        return _lookup(self.slices, slice_id, "benchmark slice")

    def initial_candidate_limit(
        self,
        slice_id: str,
        relevance_unit: RelevanceUnitType,
    ) -> int:
        top_k = self.defaults.top_k
        slice_spec = self.slices.get(slice_id)
        if slice_spec is not None and slice_spec.candidate_pool_size is not None:
            return max(top_k, slice_spec.candidate_pool_size)
        if relevance_unit == "document":
            return max(top_k * 5, self.defaults.candidate_pool_size)
        return max(top_k, self.defaults.candidate_pool_size)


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
