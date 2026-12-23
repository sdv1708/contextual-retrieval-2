from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from contextual_retrieval.domain import RelevanceUnitType

DEFAULT_REGISTRY_PATH = Path("config/registry.toml")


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


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    model_id: str
    dimensions: int = Field(gt=0)
    cost_per_million_tokens_usd: float = Field(ge=0.0)
    max_batch_size: int = Field(gt=0)


class StageSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    embedding_model: str


class SliceSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    relevance_unit: RelevanceUnitType
    corpus_file: str
    queries_file: str
    corpus_url: str
    queries_url: str


class RegistryConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_dir: Path
    paths: PathsConfig
    defaults: DefaultsConfig
    stages: dict[str, StageSpec]
    models: dict[str, ModelSpec]
    slices: dict[str, SliceSpec]

    def resolve_path(self, rel_or_abs: Path) -> Path:
        if rel_or_abs.is_absolute():
            return rel_or_abs
        return (self.base_dir / rel_or_abs).resolve()

    def get_model(self, name: str) -> ModelSpec:
        if name not in self.models:
            available = ", ".join(sorted(self.models))
            raise KeyError(f"Unknown model '{name}'. Available models: {available}")
        return self.models[name]

    def get_stage(self, stage_id: str) -> StageSpec:
        if stage_id not in self.stages:
            available = ", ".join(sorted(self.stages))
            raise KeyError(f"Unknown stage '{stage_id}'. Available stages: {available}")
        return self.stages[stage_id]

    def get_slice(self, slice_id: str) -> SliceSpec:
        if slice_id not in self.slices:
            available = ", ".join(sorted(self.slices))
            raise KeyError(f"Unknown benchmark slice '{slice_id}'. Available slices: {available}")
        return self.slices[slice_id]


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
