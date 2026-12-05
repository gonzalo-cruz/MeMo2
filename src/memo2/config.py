"""Typed configuration loaders for SynthMeMo-Bench and runtime environment."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PartitionRatios(BaseModel):
    """Target ratios for factual edges across corpus lifecycle partitions."""

    retain_ratio: float = Field(gt=0.0, lt=1.0)
    forget_ratio: float = Field(gt=0.0, lt=1.0)
    update_ratio: float = Field(gt=0.0, lt=1.0)
    add_ratio: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> PartitionRatios:
        total = (
            self.retain_ratio + self.forget_ratio + self.update_ratio + self.add_ratio
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Partition ratios must sum to 1.0, got {total:.6f}")
        return self


class OOCConfig(BaseModel):
    """Out-of-Corpus query generation counts."""

    num_ooc_entities: int = Field(ge=6)
    num_ooc_entity_qas: int = Field(ge=20)
    num_ooc_near_qas: int = Field(ge=20)


class BenchmarkConfig(BaseModel):
    """Declarative YAML configuration for SynthMeMo-Bench generation."""

    seed: int = 20261202
    world_name: str = "Aethelgard Research Consortium"
    num_organizations: int = Field(default=18, ge=8)
    num_sites: int = Field(default=18, ge=8)
    num_researchers: int = Field(default=54, ge=16)
    num_projects: int = Field(default=48, ge=16)
    num_policies: int = Field(default=24, ge=8)
    partitions: PartitionRatios
    ooc: OOCConfig
    cal_fraction: float = Field(default=0.35, gt=0.1, lt=0.6)
    min_docs_t0: int = Field(default=140, ge=30)
    max_docs_t0: int = Field(default=170, ge=40)

    @model_validator(mode="after")
    def validate_geometry(self) -> BenchmarkConfig:
        if self.num_sites < self.num_organizations:
            raise ValueError(
                "num_sites must be >= num_organizations for unique HQ inverse queries."
            )
        if self.num_researchers < self.num_projects:
            raise ValueError(
                "num_researchers must be >= num_projects for unique PI inverse queries."
            )
        if self.min_docs_t0 > self.max_docs_t0:
            raise ValueError("min_docs_t0 must be <= max_docs_t0.")
        return self


class RuntimeSettings(BaseSettings):
    """Environment-backed runtime settings (secrets loaded from .env only)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    memo2_hf_repo: str | None = Field(default=None, alias="MEMO2_HF_REPO")
    memo2_drive_dir: Path | None = Field(default=None, alias="MEMO2_DRIVE_DIR")
    executive_model: str = Field(
        default="gemini-2.5-flash", alias="MEMO2_EXECUTIVE_MODEL"
    )
    cache_db: Path = Field(
        default=Path("data/cache/llm_cache.sqlite"), alias="MEMO2_CACHE_DB"
    )
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI"
    )


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Load and validate a BenchmarkConfig from a YAML file.

    Args:
        path: Path to the benchmark YAML file.

    Returns:
        Validated BenchmarkConfig instance.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If YAML contents fail schema validation.
    """
    if not path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(raw).__name__}")
    return BenchmarkConfig.model_validate(raw)
