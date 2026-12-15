from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PathsConfig(StrictModel):
    code_root: Path
    project_root: Path
    scratch_root: Path
    data_root: Path
    results_root: Path
    cache_root: Path
    figures_root: Path
    tables_root: Path
    logs_root: Path


class GridConfig(StrictModel):
    values: list[int] = Field(default_factory=lambda: list(range(1, 8)))
    lambda_train_per_cell: int = 2
    lambda_validation_per_cell: int = 1
    lambda_confirmation_per_cell: int = 2
    final_test_per_cell: int = 10
    ablation_test_per_cell: int = 5
    max_attempts: int = 4

    @model_validator(mode="after")
    def validate_grid(self) -> "GridConfig":
        if len(self.values) < 2 or sorted(set(self.values)) != self.values:
            raise ValueError("grid.values must be a sorted unique list")
        if any(v < 1 or v > 7 for v in self.values):
            raise ValueError("grid values must lie in [1, 7]")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        return self


class GeneratorConfig(StrictModel):
    backend: Literal["z_image", "mock"] = "z_image"
    model_id: str = "Tongyi-MAI/Z-Image"
    revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    device: str = "cuda"
    height: int = 1024
    width: int = 1024
    num_inference_steps: int = 36
    guidance_scale: float = 4.0
    cfg_normalization: bool = True
    enable_model_cpu_offload: bool = False
    low_cpu_mem_usage: bool = False
    negative_prompt: str


class ValidatorConfig(StrictModel):
    backend: Literal["openai", "mock"] = "openai"
    model: str
    detail: Literal["low", "high", "auto"] = "high"
    prompt_version: str = "va_validator_v2"
    timeout_seconds: float = 120.0
    max_retries: int = 6
    input_price_per_million: float = 0.20
    output_price_per_million: float = 1.25
    max_output_tokens: int = 220
    requests_per_minute: float = 60.0
    rate_limit_timeout_seconds: float = 900.0
    reject_safety_levels: list[str] = Field(default_factory=lambda: ["unsafe"])
    reject_graphic_content: bool = True
    reject_text: bool = True


class SemanticConfig(StrictModel):
    backend: Literal["siglip2", "mock"] = "siglip2"
    model_id: str
    revision: str | None = None
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    category_top_k: int = 2
    min_template_z: float = 0.0
    duplicate_cosine_threshold: float = 0.985
    duplicate_phash_hamming: int = 4
    novelty_floor_cosine: float = 0.72
    technical_min_std: float = 8.0


class SecondaryConfig(StrictModel):
    backend: Literal["dinov2", "mock"] = "dinov2"
    model_id: str
    revision: str | None = None
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    ridge_alphas: list[float] = Field(
        default_factory=lambda: [1e-3, 1e-2, 0.1, 1, 10, 100]
    )


class AcceptanceConfig(StrictModel):
    epsilon_valence: float = 0.75
    epsilon_arousal: float = 0.75
    require_semantic_pass: bool = True
    reject_near_duplicates: bool = True


class ControllerConfig(StrictModel):
    algorithm: Literal["linucb"] = "linucb"
    alpha: float = 0.75
    ridge: float = 1.0
    actions: list[str]
    lambda_step: float = 0.2
    confirmation_top_k: int = 5
    reward_terms: list[str] = Field(
        default_factory=lambda: ["affect", "semantic", "dataset"]
    )

    @model_validator(mode="after")
    def validate_controller(self) -> "ControllerConfig":
        if self.lambda_step <= 0 or self.lambda_step > 1:
            raise ValueError("lambda_step must be in (0, 1]")
        units = round(1 / self.lambda_step)
        if abs(units * self.lambda_step - 1) > 1e-8:
            raise ValueError("lambda_step must divide 1 exactly")
        if self.reward_terms != ["affect", "semantic", "dataset"]:
            raise ValueError(
                "Formal study is locked to affect, semantic, dataset reward terms"
            )
        return self


class OASISConfig(StrictModel):
    image_dir: Path
    metadata_csv: Path
    manifest_csv: Path
    filename_column: str = "filename"
    valence_column: str = "valence"
    arousal_column: str = "arousal"
    expected_images: int = 900
    split_seed: int = 20260725
    calibration_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20
    openai_shards: int = 16

    @model_validator(mode="after")
    def validate_splits(self) -> "OASISConfig":
        total = (
            self.calibration_fraction + self.validation_fraction + self.test_fraction
        )
        if abs(total - 1.0) > 1e-9:
            raise ValueError("OASIS split fractions must sum to one")
        return self


class ExperimentConfig(StrictModel):
    global_seed: int = 20260725
    prompt_bank: Path
    prompt_version: str
    schedule_dir: Path
    lambda_dir: Path
    policy_dir: Path
    experiment_dir: Path
    report_dir: Path
    methods: list[str]
    ablations: list[str]
    bootstrap_repetitions: int = 5000
    confidence_level: float = 0.95
    representative_images_per_method: int = 4
    package_include_all_accepted_images: bool = True


class AppConfig(StrictModel):
    study_name: str
    paths: PathsConfig
    grid: GridConfig
    generator: GeneratorConfig
    validator: ValidatorConfig
    semantic: SemanticConfig
    secondary: SecondaryConfig
    acceptance: AcceptanceConfig
    controller: ControllerConfig
    oasis: OASISConfig
    experiment: ExperimentConfig

    def ensure_directories(self) -> None:
        for path in [
            self.paths.project_root,
            self.paths.scratch_root,
            self.paths.data_root,
            self.paths.results_root,
            self.paths.cache_root,
            self.paths.figures_root,
            self.paths.tables_root,
            self.paths.logs_root,
            self.experiment.schedule_dir,
            self.experiment.lambda_dir,
            self.experiment.policy_dir,
            self.experiment.experiment_dir,
            self.experiment.report_dir,
            self.oasis.manifest_csv.parent,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def fingerprint(self) -> str:
        payload = json.dumps(
            json.loads(self.model_dump_json()), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _expand(value):
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "${" in expanded:
            raise ValueError(f"Unresolved environment variable: {value}")
        return expanded
    if isinstance(value, list):
        return [_expand(x) for x in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> AppConfig:
    source = Path(path).expanduser().resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{source} must contain a YAML mapping")
    return AppConfig.model_validate(_expand(raw))


def save_config(config: AppConfig, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(config.model_dump_json())
    destination.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
