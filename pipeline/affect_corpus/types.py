from __future__ import annotations

from datetime import datetime, timezone
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class RecordModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TargetEpisode(RecordModel):
    episode_id: str
    phase: str
    target_valence: float
    target_arousal: float
    cell_id: str
    repetition: int
    template_id: str
    category: str
    base_scene: str
    seed: int
    order_index: int


class AffectPrediction(RecordModel):
    raw_valence: float
    raw_arousal: float
    calibrated_valence: float
    calibrated_arousal: float
    confidence: float | None = None
    safety_level: Literal["safe", "sensitive", "unsafe"] = "safe"
    graphic_content: bool = False
    contains_text: bool = False
    description: str = ""
    request_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    api_cost_usd_incurred: float = 0.0
    api_cost_usd_counterfactual: float = 0.0
    cache_hit: bool = False


class SemanticAssessment(RecordModel):
    score: float
    intended_similarity: float
    template_z: float
    intended_category_rank: int
    category_top_k_pass: bool
    semantic_pass: bool
    novelty_score: float
    max_similarity_same_cell: float | None = None
    max_similarity_global: float | None = None
    embedding_path: str | None = None


class TechnicalAssessment(RecordModel):
    valid_image: bool
    pixel_std: float
    perceptual_hash: str
    near_duplicate: bool = False
    reasons: list[str] = Field(default_factory=list)


class CandidateRecord(RecordModel):
    attempt: int
    action: str
    prompt: str
    negative_prompt: str
    seed: int
    image_path: str
    image_sha256: str
    generation_seconds_incurred: float
    generation_seconds_counterfactual: float
    generation_cache_hit: bool
    affect: AffectPrediction
    semantic: SemanticAssessment
    technical: TechnicalAssessment
    affect_distance: float
    affect_within_tolerance: bool
    accepted: bool
    failure_reasons: list[str]
    reward_affect: float
    reward_semantic: float
    reward_dataset: float
    reward_total: float
    context_vector: list[float] | None = None


class EpisodeRecord(RecordModel):
    run_id: str
    method: str
    lambda_affect: float
    lambda_semantic: float
    lambda_dataset: float
    target: TargetEpisode
    attempts: list[CandidateRecord]
    accepted: bool
    accepted_attempt: int | None
    final_image_path: str
    final_image_sha256: str
    final_valence: float
    final_arousal: float
    final_distance: float
    total_generation_seconds_incurred: float
    total_generation_seconds_counterfactual: float
    total_api_cost_usd_incurred: float
    total_api_cost_usd_counterfactual: float
    completed_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class LambdaSummary(RecordModel):
    lambda_id: str
    lambda_affect: float
    lambda_semantic: float
    lambda_dataset: float
    split: str
    n_episodes: int
    macro_hit_rate: float
    overall_hit_rate: float
    mean_final_distance: float
    mean_attempts: float
    mean_cost_usd: float
    mean_gpu_seconds: float
    mean_semantic_score: float
    accepted_occupancy: float
    policy_path: str | None = None
