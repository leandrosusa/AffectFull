from __future__ import annotations
from dataclasses import dataclass
import math, numpy as np
from affect_corpus.types import AffectPrediction, SemanticAssessment


@dataclass(frozen=True)
class RewardWeights:
    affect: float
    semantic: float
    dataset: float

    def __post_init__(self):
        values = np.asarray([self.affect, self.semantic, self.dataset], dtype=float)
        if np.any(values < 0):
            raise ValueError("Reward weights must be non-negative")
        if not np.isclose(values.sum(), 1, atol=1e-8):
            raise ValueError("Reward weights must sum to one")

    def as_tuple(self):
        return self.affect, self.semantic, self.dataset


def normalized_affect_distance(predicted_v, predicted_a, target_v, target_a):
    return float(
        math.sqrt(
            ((predicted_v - target_v) / 6) ** 2 + ((predicted_a - target_a) / 6) ** 2
        )
    )


def affect_alignment_reward(distance):
    return float(np.clip(1 - distance / math.sqrt(2), 0, 1))


def dataset_utility(novelty, cell_deficit):
    return float(np.clip(0.5 * novelty + 0.5 * cell_deficit, 0, 1))


def components(
    affect: AffectPrediction,
    semantic: SemanticAssessment,
    target_v,
    target_a,
    cell_deficit,
):
    distance = normalized_affect_distance(
        affect.calibrated_valence, affect.calibrated_arousal, target_v, target_a
    )
    return (
        affect_alignment_reward(distance),
        float(np.clip(semantic.score, 0, 1)),
        dataset_utility(semantic.novelty_score, cell_deficit),
        distance,
    )


def total_reward(
    weights: RewardWeights, affect_reward, semantic_reward, dataset_reward
):
    return float(
        weights.affect * affect_reward
        + weights.semantic * semantic_reward
        + weights.dataset * dataset_reward
    )


def simplex_grid(step: float):
    units = round(1 / step)
    out = []
    for i in range(units + 1):
        for j in range(units - i + 1):
            k = units - i - j
            out.append(RewardWeights(i / units, j / units, k / units))
    return out
