from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from affect_corpus.config import AppConfig
from affect_corpus.control.linucb import LinUCB
from affect_corpus.types import CandidateRecord, TargetEpisode
from affect_corpus.utils.hash import stable_int

CONTEXT_NAMES = [
    "bias",
    "signed_valence_error",
    "signed_arousal_error",
    "absolute_valence_error",
    "absolute_arousal_error",
    "semantic_deficit",
    "novelty_deficit",
    "cell_deficit",
    "attempt_fraction",
    "near_duplicate",
]


def context_vector(
    target: TargetEpisode,
    previous: CandidateRecord,
    cell_deficit: float,
    max_attempts: int,
):
    return np.asarray(
        [
            1.0,
            (target.target_valence - previous.affect.calibrated_valence) / 6,
            (target.target_arousal - previous.affect.calibrated_arousal) / 6,
            abs(target.target_valence - previous.affect.calibrated_valence) / 6,
            abs(target.target_arousal - previous.affect.calibrated_arousal) / 6,
            1 - previous.semantic.score,
            1 - previous.semantic.novelty_score,
            cell_deficit,
            previous.attempt / max_attempts,
            float(previous.technical.near_duplicate),
        ],
        dtype=float,
    )


class Policy:
    name: str
    trainable: bool = False

    def select(self, context, target, previous, attempt):
        raise NotImplementedError

    def update(self, action, context, reward):
        return None

    def save(self, path):
        return None


class OneShotPolicy(Policy):
    name = "one_shot"

    def select(self, *args):
        return "stop"


class UnchangedRetryPolicy(Policy):
    name = "unchanged_retry"

    def select(self, *args):
        return "unchanged"


class RandomActionPolicy(Policy):
    name = "random_action"

    def __init__(self, actions, seed):
        self.actions = list(actions)
        self.seed = seed

    def select(self, context, target, previous, attempt):
        return self.actions[
            stable_int(
                [self.seed, target.episode_id, attempt, "random"], len(self.actions)
            )
        ]


class RuleBasedPolicy(Policy):
    name = "rule_based"

    def select(self, context, target, previous, attempt):
        if previous.technical.near_duplicate:
            return "diversify_scene"
        if not previous.semantic.semantic_pass:
            return "semantic_repair"
        dv = target.target_valence - previous.affect.calibrated_valence
        da = target.target_arousal - previous.affect.calibrated_arousal
        if abs(dv) > 0.75 and abs(da) > 0.75:
            return "joint_affect_repair"
        if abs(dv) >= abs(da):
            return "valence_repair"
        return "arousal_repair"


class LinUCBPolicy(Policy):
    trainable = True

    def __init__(self, name, actions, alpha, ridge):
        self.name = name
        self.bandit = LinUCB(actions, len(CONTEXT_NAMES), alpha, ridge)

    def select(self, context, *args):
        return self.bandit.select(context)

    def update(self, action, context, reward):
        self.bandit.update(action, context, reward)

    def save(self, path):
        self.bandit.save(path)

    @classmethod
    def load(cls, name, path):
        obj = cls.__new__(cls)
        obj.name = name
        obj.bandit = LinUCB.load(path)
        return obj


def build_method_policy(
    config: AppConfig,
    method: str,
    policy_path: Path | None = None,
    seed: int | None = None,
):
    actions = config.controller.actions
    if method == "one_shot":
        return OneShotPolicy()
    if method == "unchanged_retry":
        return UnchangedRetryPolicy()
    if method == "random_action":
        return RandomActionPolicy(actions, seed or config.experiment.global_seed)
    if method == "rule_based":
        return RuleBasedPolicy()
    if method in {
        "equal_weight_bandit",
        "optimized_bandit",
        "no_affect",
        "no_semantic",
        "no_dataset",
    }:
        if policy_path is None:
            raise ValueError(f"{method} requires policy_path")
        return LinUCBPolicy.load(method, policy_path)
    raise ValueError(f"Unknown method {method}")


def fresh_bandit(config: AppConfig, name: str):
    return LinUCBPolicy(
        name,
        config.controller.actions,
        config.controller.alpha,
        config.controller.ridge,
    )


def replay_policy(policy: LinUCBPolicy, episode_rows: list[dict]):
    for episode in episode_rows:
        for attempt in episode.get("attempts", []):
            context = attempt.get("context_vector")
            action = attempt.get("action")
            if context is not None and action in policy.bandit.actions:
                policy.update(action, context, float(attempt.get("reward_total", 0)))
    return policy
