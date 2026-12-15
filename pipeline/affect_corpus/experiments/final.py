from __future__ import annotations
from pathlib import Path
import json, numpy as np, pandas as pd
from affect_corpus.config import AppConfig
from affect_corpus.control.policies import build_method_policy, fresh_bandit
from affect_corpus.control.reward import RewardWeights
from affect_corpus.data.schedule import load_schedule
from affect_corpus.experiments.common import run_schedule, selected_lambda_path
from affect_corpus.models.secondary import (
    SecondaryAffectRegressor,
    build_secondary_embedder,
)
from affect_corpus.utils.hash import sha256_file
from affect_corpus.utils.io import read_jsonl

TRAINABLE = [
    "optimized_bandit",
    "equal_weight_bandit",
    "no_affect",
    "no_semantic",
    "no_dataset",
]


def selected_weights(config):
    data = json.loads(selected_lambda_path(config).read_text())
    return RewardWeights(
        float(data["lambda_affect"]),
        float(data["lambda_semantic"]),
        float(data["lambda_dataset"]),
    )


def weights_for(config, name):
    if name == "optimized_bandit":
        return selected_weights(config)
    if name == "equal_weight_bandit":
        return RewardWeights(1 / 3, 1 / 3, 1 / 3)
    if name == "no_affect":
        return RewardWeights(0, 0.5, 0.5)
    if name == "no_semantic":
        return RewardWeights(0.5, 0, 0.5)
    if name == "no_dataset":
        return RewardWeights(0.5, 0.5, 0)
    return selected_weights(config)


def train_final_policy(config: AppConfig, task_index: int):
    name = TRAINABLE[task_index]
    weights = weights_for(config, name)
    policy = fresh_bandit(config, name)
    targets = (
        load_schedule(config, "lambda_train")
        + load_schedule(config, "lambda_validation")
        + load_schedule(config, "lambda_confirmation")
    )
    for i, t in enumerate(targets):
        t.order_index = i
    out = config.experiment.policy_dir / "training_logs" / f"{name}.jsonl"
    run_schedule(
        config, targets, name, weights, policy, out, f"policy_training_{name}", True
    )
    destination = config.experiment.policy_dir / f"{name}.npz"
    policy.save(destination)
    return destination


def run_main_method(config: AppConfig, task_index: int):
    method = config.experiment.methods[task_index]
    weights = weights_for(config, method)
    policy_path = (
        config.experiment.policy_dir / f"{method}.npz" if method in TRAINABLE else None
    )
    policy = build_method_policy(
        config, method, policy_path, config.experiment.global_seed
    )
    output = config.experiment.experiment_dir / "final_test" / f"{method}.jsonl"
    return run_schedule(
        config,
        load_schedule(config, "final_test"),
        method,
        weights,
        policy,
        output,
        f"final_{method}",
        False,
    )


def run_ablation(config: AppConfig, task_index: int):
    method = config.experiment.ablations[task_index]
    weights = weights_for(config, method)
    policy = build_method_policy(
        config, method, config.experiment.policy_dir / f"{method}.npz"
    )
    output = config.experiment.experiment_dir / "ablations" / f"{method}.jsonl"
    return run_schedule(
        config,
        load_schedule(config, "ablation_test"),
        method,
        weights,
        policy,
        output,
        f"ablation_{method}",
        False,
    )


def secondary_generated(config: AppConfig):
    model = SecondaryAffectRegressor.load(
        config.paths.results_root / "oasis" / "secondary_regressor.joblib"
    )
    embedder = build_secondary_embedder(config)
    rows = []
    for p in sorted((config.experiment.experiment_dir / "final_test").glob("*.jsonl")):
        for episode in read_jsonl(p):
            image = episode["final_image_path"]
            sha = episode["final_image_sha256"]
            pred = model.predict(np.asarray([embedder.embed(image, sha)]))[0]
            rows.append(
                {
                    "method": episode["method"],
                    "episode_id": episode["target"]["episode_id"],
                    "cell_id": episode["target"]["cell_id"],
                    "target_valence": episode["target"]["target_valence"],
                    "target_arousal": episode["target"]["target_arousal"],
                    "primary_valence": episode["final_valence"],
                    "primary_arousal": episode["final_arousal"],
                    "secondary_valence": float(pred[0]),
                    "secondary_arousal": float(pred[1]),
                    "accepted_primary": int(episode["accepted"]),
                    "final_image_path": image,
                }
            )
    frame = pd.DataFrame(rows)
    destination = config.experiment.experiment_dir / "secondary_generated.csv"
    frame.to_csv(destination, index=False)
    return frame
