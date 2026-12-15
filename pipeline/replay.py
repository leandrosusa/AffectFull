"""Verify the selection and training of both frozen bandits on CPU with NumPy."""

import csv
import json
from pathlib import Path

import numpy as np

from affect_corpus.control.linucb import LinUCB

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "development"
FROZEN = ROOT / "frozen"


def read_rows(name):
    with (DEV / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def choose():
    validation = read_rows("lambda_search_summary.csv")
    confirmation = read_rows("lambda_confirmation_summary.csv")
    if len(validation) != 21 or len(confirmation) != 5:
        raise ValueError("Incomplete reward search")
    ranked = sorted(
        validation,
        key=lambda x: (
            -float(x["validation_macro_hit_rate"]),
            float(x["validation_mean_cost_usd"]),
            float(x["validation_mean_final_distance"]),
        ),
    )
    if {r["lambda_id"] for r in ranked[:5]} != {r["lambda_id"] for r in confirmation}:
        raise ValueError(
            "The top five validation candidates differ from the confirmation set"
        )
    best = max(confirmation, key=lambda r: float(r["macro_hit_rate"]))
    cutoff = float(best["macro_hit_rate"]) - float(best["macro_hit_se"])
    finalists = [r for r in confirmation if float(r["macro_hit_rate"]) >= cutoff]
    winner = min(
        finalists,
        key=lambda r: (
            float(r["mean_cost_usd"]),
            float(r["mean_final_distance"]),
            -float(r["macro_hit_rate"]),
        ),
    )
    selected = json.loads((FROZEN / "selected_lambda.json").read_text())
    weights = ("lambda_affect", "lambda_semantic", "lambda_dataset")
    if winner["lambda_id"] != selected["lambda_id"] or any(
        float(winner[k]) != selected[k] for k in weights
    ):
        raise ValueError("Selected reward differs from the frozen policy")
    print(
        f"{len(finalists)} candidates within one SE (cutoff {cutoff:.6f}). "
        f"Selected {winner['lambda_id']}."
    )
    return [float(winner[k]) for k in weights]


def replay(name, weights):
    expected = LinUCB.load(FROZEN / "policies" / (name + ".npz"))
    learned = LinUCB(
        expected.actions, expected.dimension, expected.alpha, expected.ridge
    )
    episodes = set()
    updates = 0
    with (DEV / (name + ".jsonl")).open(encoding="utf-8") as stream:
        for line in stream:
            episode = json.loads(line)
            if episode["episode_id"] in episodes:
                raise ValueError("Repeated training episode")
            episodes.add(episode["episode_id"])
            for step in episode["updates"]:
                x = step["context_vector"]
                action = step["action"]
                if learned.select(x) != action:
                    raise ValueError(
                        f"Action mismatch at update {updates + 1} of {name}"
                    )
                components = [
                    step["reward_" + k] for k in ("affect", "semantic", "dataset")
                ]
                reward = sum(w * v for w, v in zip(weights, components))
                if abs(reward - step["reward_total"]) > 1e-12:
                    raise ValueError(
                        f"Reward mismatch at update {updates + 1} of {name}"
                    )
                learned.update(action, x, reward)
                updates += 1
    if len(episodes) != 245:
        raise ValueError("Expected 245 training episodes per policy")
    for action, arm in learned.arms.items():
        np.testing.assert_allclose(
            arm.A, expected.arms[action].A, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            arm.b, expected.arms[action].b, rtol=1e-11, atol=1e-11
        )
    print(
        f"{name}: {len(episodes)} episodes, {updates} updates, all six arms verified."
    )


if __name__ == "__main__":
    replay("optimized_bandit", choose())
    replay("equal_weight_bandit", [1 / 3] * 3)
