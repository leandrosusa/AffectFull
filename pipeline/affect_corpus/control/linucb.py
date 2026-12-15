from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json, numpy as np
from affect_corpus.utils.io import atomic_write_json


@dataclass
class Arm:
    A: np.ndarray
    b: np.ndarray


class LinUCB:
    def __init__(
        self,
        actions: list[str],
        dimension: int,
        alpha: float = 0.75,
        ridge: float = 1.0,
    ):
        if not actions:
            raise ValueError("LinUCB needs at least one action")
        self.actions = list(actions)
        self.dimension = int(dimension)
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.arms = {
            a: Arm(np.eye(self.dimension) * self.ridge, np.zeros(self.dimension))
            for a in self.actions
        }

    def scores(self, context):
        x = np.asarray(context, dtype=float).reshape(-1)
        if len(x) != self.dimension:
            raise ValueError("Context dimension mismatch")
        result = {}
        for action, arm in self.arms.items():
            inv = np.linalg.inv(arm.A)
            theta = inv @ arm.b
            result[action] = float(
                theta @ x + self.alpha * np.sqrt(max(0, x @ inv @ x))
            )
        return result

    def select(self, context):
        scores = self.scores(context)
        return max(self.actions, key=lambda a: (scores[a], -self.actions.index(a)))

    def update(self, action, context, reward):
        if action not in self.arms:
            raise KeyError(action)
        x = np.asarray(context, dtype=float).reshape(-1)
        self.arms[action].A += np.outer(x, x)
        self.arms[action].b += float(reward) * x

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, a in enumerate(self.actions):
            arrays[f"A_{i}"] = self.arms[a].A
            arrays[f"b_{i}"] = self.arms[a].b
        np.savez_compressed(destination, **arrays)
        atomic_write_json(
            destination.with_suffix(destination.suffix + ".json"),
            {
                "actions": self.actions,
                "dimension": self.dimension,
                "alpha": self.alpha,
                "ridge": self.ridge,
            },
        )

    @classmethod
    def load(cls, path):
        source = Path(path)
        meta = json.loads(source.with_suffix(source.suffix + ".json").read_text())
        obj = cls(meta["actions"], meta["dimension"], meta["alpha"], meta["ridge"])
        with np.load(source, allow_pickle=False) as z:
            for i, a in enumerate(obj.actions):
                obj.arms[a] = Arm(z[f"A_{i}"], z[f"b_{i}"])
        return obj
