from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from affect_corpus.utils.io import atomic_write_json, read_json


@dataclass
class AffineDimension:
    intercept: float = 0.0
    slope: float = 1.0

    def apply(self, values):
        return self.intercept + self.slope * np.asarray(values, dtype=float)


@dataclass
class AffectCalibrator:
    valence: AffineDimension
    arousal: AffineDimension
    clip_min: float = 1.0
    clip_max: float = 7.0

    @classmethod
    def identity(cls):
        return cls(AffineDimension(), AffineDimension())

    @classmethod
    def fit(cls, frame: pd.DataFrame):
        def one(raw, true):
            model = LinearRegression().fit(
                frame[[raw]].to_numpy(float), frame[true].to_numpy(float)
            )
            return AffineDimension(float(model.intercept_), float(model.coef_[0]))

        return cls(one("raw_valence", "valence"), one("raw_arousal", "arousal"))

    def apply(self, valence, arousal):
        v = float(self.valence.apply([valence])[0])
        a = float(self.arousal.apply([arousal])[0])
        return float(np.clip(v, self.clip_min, self.clip_max)), float(
            np.clip(a, self.clip_min, self.clip_max)
        )

    def save(self, path):
        atomic_write_json(
            path,
            {
                "valence": self.valence.__dict__,
                "arousal": self.arousal.__dict__,
                "clip_min": self.clip_min,
                "clip_max": self.clip_max,
            },
        )

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return cls.identity()
        x = read_json(p)
        return cls(
            AffineDimension(**x["valence"]),
            AffineDimension(**x["arousal"]),
            float(x.get("clip_min", 1)),
            float(x.get("clip_max", 7)),
        )
