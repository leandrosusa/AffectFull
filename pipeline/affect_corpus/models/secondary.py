from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import joblib, numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from affect_corpus.analysis.metrics import regression_metrics
from affect_corpus.config import AppConfig
from affect_corpus.utils.cache import ArtifactCache
from affect_corpus.utils.hash import stable_hash


def _dtype(name):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


class BaseSecondaryEmbedder:
    resolved_revision: str | None = None

    def embed(self, image_path, image_sha256):
        raise NotImplementedError


class DINOv2Embedder(BaseSecondaryEmbedder):
    def __init__(self, config: AppConfig):
        self.settings = config.secondary
        self.cache = ArtifactCache(config.paths.cache_root / "dinov2_embeddings")
        self.model = None
        self.processor = None
        self.resolved_revision = self.settings.revision

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        kwargs = {"torch_dtype": _dtype(self.settings.dtype)}
        if self.settings.revision:
            kwargs["revision"] = self.settings.revision
        self.processor = AutoImageProcessor.from_pretrained(
            self.settings.model_id, revision=self.settings.revision
        )
        self.model = (
            AutoModel.from_pretrained(self.settings.model_id, **kwargs)
            .eval()
            .to(self.settings.device)
        )

    def embed(self, image_path, image_sha256):
        self._load()
        import torch

        key = stable_hash(
            [image_sha256, self.settings.model_id, self.settings.revision, "dinov2"]
        )

        def creator(destination):
            inputs = self.processor(
                images=Image.open(image_path).convert("RGB"), return_tensors="pt"
            ).to(self.settings.device)
            with torch.inference_mode():
                out = self.model(**inputs)
            vec = out.last_hidden_state[:, 0, :].float().cpu().numpy()[0]
            vec /= np.linalg.norm(vec) + 1e-12
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, vec.astype(np.float32))
            return {"dimension": len(vec)}

        def validator(path: Path, metadata: dict) -> bool:
            try:
                value = np.load(path, allow_pickle=False)
                return (
                    value.ndim == 1
                    and len(value) == int(metadata.get("dimension", -1))
                    and np.isfinite(value).all()
                )
            except (OSError, ValueError, EOFError):
                return False

        p, _, _ = self.cache.get_or_create(key, ".npy", creator, validator=validator)
        return np.load(p, allow_pickle=False)


class MockSecondaryEmbedder(BaseSecondaryEmbedder):
    resolved_revision = "mock"

    def embed(self, image_path, image_sha256):
        arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=float)
        return (
            np.array(
                [arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean(), arr.std()]
            )
            / 255
        )


def build_secondary_embedder(config):
    return (
        DINOv2Embedder(config)
        if config.secondary.backend == "dinov2"
        else MockSecondaryEmbedder()
    )


@dataclass
class SecondaryAffectRegressor:
    model: Pipeline

    def predict(self, x):
        return np.clip(self.model.predict(x), 1, 7)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


def fit_secondary_regressor(
    config: AppConfig, frame: pd.DataFrame, embeddings: np.ndarray
):
    train = frame.split.isin(["calibration", "validation"]).to_numpy()
    test = (frame.split == "test").to_numpy()
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "ridge",
                RidgeCV(
                    alphas=np.asarray(config.secondary.ridge_alphas, dtype=float), cv=5
                ),
            ),
        ]
    )
    model.fit(
        embeddings[train], frame.loc[train, ["valence", "arousal"]].to_numpy(float)
    )
    reg = SecondaryAffectRegressor(model)
    pred = reg.predict(embeddings[test])
    truth = frame.loc[test, ["valence", "arousal"]].to_numpy(float)
    rows = []
    for i, name in enumerate(["valence", "arousal"]):
        rows.append({"dimension": name, **regression_metrics(truth[:, i], pred[:, i])})
    predictions = frame.loc[test, ["image_id", "split", "valence", "arousal"]].copy()
    predictions["secondary_valence"] = pred[:, 0]
    predictions["secondary_arousal"] = pred[:, 1]
    return reg, pd.DataFrame(rows), predictions
