from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from affect_corpus.config import AppConfig

FILENAMES = ["filename", "file", "image", "image_name", "Image", "Theme"]
VALENCES = ["valence", "Valence", "Valence_mean", "valence_mean"]
AROUSALS = ["arousal", "Arousal", "Arousal_mean", "arousal_mean"]


def _column(frame, requested, choices):
    if requested in frame.columns:
        return requested
    for x in choices:
        if x in frame.columns:
            return x
    raise KeyError(f"Could not find {requested}; columns={list(frame.columns)}")


def _image(image_dir: Path, name: str) -> Path:
    raw = Path(str(name))
    candidates = [image_dir / raw, image_dir / raw.name]
    if not raw.suffix:
        candidates += [
            image_dir / f"{raw.name}{s}" for s in [".jpg", ".jpeg", ".png", ".bmp"]
        ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(f"Image {name!r} not found under {image_dir}")


def _strata(frame):
    # 3x3 bins are robust enough for a 60/20/20 stratified split.
    labels = [1, 2, 3]
    v = pd.cut(frame.valence, [0.99, 3, 5, 7.01], labels=labels, include_lowest=True)
    a = pd.cut(frame.arousal, [0.99, 3, 5, 7.01], labels=labels, include_lowest=True)
    return pd.Series([f"V{x}_A{y}" for x, y in zip(v, a)], index=frame.index)


def prepare_oasis_manifest(config: AppConfig) -> pd.DataFrame:
    src = pd.read_csv(config.oasis.metadata_csv)
    fc = _column(src, config.oasis.filename_column, FILENAMES)
    vc = _column(src, config.oasis.valence_column, VALENCES)
    ac = _column(src, config.oasis.arousal_column, AROUSALS)
    frame = (
        pd.DataFrame(
            {
                "source_filename": src[fc].astype(str),
                "valence": pd.to_numeric(src[vc], errors="coerce"),
                "arousal": pd.to_numeric(src[ac], errors="coerce"),
            }
        )
        .dropna()
        .reset_index(drop=True)
    )
    frame["image_path"] = [
        str(_image(config.oasis.image_dir, x)) for x in frame.source_filename
    ]
    frame["image_id"] = [f"oasis_{i:04d}" for i in range(len(frame))]
    frame["stratum"] = _strata(frame)
    if config.oasis.expected_images and len(frame) != config.oasis.expected_images:
        raise ValueError(
            f"Expected {config.oasis.expected_images} OASIS images, found {len(frame)}"
        )
    trainval, test = train_test_split(
        frame,
        test_size=config.oasis.test_fraction,
        random_state=config.oasis.split_seed,
        stratify=frame.stratum,
    )
    relative = config.oasis.validation_fraction / (
        config.oasis.calibration_fraction + config.oasis.validation_fraction
    )
    calibration, validation = train_test_split(
        trainval,
        test_size=relative,
        random_state=config.oasis.split_seed + 1,
        stratify=trainval.stratum,
    )
    frame["split"] = ""
    frame.loc[calibration.index, "split"] = "calibration"
    frame.loc[validation.index, "split"] = "validation"
    frame.loc[test.index, "split"] = "test"
    frame = frame.sort_values("image_id").reset_index(drop=True)
    config.oasis.manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.oasis.manifest_csv, index=False)
    return frame


def load_oasis_manifest(config: AppConfig) -> pd.DataFrame:
    if not config.oasis.manifest_csv.exists():
        raise FileNotFoundError(
            f"Run `python run.py develop prepare`; missing {config.oasis.manifest_csv}"
        )
    return pd.read_csv(config.oasis.manifest_csv)
