from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from affect_corpus.analysis.metrics import regression_metrics
from affect_corpus.config import AppConfig
from affect_corpus.data.oasis import load_oasis_manifest
from affect_corpus.experiments.common import (
    calibrator_path,
    oasis_root,
    secondary_model_path,
)
from affect_corpus.models.calibration import AffectCalibrator
from affect_corpus.models.openai_validator import build_validator
from affect_corpus.models.secondary import (
    build_secondary_embedder,
    fit_secondary_regressor,
)
from affect_corpus.utils.hash import sha256_file
from affect_corpus.utils.io import append_jsonl, read_jsonl


def score_oasis_shard(config: AppConfig, task_index: int):
    frame = load_oasis_manifest(config)
    shard = frame.iloc[task_index :: config.oasis.openai_shards].copy()
    output = oasis_root(config) / "openai_shards" / f"shard_{task_index:03d}.jsonl"
    done = {x["image_id"] for x in read_jsonl(output)}
    validator = build_validator(config, None)
    for row in shard.itertuples():
        if row.image_id in done:
            continue
        sha = sha256_file(row.image_path)
        pred = validator.validate(row.image_path, sha)
        append_jsonl(
            output,
            {
                "image_id": row.image_id,
                "image_path": row.image_path,
                "raw_valence": pred.raw_valence,
                "raw_arousal": pred.raw_arousal,
                "confidence": pred.confidence,
                "safety_level": pred.safety_level,
                "graphic_content": pred.graphic_content,
                "contains_text": pred.contains_text,
                "input_tokens": pred.input_tokens,
                "output_tokens": pred.output_tokens,
                "api_cost_usd_incurred": pred.api_cost_usd_incurred,
                "api_cost_usd_counterfactual": pred.api_cost_usd_counterfactual,
            },
        )
    return output


def fit_oasis_calibration(config: AppConfig):
    manifest = load_oasis_manifest(config)
    rows = []
    for p in sorted((oasis_root(config) / "openai_shards").glob("shard_*.jsonl")):
        rows.extend(read_jsonl(p))
    predictions = pd.DataFrame(rows)
    if predictions.image_id.nunique() != len(manifest):
        raise RuntimeError(
            f"OASIS scoring incomplete: {predictions.image_id.nunique()}/{len(manifest)}"
        )
    frame = manifest.merge(
        predictions, on=["image_id", "image_path"], how="left", validate="one_to_one"
    )
    calibrator = AffectCalibrator.fit(frame[frame.split == "calibration"])
    calibrator.save(calibrator_path(config))
    calibrated = np.array(
        [calibrator.apply(v, a) for v, a in zip(frame.raw_valence, frame.raw_arousal)]
    )
    frame["calibrated_valence"] = calibrated[:, 0]
    frame["calibrated_arousal"] = calibrated[:, 1]
    frame.to_csv(oasis_root(config) / "openai_oasis_predictions.csv", index=False)
    metrics = []
    for split in ["calibration", "validation", "test"]:
        part = frame[frame.split == split]
        for status, prefix in [("raw", "raw_"), ("calibrated", "calibrated_")]:
            for dim in ["valence", "arousal"]:
                metrics.append(
                    {
                        "evaluator": "openai",
                        "split": split,
                        "status": status,
                        "dimension": dim,
                        **regression_metrics(part[dim], part[prefix + dim]),
                    }
                )
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(oasis_root(config) / "openai_oasis_metrics.csv", index=False)
    return metrics


def fit_oasis_secondary(config: AppConfig):
    frame = load_oasis_manifest(config)
    embedder = build_secondary_embedder(config)
    vectors = []
    for row in frame.itertuples():
        vectors.append(embedder.embed(row.image_path, sha256_file(row.image_path)))
    matrix = np.vstack(vectors)
    np.save(oasis_root(config) / "secondary_embeddings.npy", matrix)
    reg, metrics, predictions = fit_secondary_regressor(config, frame, matrix)
    reg.save(secondary_model_path(config))
    metrics.insert(0, "evaluator", "secondary")
    metrics.to_csv(oasis_root(config) / "secondary_oasis_metrics.csv", index=False)
    predictions.to_csv(
        oasis_root(config) / "secondary_oasis_predictions.csv", index=False
    )
    return metrics
