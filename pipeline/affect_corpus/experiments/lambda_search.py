from __future__ import annotations
from pathlib import Path
import json, pandas as pd
from affect_corpus.config import AppConfig
from affect_corpus.control.policies import LinUCBPolicy, fresh_bandit
from affect_corpus.control.reward import RewardWeights, simplex_grid
from affect_corpus.data.schedule import load_schedule
from affect_corpus.experiments.common import (
    run_schedule,
    selected_lambda_path,
    summarize_records,
)
from affect_corpus.utils.io import atomic_write_json


def make_lambda_manifest(config: AppConfig):
    rows = []
    for i, w in enumerate(simplex_grid(config.controller.lambda_step)):
        rows.append(
            {
                "lambda_index": i,
                "lambda_id": f"L{i:03d}",
                "lambda_affect": w.affect,
                "lambda_semantic": w.semantic,
                "lambda_dataset": w.dataset,
            }
        )
    frame = pd.DataFrame(rows)
    path = config.experiment.lambda_dir / "lambda_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def manifest(config):
    path = config.experiment.lambda_dir / "lambda_manifest.csv"
    return pd.read_csv(path) if path.exists() else make_lambda_manifest(config)


def _row_weights(row):
    return RewardWeights(
        float(row.lambda_affect), float(row.lambda_semantic), float(row.lambda_dataset)
    )


def _total_cells(config):
    return len(config.grid.values) ** 2


def run_lambda_candidate(config: AppConfig, task_index: int):
    row = manifest(config).iloc[task_index]
    lid = str(row.lambda_id)
    weights = _row_weights(row)
    root = config.experiment.lambda_dir / lid
    root.mkdir(parents=True, exist_ok=True)
    policy = fresh_bandit(config, f"{lid}_train")
    train = run_schedule(
        config,
        load_schedule(config, "lambda_train"),
        f"{lid}_train",
        weights,
        policy,
        root / "train.jsonl",
        f"{lid}_train",
        True,
    )
    policy_path = root / "policy_after_train.npz"
    policy.save(policy_path)
    frozen = LinUCBPolicy.load(f"{lid}_validation", policy_path)
    validation = run_schedule(
        config,
        load_schedule(config, "lambda_validation"),
        f"{lid}_validation",
        weights,
        frozen,
        root / "validation.jsonl",
        f"{lid}_validation",
        False,
    )
    payload = {
        "lambda_id": lid,
        **row.to_dict(),
        **{
            f"validation_{k}": v
            for k, v in summarize_records(validation, _total_cells(config)).items()
        },
        **{
            f"train_{k}": v
            for k, v in summarize_records(train, _total_cells(config)).items()
        },
        "policy_path": str(policy_path),
    }
    atomic_write_json(root / "summary.json", payload)
    return payload


def aggregate_lambda_summaries(config):
    rows = []
    for p in sorted(config.experiment.lambda_dir.glob("L*/summary.json")):
        rows.append(json.loads(p.read_text()))
    frame = pd.DataFrame(rows)
    if len(frame) != len(manifest(config)):
        raise RuntimeError(
            f"Lambda search incomplete: {len(frame)}/{len(manifest(config))}"
        )
    frame.to_csv(
        config.experiment.lambda_dir / "lambda_search_summary.csv", index=False
    )
    return frame


def select_confirmation_candidates(config):
    frame = aggregate_lambda_summaries(config)
    ranked = (
        frame.sort_values(
            [
                "validation_macro_hit_rate",
                "validation_mean_cost_usd",
                "validation_mean_final_distance",
            ],
            ascending=[False, True, True],
        )
        .head(config.controller.confirmation_top_k)
        .copy()
    )
    ranked["confirmation_index"] = range(len(ranked))
    ranked.to_csv(
        config.experiment.lambda_dir / "confirmation_candidates.csv", index=False
    )
    return ranked


def run_confirmation(config: AppConfig, task_index: int):
    candidates = pd.read_csv(
        config.experiment.lambda_dir / "confirmation_candidates.csv"
    )
    row = candidates.iloc[task_index]
    lid = str(row.lambda_id)
    weights = RewardWeights(
        float(row.lambda_affect), float(row.lambda_semantic), float(row.lambda_dataset)
    )
    policy = LinUCBPolicy.load(f"{lid}_confirmation", Path(row.policy_path))
    records = run_schedule(
        config,
        load_schedule(config, "lambda_confirmation"),
        f"{lid}_confirmation",
        weights,
        policy,
        config.experiment.lambda_dir / lid / "confirmation.jsonl",
        f"{lid}_confirmation",
        False,
    )
    payload = {
        "lambda_id": lid,
        "lambda_affect": weights.affect,
        "lambda_semantic": weights.semantic,
        "lambda_dataset": weights.dataset,
        **summarize_records(records, _total_cells(config)),
    }
    atomic_write_json(
        config.experiment.lambda_dir / lid / "confirmation_summary.json", payload
    )
    return payload


def finalize_lambda(config: AppConfig):
    rows = []
    for p in sorted(config.experiment.lambda_dir.glob("L*/confirmation_summary.json")):
        rows.append(json.loads(p.read_text()))
    frame = pd.DataFrame(rows)
    expected = len(
        pd.read_csv(config.experiment.lambda_dir / "confirmation_candidates.csv")
    )
    if len(frame) != expected:
        raise RuntimeError(f"Confirmation incomplete: {len(frame)}/{expected}")
    best = frame.sort_values("macro_hit_rate", ascending=False).iloc[0]
    cutoff = float(best.macro_hit_rate - best.macro_hit_se)  # one-standard-error rule
    eligible = frame[frame.macro_hit_rate >= cutoff].sort_values(
        ["mean_cost_usd", "mean_final_distance", "macro_hit_rate"],
        ascending=[True, True, False],
    )
    selected = eligible.iloc[0].to_dict()
    selected["selection_rule"] = (
        "one-SE macro hit rate, then minimum API cost, then distance"
    )
    selected["best_macro_hit_rate"] = float(best.macro_hit_rate)
    selected["eligibility_cutoff"] = cutoff
    frame["selected"] = frame.lambda_id.eq(selected["lambda_id"])
    frame.to_csv(
        config.experiment.lambda_dir / "lambda_confirmation_summary.csv", index=False
    )
    atomic_write_json(selected_lambda_path(config), selected)
    pd.DataFrame([selected]).to_csv(
        config.experiment.lambda_dir / "selected_lambda.csv", index=False
    )
    return selected
