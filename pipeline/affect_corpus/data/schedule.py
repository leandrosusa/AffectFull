from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from affect_corpus.config import AppConfig
from affect_corpus.data.prompts import PromptBank
from affect_corpus.types import TargetEpisode
from affect_corpus.utils.hash import stable_int

PHASE_COUNTS = {
    "lambda_train": "lambda_train_per_cell",
    "lambda_validation": "lambda_validation_per_cell",
    "lambda_confirmation": "lambda_confirmation_per_cell",
    "final_test": "final_test_per_cell",
    "ablation_test": "ablation_test_per_cell",
}


def build_phase_schedule(config: AppConfig, phase: str) -> pd.DataFrame:
    if phase not in PHASE_COUNTS:
        raise ValueError(f"Unknown phase {phase}")
    count = int(getattr(config.grid, PHASE_COUNTS[phase]))
    bank = PromptBank(config.experiment.prompt_bank)
    categories = bank.categories
    rows = []
    for cell_index, (v, a) in enumerate(
        (v, a) for v in config.grid.values for a in config.grid.values
    ):
        cell_id = f"V{v}_A{a}"
        # Final test uses each of the 10 categories exactly once per cell.
        offset = (
            cell_index
            + stable_int([phase, config.experiment.global_seed], len(categories))
        ) % len(categories)
        for repetition in range(count):
            category = categories[(offset + repetition) % len(categories)]
            choices = bank.category_templates(category)
            template = choices[
                stable_int([phase, cell_id, repetition, category], len(choices))
            ]
            episode_id = (
                f"{phase}__{cell_id}__r{repetition:02d}__{template.template_id}"
            )
            rows.append(
                TargetEpisode(
                    episode_id=episode_id,
                    phase=phase,
                    target_valence=float(v),
                    target_arousal=float(a),
                    cell_id=cell_id,
                    repetition=repetition,
                    template_id=template.template_id,
                    category=category,
                    base_scene=template.scene,
                    seed=stable_int(
                        [config.experiment.global_seed, episode_id, "seed"]
                    ),
                    order_index=0,
                ).model_dump()
            )
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(
        stable_int([config.experiment.global_seed, phase, "order"])
    )
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame["order_index"] = np.arange(len(frame))
    return frame


def write_all_schedules(config: AppConfig) -> dict[str, Path]:
    config.ensure_directories()
    outputs = {}
    for phase in PHASE_COUNTS:
        destination = config.experiment.schedule_dir / f"{phase}.csv"
        build_phase_schedule(config, phase).to_csv(destination, index=False)
        outputs[phase] = destination
    return outputs


def load_schedule(config: AppConfig, phase: str) -> list[TargetEpisode]:
    path = config.experiment.schedule_dir / f"{phase}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run `python run.py develop schedule`; missing {path}")
    return [
        TargetEpisode.model_validate(x) for x in pd.read_csv(path).to_dict("records")
    ]


def schedule_summary(config: AppConfig) -> pd.DataFrame:
    rows = []
    for phase in PHASE_COUNTS:
        frame = pd.read_csv(config.experiment.schedule_dir / f"{phase}.csv")
        rows.append(
            {
                "phase": phase,
                "episodes": len(frame),
                "cells": frame.cell_id.nunique(),
                "categories": frame.category.nunique(),
                "min_per_cell": int(frame.groupby("cell_id").size().min()),
                "max_per_cell": int(frame.groupby("cell_id").size().max()),
            }
        )
    return pd.DataFrame(rows)
