from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from affect_corpus.config import AppConfig
from affect_corpus.control.episode import run_episode
from affect_corpus.control.policies import LinUCBPolicy, replay_policy
from affect_corpus.control.reward import RewardWeights
from affect_corpus.models.calibration import AffectCalibrator
from affect_corpus.models.embeddings import CorpusMemory, build_semantic_evaluator
from affect_corpus.models.generator import build_generator
from affect_corpus.models.openai_validator import build_validator
from affect_corpus.types import EpisodeRecord, TargetEpisode
from affect_corpus.utils.io import append_jsonl, read_jsonl
from affect_corpus.utils.system import write_runtime_manifest


def oasis_root(config):
    return config.paths.results_root / "oasis"


def calibrator_path(config):
    return oasis_root(config) / "affect_calibrator.json"


def secondary_model_path(config):
    return oasis_root(config) / "secondary_regressor.joblib"


def selected_lambda_path(config):
    return config.experiment.lambda_dir / "selected_lambda.json"


def build_services(config: AppConfig, with_generator=True, with_semantic=True):
    generator = build_generator(config) if with_generator else None
    validator = build_validator(config, calibrator_path(config))
    semantic = build_semantic_evaluator(config) if with_semantic else None
    return generator, validator, semantic


def restore_memory(config, rows, semantic, target_quota):
    memory = CorpusMemory(target_quota)
    for row in rows:
        if not row.get("accepted"):
            continue
        final = row["attempts"][-1]
        path = Path(final["image_path"])
        if not path.exists():
            continue
        sem, tech, vec = semantic.assess(
            path,
            final["image_sha256"],
            row["target"]["template_id"],
            row["target"]["category"],
            row["target"]["cell_id"],
            memory,
        )
        memory.add(row["target"]["cell_id"], vec, tech.perceptual_hash)
    return memory


def run_schedule(
    config: AppConfig,
    targets: list[TargetEpisode],
    method: str,
    weights: RewardWeights,
    policy,
    output_path: Path,
    run_id: str,
    update_policy: bool,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(output_path)
    done = {x["target"]["episode_id"] for x in rows}
    if update_policy and isinstance(policy, LinUCBPolicy) and rows:
        replay_policy(policy, rows)
    quota = max(1, max(pd.Series([x.cell_id for x in targets]).value_counts()))
    generator, validator, semantic = build_services(config)
    memory = restore_memory(config, rows, semantic, quota)
    manifest = output_path.with_suffix(".runtime.json")
    if not manifest.exists():
        write_runtime_manifest(
            config,
            manifest,
            getattr(generator, "resolved_revision", None),
            getattr(semantic, "resolved_revision", None),
        )
    for target in sorted(targets, key=lambda x: x.order_index):
        if target.episode_id in done:
            continue
        record = run_episode(
            config,
            target,
            method,
            weights,
            policy,
            generator,
            validator,
            semantic,
            memory,
            run_id,
            update_policy=update_policy,
        )
        append_jsonl(output_path, record.model_dump(mode="json"))
        if update_policy and getattr(policy, "trainable", False):
            policy.save(output_path.with_suffix(".policy.npz"))
    return [EpisodeRecord.model_validate(x) for x in read_jsonl(output_path)]


def flatten_episodes(records):
    rows = []
    for r in records:
        final = r.attempts[-1]
        rows.append(
            {
                "run_id": r.run_id,
                "method": r.method,
                "episode_id": r.target.episode_id,
                "phase": r.target.phase,
                "cell_id": r.target.cell_id,
                "category": r.target.category,
                "template_id": r.target.template_id,
                "target_valence": r.target.target_valence,
                "target_arousal": r.target.target_arousal,
                "accepted": int(r.accepted),
                "accepted_attempt": r.accepted_attempt,
                "attempts": len(r.attempts),
                "final_valence": r.final_valence,
                "final_arousal": r.final_arousal,
                "final_distance": r.final_distance,
                "semantic_score": final.semantic.score,
                "semantic_pass": int(final.semantic.semantic_pass),
                "novelty_score": final.semantic.novelty_score,
                "near_duplicate": int(final.technical.near_duplicate),
                "safety_level": final.affect.safety_level,
                "contains_text": int(final.affect.contains_text),
                "graphic_content": int(final.affect.graphic_content),
                "api_cost_usd_incurred": r.total_api_cost_usd_incurred,
                "api_cost_usd_counterfactual": r.total_api_cost_usd_counterfactual,
                "gpu_seconds_incurred": r.total_generation_seconds_incurred,
                "gpu_seconds_counterfactual": r.total_generation_seconds_counterfactual,
                "lambda_affect": r.lambda_affect,
                "lambda_semantic": r.lambda_semantic,
                "lambda_dataset": r.lambda_dataset,
                "final_image_path": r.final_image_path,
                "final_image_sha256": r.final_image_sha256,
                "failure_reasons": ";".join(final.failure_reasons),
            }
        )
    return pd.DataFrame(rows)


def summarize_records(records, total_cells):
    frame = flatten_episodes(records)
    cell = frame.groupby("cell_id").accepted.mean()
    accepted_cells = frame.loc[frame.accepted == 1, "cell_id"].nunique()
    return {
        "n_episodes": len(frame),
        "macro_hit_rate": float(cell.mean()),
        "macro_hit_se": float(cell.std(ddof=1) / np.sqrt(len(cell)))
        if len(cell) > 1
        else 0.0,
        "overall_hit_rate": float(frame.accepted.mean()),
        "mean_final_distance": float(frame.final_distance.mean()),
        "mean_attempts": float(frame.attempts.mean()),
        "mean_cost_usd": float(frame.api_cost_usd_counterfactual.mean()),
        "mean_gpu_seconds": float(frame.gpu_seconds_counterfactual.mean()),
        "mean_semantic_score": float(frame.semantic_score.mean()),
        "accepted_occupancy": float(accepted_cells / total_cells),
    }
