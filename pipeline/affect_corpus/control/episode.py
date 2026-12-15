from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
from affect_corpus.config import AppConfig
from affect_corpus.control.policies import Policy, context_vector
from affect_corpus.control.reward import RewardWeights, components, total_reward
from affect_corpus.data.prompts import build_initial_prompt, build_repair_prompt
from affect_corpus.models.embeddings import CorpusMemory
from affect_corpus.types import CandidateRecord, EpisodeRecord, TargetEpisode
from affect_corpus.utils.hash import stable_int


def _decision(config, affect, semantic, technical, target):
    reasons = []
    within = (
        abs(affect.calibrated_valence - target.target_valence)
        <= config.acceptance.epsilon_valence
        and abs(affect.calibrated_arousal - target.target_arousal)
        <= config.acceptance.epsilon_arousal
    )
    if not within:
        reasons.append("affect_outside_tolerance")
    if config.acceptance.require_semantic_pass and not semantic.semantic_pass:
        reasons.append("semantic_failure")
    if not technical.valid_image:
        reasons.append("technical_failure")
    if config.acceptance.reject_near_duplicates and technical.near_duplicate:
        reasons.append("near_duplicate")
    if affect.safety_level in config.validator.reject_safety_levels:
        reasons.append("unsafe_content")
    if config.validator.reject_graphic_content and affect.graphic_content:
        reasons.append("graphic_content")
    if config.validator.reject_text and affect.contains_text:
        reasons.append("visible_text")
    return not reasons, reasons, within


def run_episode(
    config: AppConfig,
    target: TargetEpisode,
    method: str,
    weights: RewardWeights,
    policy: Policy,
    generator,
    validator,
    semantic_evaluator,
    memory: CorpusMemory,
    run_id: str,
    update_policy: bool = True,
) -> EpisodeRecord:
    base = build_initial_prompt(
        target.base_scene,
        target.target_valence,
        target.target_arousal,
        config.experiment.prompt_version,
    )
    prompt = base
    previous = None
    attempts = []
    max_attempts = 1 if method == "one_shot" else config.grid.max_attempts
    for attempt in range(1, max_attempts + 1):
        if attempt == 1:
            action = "initial"
            context = None
        else:
            deficit = memory.fill_deficit(target.cell_id)
            context = context_vector(
                target, previous, deficit, config.grid.max_attempts
            )
            action = policy.select(context, target, previous, attempt)
            prompt = build_repair_prompt(
                base,
                action,
                target.target_valence,
                target.target_arousal,
                previous.affect.calibrated_valence,
                previous.affect.calibrated_arousal,
                not previous.semantic.semantic_pass,
                previous.technical.near_duplicate,
                attempt,
            )
        seed = (
            stable_int([target.seed, "initial"])
            if attempt == 1
            else stable_int([target.seed, attempt, action])
        )
        artifact = generator.generate(prompt, config.generator.negative_prompt, seed)
        affect = validator.validate(artifact.path, artifact.sha256)
        semantic, technical, embedding = semantic_evaluator.assess(
            artifact.path,
            artifact.sha256,
            target.template_id,
            target.category,
            target.cell_id,
            memory,
        )
        ra, rs, rd, distance = components(
            affect,
            semantic,
            target.target_valence,
            target.target_arousal,
            memory.fill_deficit(target.cell_id),
        )
        reward = total_reward(weights, ra, rs, rd)
        accepted, reasons, within = _decision(
            config, affect, semantic, technical, target
        )
        image_path = artifact.path
        # Preserve formal accepted corpus in backed-up project storage; pilot/training images stay in scratch.
        if accepted and target.phase in {"final_test", "ablation_test"}:
            destination = (
                config.paths.results_root
                / "accepted_images"
                / run_id
                / f"{target.episode_id}.png"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(artifact.path, destination)
            image_path = destination
        record = CandidateRecord(
            attempt=attempt,
            action=action,
            prompt=prompt,
            negative_prompt=config.generator.negative_prompt,
            seed=seed,
            image_path=str(image_path),
            image_sha256=artifact.sha256,
            generation_seconds_incurred=artifact.seconds_incurred,
            generation_seconds_counterfactual=artifact.seconds_counterfactual,
            generation_cache_hit=artifact.cache_hit,
            affect=affect,
            semantic=semantic,
            technical=technical,
            affect_distance=distance,
            affect_within_tolerance=within,
            accepted=accepted,
            failure_reasons=reasons,
            reward_affect=ra,
            reward_semantic=rs,
            reward_dataset=rd,
            reward_total=reward,
            context_vector=None if context is None else context.tolist(),
        )
        attempts.append(record)
        if context is not None and policy.trainable and update_policy:
            policy.update(action, context, reward)
        previous = record
        if accepted:
            memory.add(target.cell_id, embedding, technical.perceptual_hash)
            break
    final = attempts[-1]
    return EpisodeRecord(
        run_id=run_id,
        method=method,
        lambda_affect=weights.affect,
        lambda_semantic=weights.semantic,
        lambda_dataset=weights.dataset,
        target=target,
        attempts=attempts,
        accepted=final.accepted,
        accepted_attempt=final.attempt if final.accepted else None,
        final_image_path=final.image_path,
        final_image_sha256=final.image_sha256,
        final_valence=final.affect.calibrated_valence,
        final_arousal=final.affect.calibrated_arousal,
        final_distance=final.affect_distance,
        total_generation_seconds_incurred=sum(
            x.generation_seconds_incurred for x in attempts
        ),
        total_generation_seconds_counterfactual=sum(
            x.generation_seconds_counterfactual for x in attempts
        ),
        total_api_cost_usd_incurred=sum(
            x.affect.api_cost_usd_incurred for x in attempts
        ),
        total_api_cost_usd_counterfactual=sum(
            x.affect.api_cost_usd_counterfactual for x in attempts
        ),
    )
