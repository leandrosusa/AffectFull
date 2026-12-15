"""Prospective generator comparison with frozen original evaluators and policies."""

from __future__ import annotations
import copy, importlib.metadata, json, os, signal, time
from pathlib import Path
from io import BytesIO
import numpy as np, pandas as pd
from PIL import Image
from .core import *
from .audit import flatten, image_ok

_STOP = False


def _stop(signum, frame):
    global _STOP
    _STOP = True


def gpu_check():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No usable CUDA device.")
    x = torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
    }


def harden_legacy_cache():
    # Preserve the original validators/encoders but forbid age-only stealing of a live cache lock.
    from affect_corpus.utils import cache as legacy_cache

    if getattr(legacy_cache.DirectoryLock, "_revision_no_steal", False):
        return

    class NoAgeStealingLock(legacy_cache.DirectoryLock):
        _revision_no_steal = True

        def _remove_stale_lock(self):
            return False

    legacy_cache.DirectoryLock = NoAgeStealingLock


class SharedPacer:
    def __init__(self, c):
        self.path = out(c, "locks/api_pacer")
        self.interval = 60 / c["runtime"]["rate_limit_rpm"]

    def wait(self):
        with directory_lock(str(self.path) + ".lock", timeout=3600):
            last = float(self.path.read_text()) if self.path.exists() else 0
            delay = max(0, self.interval - (time.time() - last))
            if delay:
                time.sleep(delay)
            atomic_bytes(self.path, str(time.time()).encode())


class BudgetedJudge:
    def __init__(self, c, legacy):
        from affect_corpus.models.openai_validator import build_validator

        harden_legacy_cache()
        self.model = build_validator(legacy, out(c, "baseline/affect_calibrator.json"))
        if hasattr(self.model, "limiter"):
            self.model.limiter = SharedPacer(c)
        self.calls = 0
        self.cap = c["runtime"]["max_new_validation_calls_per_worker"]

    def validate(self, path, h):
        if self.calls >= self.cap:
            raise RuntimeError(
                "Per-worker validation-call cap reached; inspect logs before resuming"
            )
        if sha(path) != h:
            raise RuntimeError("Image checksum changed before judge call")
        pred = self.model.validate(path, h)
        if not pred.cache_hit:
            self.calls += 1
        return pred


class SDXLGenerator:
    def __init__(self, c, lock):
        self.c = c
        self.cfg = c["second_generator"]
        self.revision = lock["sdxl_revision"]
        self.pipe = None
        self.root = out(c, "runs/sdxl/images")
        self.root.mkdir(parents=True, exist_ok=True)

    def _load(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
        from compel import Compel, ReturnedEmbeddingsType

        expected = self.cfg["compel_version"]
        actual = importlib.metadata.version("compel")
        if actual != expected:
            raise RuntimeError(f"Expected compel {expected}; found {actual}.")
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            self.cfg["model_id"],
            revision=self.revision,
            torch_dtype=torch.float16,
            variant=self.cfg["variant"],
            use_safetensors=True,
        ).to("cuda")
        self.pipe.scheduler = EulerDiscreteScheduler.from_config(
            self.pipe.scheduler.config
        )
        self.pipe.enable_vae_slicing()
        self.compel = Compel(
            tokenizer=[self.pipe.tokenizer, self.pipe.tokenizer_2],
            text_encoder=[self.pipe.text_encoder, self.pipe.text_encoder_2],
            returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
            requires_pooled=[False, True],
            truncate_long_prompts=False,
            device="cuda",
        )

    def generate(self, prompt, negative_prompt, seed):
        from affect_corpus.models.generator import ImageArtifact

        key = digest(
            {
                "generator": self.cfg,
                "revision": self.revision,
                "prompt": prompt,
                "negative": negative_prompt,
                "seed": int(seed),
                "encoder": "compel_untruncated_padfix_v2",
                "scheduler": "EulerDiscreteScheduler",
            }
        )
        p = self.root / key[:2] / (key + ".png")
        meta = p.with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        with directory_lock(str(p) + ".lock"):
            if p.exists() and meta.exists():
                d = load(meta)
                ok, why = image_ok(p, d["sha256"])
                if not ok:
                    raise RuntimeError(
                        f"Invalid existing revision image {p}: {why}. Preserve and investigate; no silent overwrite."
                    )
                return ImageArtifact(
                    p, d["sha256"], 0.0, d["seconds"], True, self.revision
                )
            self._load()
            import torch

            start = time.perf_counter()
            with torch.inference_mode():
                pos, pooled = self.compel(prompt)
                neg, npool = self.compel(negative_prompt)
                empty_cond, _ = self.compel("")
                original_lengths = (pos.shape[1], neg.shape[1])
                pos, neg = self.compel.pad_conditioning_tensors_to_same_length(
                    [pos, neg], precomputed_padding=empty_cond
                )
                assert pos.shape == neg.shape
                assert pos.shape[1] >= max(original_lengths)
                print(
                    f"SDXL embedding lengths: {original_lengths} -> {pos.shape[1]}",
                    flush=True,
                )
                # Returned sequence may exceed 77; preserve all tokens in both encoders.
                image = (
                    self.pipe(
                        prompt_embeds=pos,
                        negative_prompt_embeds=neg,
                        pooled_prompt_embeds=pooled,
                        negative_pooled_prompt_embeds=npool,
                        width=self.cfg["width"],
                        height=self.cfg["height"],
                        num_inference_steps=self.cfg["steps"],
                        guidance_scale=self.cfg["guidance"],
                        generator=torch.Generator(device="cuda").manual_seed(int(seed)),
                    )
                    .images[0]
                    .convert("RGB")
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            b = BytesIO()
            image.save(b, format="PNG")
            atomic_bytes(p, b.getvalue())
            h = sha(p)
            dump(
                meta,
                {
                    "sha256": h,
                    "seconds": seconds,
                    "seed": int(seed),
                    "revision": self.revision,
                    "positive_embedding_tokens": int(pos.shape[1]),
                    "negative_embedding_tokens": int(neg.shape[1]),
                    "model_id": self.cfg["model_id"],
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "dimensions": list(image.size),
                },
            )
            return ImageArtifact(p, h, seconds, seconds, False, self.revision)


class PersistingZImage:
    """New replication only: never regenerate and relabel a missing old image."""

    def __init__(self, c, legacy):
        from affect_corpus.models.generator import build_generator

        x = legacy.model_copy(deep=True)
        x.paths.cache_root = out(c, "runs/zimage_replication/persistent_cache")
        self.model = build_generator(x)

    def generate(self, *args):
        return self.model.generate(*args)


def services(c, gen, lock):
    from affect_corpus.models.embeddings import build_semantic_evaluator

    x = get_legacy(c)
    # No behavior change in calibration, semantic gates, primary prompt or action set.
    generator = SDXLGenerator(c, lock) if gen == "sdxl" else PersistingZImage(c, x)
    return x, generator, BudgetedJudge(c, x), build_semantic_evaluator(x)


def policy_for(c, method, legacy):
    from affect_corpus.control.policies import build_method_policy
    from affect_corpus.control.reward import RewardWeights

    p = (
        out(c, "baseline/policies", method + ".npz")
        if method.endswith("_bandit")
        else None
    )
    policy = build_method_policy(legacy, method, p, legacy.experiment.global_seed)
    d = load(out(c, "baseline/selected_lambda.json"))
    w = (
        RewardWeights(1 / 3, 1 / 3, 1 / 3)
        if method == "equal_weight_bandit"
        else RewardWeights(
            d["lambda_affect"], d["lambda_semantic"], d["lambda_dataset"]
        )
    )
    return policy, w


def run_single(
    c,
    target,
    method,
    policy,
    w,
    legacy,
    generator,
    judge,
    semantic,
    memory,
    partial_path,
    run_id,
):
    from affect_corpus.types import CandidateRecord, EpisodeRecord
    from affect_corpus.control.episode import _decision
    from affect_corpus.control.policies import context_vector
    from affect_corpus.control.reward import components, total_reward
    from affect_corpus.data.prompts import build_initial_prompt, build_repair_prompt
    from affect_corpus.utils.hash import stable_int

    base = build_initial_prompt(
        target.base_scene,
        target.target_valence,
        target.target_arousal,
        legacy.experiment.prompt_version,
    )
    attempts = (
        [
            CandidateRecord.model_validate(a)
            for a in load(partial_path).get("attempts", [])
        ]
        if partial_path.exists()
        else []
    )
    K = 1 if method == "one_shot" else c["max_attempts"]
    for t in range(len(attempts) + 1, K + 1):
        if attempts and attempts[-1].accepted:
            break
        if _STOP:
            raise InterruptedError(
                "Slurm requested stop; committed candidate checkpoint retained"
            )
        if t == 1:
            action = "initial"
            context = None
            prompt = base
        else:
            prev = attempts[-1]
            context = context_vector(
                target, prev, memory.fill_deficit(target.cell_id), K
            )
            action = policy.select(context, target, prev, t)
            prompt = build_repair_prompt(
                base,
                action,
                target.target_valence,
                target.target_arousal,
                prev.affect.calibrated_valence,
                prev.affect.calibrated_arousal,
                not prev.semantic.semantic_pass,
                prev.technical.near_duplicate,
                t,
            )
        # Matches original randomization rule WITHIN a generator. Cross-model seeds are not matched pixels.
        seed = (
            stable_int([target.seed, "initial"])
            if t == 1
            else stable_int([target.seed, t, action])
        )
        artifact = generator.generate(prompt, legacy.generator.negative_prompt, seed)
        pred = judge.validate(artifact.path, artifact.sha256)
        sem, tech, embedding = semantic.assess(
            artifact.path,
            artifact.sha256,
            target.template_id,
            target.category,
            target.cell_id,
            memory,
        )
        ra, rs, rd, dist = components(
            pred,
            sem,
            target.target_valence,
            target.target_arousal,
            memory.fill_deficit(target.cell_id),
        )
        accepted, reasons, within = _decision(legacy, pred, sem, tech, target)
        a = CandidateRecord(
            attempt=t,
            action=action,
            prompt=prompt,
            negative_prompt=legacy.generator.negative_prompt,
            seed=seed,
            image_path=str(artifact.path),
            image_sha256=artifact.sha256,
            generation_seconds_incurred=artifact.seconds_incurred,
            generation_seconds_counterfactual=artifact.seconds_counterfactual,
            generation_cache_hit=artifact.cache_hit,
            affect=pred,
            semantic=sem,
            technical=tech,
            affect_distance=dist,
            affect_within_tolerance=within,
            accepted=accepted,
            failure_reasons=reasons,
            reward_affect=ra,
            reward_semantic=rs,
            reward_dataset=rd,
            reward_total=total_reward(w, ra, rs, rd),
            context_vector=None if context is None else context.tolist(),
        )
        attempts.append(a)
        dump(
            partial_path,
            {
                "episode_id": target.episode_id,
                "attempts": [a.model_dump(mode="json") for a in attempts],
            },
        )
        if accepted:
            break
    final = attempts[-1]
    r = EpisodeRecord(
        run_id=run_id,
        method=method,
        lambda_affect=w.affect,
        lambda_semantic=w.semantic,
        lambda_dataset=w.dataset,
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
            a.generation_seconds_incurred for a in attempts
        ),
        total_generation_seconds_counterfactual=sum(
            a.generation_seconds_counterfactual for a in attempts
        ),
        total_api_cost_usd_incurred=sum(
            a.affect.api_cost_usd_incurred for a in attempts
        ),
        total_api_cost_usd_counterfactual=sum(
            a.affect.api_cost_usd_counterfactual for a in attempts
        ),
    )
    return r


def run(c, gen, index, pilot=False):
    global _STOP
    _STOP = False
    if gen not in ["sdxl", "zimage_replication"]:
        raise ValueError(
            "Archived baseline is read-only; use sdxl or zimage_replication"
        )
    lock = is_locked(c)
    hardware = gpu_check()
    method = c["methods"][index]
    signal.signal(signal.SIGTERM, _stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _stop)
    if not pilot and not out(c, "audit", f"{gen}_pilot.json").exists():
        raise RuntimeError("Run the real pilot for this generator before formal jobs")
    prefix = out(c, "pilots", gen, method) if pilot else out(c, "runs", gen, method)
    prefix.mkdir(parents=True, exist_ok=True)
    from affect_corpus.models.embeddings import CorpusMemory
    from affect_corpus.types import TargetEpisode, EpisodeRecord

    with directory_lock(prefix / "worker.lock", timeout=1):
        legacy, generator, judge, semantic = services(c, gen, lock)
        policy, w = policy_for(c, method, legacy)
        memory = CorpusMemory(10)
        df = schedule(c)
        if pilot:
            df = df[(df.target_valence == 4) & (df.target_arousal == 4)].head(1).copy()
            df["episode_id"] = "PILOT_" + df.episode_id
        dump(
            prefix / ("runtime_" + str(os.getenv("SLURM_JOB_ID", "local")) + ".json"),
            {
                "generator": gen,
                "method": method,
                "environment": pipeline_environment(),
                **hardware,
                "policy_mode": "frozen_transfer"
                if method.endswith("_bandit")
                else "fixed",
                "study_lock_sha": sha(out(c, "study_lock.json")),
                "generator_revision": lock["sdxl_revision"]
                if gen == "sdxl"
                else legacy.generator.revision,
            },
        )
        start = time.monotonic()
        for row in df.to_dict("records"):
            t = TargetEpisode.model_validate(row)
            ep = prefix / "episodes" / (t.episode_id + ".json")
            partial = prefix / "partial" / (t.episode_id + ".json")
            if ep.exists():
                r = EpisodeRecord.model_validate(load(ep))
            else:
                if (
                    _STOP
                    or time.monotonic() - start
                    > 3600 * c["runtime"]["max_gpu_hours_per_invocation"]
                ):
                    raise InterruptedError(
                        "Time-budget checkpoint. Resubmit same generator/method; completed episodes are preserved."
                    )
                r = run_single(
                    c,
                    t,
                    method,
                    policy,
                    w,
                    legacy,
                    generator,
                    judge,
                    semantic,
                    memory,
                    partial,
                    f"r1_{gen}_{method}",
                )
                dump(ep, r.model_dump(mode="json"))
                partial.unlink(missing_ok=True)
                print(
                    f"{gen} {method} {t.order_index + 1}/490 {t.episode_id} accepted={r.accepted}",
                    flush=True,
                )
            if r.accepted:
                a = r.attempts[-1]
                sem, tech, vec = semantic.assess(
                    a.image_path,
                    a.image_sha256,
                    t.template_id,
                    t.category,
                    t.cell_id,
                    memory,
                )
                memory.add(t.cell_id, vec, tech.perceptual_hash)
        dump(
            prefix / "complete.json",
            {
                "n": len(df),
                "generator": gen,
                "method": method,
                "new_judge_calls_this_invocation": judge.calls,
            },
        )
        if pilot:
            dump(
                out(c, "audit", f"{gen}_pilot.json"),
                {"passed": True, "study_lock_sha": sha(out(c, "study_lock.json"))},
            )


def collect(c):
    is_locked(c)
    frames = []
    for gen in generators(c):
        rows = []
        for method in c["methods"]:
            paths = list(out(c, "runs", gen, method, "episodes").glob("*.json"))
            if len(paths) != 490:
                raise RuntimeError(
                    f"{gen}/{method}: {len(paths)}/490 episodes; not complete"
                )
            rr = [load(p) for p in paths]
            if {r["target"]["episode_id"] for r in rr} != set(schedule(c).episode_id):
                raise RuntimeError("Episode ID mismatch")
            for p, r in zip(paths, rr):
                rows.append(flatten(r, gen, p))
        frames.append(pd.DataFrame(rows))
    frame = pd.concat(frames, ignore_index=True)
    save_csv(out(c, "analysis/combined_endpoints.csv"), frame)
    return frame


def secondary(c):
    from affect_corpus.models.secondary import (
        SecondaryAffectRegressor,
        build_secondary_embedder,
    )

    harden_legacy_cache()
    f = collect(c)
    embed = build_secondary_embedder(get_legacy(c))
    from frozen_ridge import predict

    weights = out(c, "baseline/dinov2_ridge.npz")
    cache = out(c, "analysis/secondary_by_hash.json")
    d = load(cache) if cache.exists() else {}
    for row in f.itertuples():
        if row.image_sha256 not in d:
            if sha(row.image_path) != row.image_sha256:
                raise RuntimeError("Pixel mismatch at secondary evaluation")
            v = predict(weights, embed.embed(row.image_path, row.image_sha256))
            d[row.image_sha256] = [float(v[0]), float(v[1])]
            dump(cache, d)
    f[["secondary_valence", "secondary_arousal"]] = [d[key] for key in f.image_sha256]
    save_csv(out(c, "analysis/combined_endpoints.csv"), f)
    return f
