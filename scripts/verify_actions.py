"""Replay the policies on recorded feedback without calling a model."""

from collections import Counter
import sys
from types import SimpleNamespace

import yaml

from verify_automated import ROOT, read, require

PIPELINE = ROOT / "pipeline"
sys.path.insert(0, str(PIPELINE))
from affect_corpus.control.policies import (
    LinUCBPolicy,
    RuleBasedPolicy,
    UnchangedRetryPolicy,
    context_vector,
)
from affect_corpus.data.prompts import PromptBank, build_initial_prompt, build_repair_prompt
from affect_corpus.utils.hash import stable_int


def previous_record(r):
    # Only the fields consumed by the control policy are needed here.
    return SimpleNamespace(
        attempt=r.attempt,
        affect=SimpleNamespace(
            calibrated_valence=r.calibrated_valence, calibrated_arousal=r.calibrated_arousal
        ),
        semantic=SimpleNamespace(
            score=r.reward_semantic,
            novelty_score=r.novelty_score,
            semantic_pass=bool(r.semantic_pass),
        ),
        technical=SimpleNamespace(near_duplicate=bool(r.near_duplicate)),
    )


def main():
    conf = yaml.safe_load((PIPELINE / "configs/study.yaml").read_text(encoding="utf-8"))
    bank = PromptBank(PIPELINE / "prompts/semantic_templates.yaml")
    targets = read("../pipeline/frozen/final_test.csv")
    lookup = {t.episode_id: t for t in targets.itertuples()}
    # Check the companion CSVs against the exact template bank and the frozen input seeds.
    scenes = read("scenes.csv")
    schedule = read("schedule.csv")
    require(len(scenes) == scenes.template_id.nunique() == len(bank.by_id) == 80, "Scene count")
    require(len(schedule) == schedule.episode_id.nunique() == len(lookup) == 490, "Schedule count")
    for row in scenes.itertuples():
        template = bank.by_id[row.template_id]
        require(
            (row.category, row.base_scene) == (template.category, template.scene),
            f"Scene metadata mismatch: {row.template_id}",
        )
    for row in schedule.itertuples():
        t = lookup[row.episode_id]
        fields = ["order_index", "target_valence", "target_arousal", "category", "template_id"]
        require(
            all(getattr(t, k) == getattr(row, k) for k in fields),
            f"Schedule mismatch: {row.episode_id}",
        )
        require(stable_int([t.seed, "initial"]) == row.initial_seed, f"Bad seed: {row.episode_id}")
    print("Verified 80 scenes and all 490 assignments and first-attempt seeds.")
    policies = {"rule_based": RuleBasedPolicy(), "unchanged_retry": UnchangedRetryPolicy()}
    for key in ["optimized_bandit", "equal_weight_bandit"]:
        policies[key] = LinUCBPolicy.load(key, PIPELINE / "frozen/policies" / f"{key}.npz")
    records = read("attempts.csv.gz")
    retries = 0
    for (gen, method), run in records.groupby(["generator", "method"]):
        counts = Counter()
        prev, episode, base = None, None, None
        for row in run.sort_values(["order_index", "attempt"]).itertuples():
            t = lookup[row.episode_id]
            location = f"{gen}/{method}/{t.episode_id} attempt {row.attempt}"
            require(
                (t.order_index, t.cell_id, t.template_id, t.target_valence, t.target_arousal)
                == (
                    row.order_index,
                    row.cell_id,
                    row.template_id,
                    row.target_valence,
                    row.target_arousal,
                ),
                f"Target mismatch: {location}",
            )
            require(t.base_scene == bank.by_id[t.template_id].scene, f"Scene mismatch: {location}")
            if row.attempt == 1:
                episode = row.episode_id
                base = build_initial_prompt(
                    t.base_scene,
                    t.target_valence,
                    t.target_arousal,
                    conf["experiment"]["prompt_version"],
                )
                action, prompt = "initial", base
                seed = stable_int([t.seed, "initial"])
            else:
                require(
                    prev is not None
                    and episode == row.episode_id
                    and prev.attempt + 1 == row.attempt,
                    f"Bad sequence: {location}",
                )
                deficit = 1 - counts[t.cell_id] / 10
                context = context_vector(t, prev, deficit, 4)
                action = policies[method].select(context, t, prev, row.attempt)
                seed = stable_int([t.seed, row.attempt, action])
                prompt = build_repair_prompt(
                    base,
                    action,
                    t.target_valence,
                    t.target_arousal,
                    prev.affect.calibrated_valence,
                    prev.affect.calibrated_arousal,
                    not prev.semantic.semantic_pass,
                    prev.technical.near_duplicate,
                    row.attempt,
                )
                retries += 1
            require(
                (action, seed, prompt, conf["generator"]["negative_prompt"])
                == (row.action, row.seed, row.prompt, row.negative_prompt),
                f"Action or prompt mismatch: {location}",
            )
            prev = previous_record(row)
            counts[t.cell_id] += row.accepted
    print(f"Verified {len(records):,} prompts and seeds, including {retries:,} retry decisions.")


if __name__ == "__main__":
    main()
