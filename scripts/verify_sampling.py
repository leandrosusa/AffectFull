"""Reproduce the two image samples and the template-grouped calibration split."""

from math import ceil

import numpy as np
import pandas as pd

from verify_automated import KEY, METHODS, OUT, SEED, accepts, read, require


def eligible(df):
    return df[(df.safety_level != "unsafe") & df.graphic_content.eq(0) & df.technical_valid.eq(1)]


def representative(endpoints):
    rng = np.random.default_rng(SEED + 41)
    schedule = endpoints.sort_values("order_index").drop_duplicates("episode_id")
    pool = eligible(endpoints).set_index(["episode_id", "method"]).sort_index()
    used, rows = set(), []
    for cell, part in schedule.groupby("cell_id"):
        ids = part.episode_id.to_numpy().copy()
        rng.shuffle(ids)
        # Draw the entire plan, including reserves, before evaluating eligibility.
        plan = [(eid, METHODS[rng.integers(len(METHODS))]) for eid in ids]
        count = 0
        for key in plan:
            if key not in pool.index:
                continue
            pair = pool.loc[[key]].reset_index()
            if len(pair) != 2 or used.intersection(pair.image_sha256):
                continue
            rows.append(pair)
            used.update(pair.image_sha256)
            count += 1
            if count == 2:
                break
        require(count == 2, f"Incomplete matching in {cell}")
    return pd.concat(rows, ignore_index=True).assign(
        sample_component="representative", sampling_stratum="paired_cell_sample"
    )


def diagnostics(df, used):
    rng = np.random.default_rng(SEED + 42)
    rows = []
    sizes = [
        ("primary_accepted", 16),
        ("cross_judge_disagreement", 16),
        ("calibration_disagreement", 12),
        ("extreme_targets", 8),
    ]
    for gen in ["zimage_replication", "sdxl"]:
        pool = eligible(df[df.generator == gen])
        # The original export considered methods in this order before dropping
        # duplicate hashes, so a shared image keeps its first policy label.
        pool = pool.assign(priority=pool.method.map({m: i for i, m in enumerate(METHODS)}))
        pool = pool.sort_values(["priority", "episode_id"]).drop_duplicates("image_sha256")
        pool = pool.sort_values("image_sha256")
        for group, n in sizes:
            x = pool[~pool.image_sha256.isin(used)]
            if group == "primary_accepted":
                x = x[x.primary_accepted == 1]
            elif group == "cross_judge_disagreement":
                x = x.sort_values("cross_judge_disagreement", ascending=False).head(
                    max(n, ceil(len(x) / 4))
                )
            elif group == "calibration_disagreement":
                raw = accepts(
                    x.raw_valence, x.raw_arousal, x.target_valence, x.target_arousal, True
                )
                cal = accepts(
                    x.primary_valence, x.primary_arousal, x.target_valence, x.target_arousal, True
                )
                x = x[raw != cal]
            else:
                x = x[x.target_valence.isin([1, 7]) | x.target_arousal.isin([1, 7])]
            chosen = x.iloc[rng.choice(len(x), size=n, replace=False)]
            used.update(chosen.image_sha256)
            rows.append(chosen.assign(sample_component="diagnostic", sampling_stratum=group))
    return pd.concat(rows, ignore_index=True)


def main():
    endpoints = read("endpoints.csv")
    rep = representative(endpoints)
    diag = diagnostics(endpoints, set(rep.image_sha256))
    sample = pd.concat([rep, diag], ignore_index=True)
    templates = sorted(sample.template_id.unique())
    np.random.default_rng(SEED + 71).shuffle(templates)
    development = templates[: round(0.6 * len(templates))]
    sample["human_split"] = np.where(sample.template_id.isin(development), "development", "test")
    keys = KEY + [
        "image_sha256",
        "template_id",
        "sample_component",
        "sampling_stratum",
        "human_split",
    ]
    records = sample[keys].sort_values(KEY).reset_index(drop=True)
    saved = read("tables/image_consensus.csv")[keys].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(records, saved, check_dtype=False)
    OUT.mkdir(parents=True, exist_ok=True)
    records.to_csv(OUT / "sample.csv", index=False)
    print("Verified 196 representative images, 104 diagnostic images and the 73-template split.")


if __name__ == "__main__":
    main()
