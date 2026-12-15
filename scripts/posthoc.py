"""Reproduce the three post hoc analyses from the two-generator study.

Run python scripts/posthoc.py from the repository root. Each output table is
checked against the published table before writing it to outputs/analysis/.
These descriptive analyses leave the original images and stopping rules fixed.
"""

import json

import numpy as np
import pandas as pd
from verify_automated import (
    DATA,
    EPSILONS,
    KEY,
    METHODS,
    OUT,
    accepts,
    calibrated,
    compare,
    gates,
    read,
    require,
)

MODELS = {"sdxl": "SDXL", "zimage_replication": "Z-Image"}
NOMINAL = 0.75
AXES = ("valence", "arousal")


def eligible(frame, fits, eps):
    """Marginal support test. A permitted target can still fail joint acceptance."""
    mask = pd.Series(True, index=frame.index)
    for dim in AXES:
        ends = calibrated([1, 7], fits[dim], "original_affine")
        mask &= frame["target_" + dim].between(ends.min() - eps, ends.max() + eps)
    return mask


def score(frame, source, eps=NOMINAL):
    """Match both coordinates before applying the six recorded checks."""
    return accepts(
        frame[source + "_valence"],
        frame[source + "_arousal"],
        frame.target_valence,
        frame.target_arousal,
        True,
        eps,
    )


def representative(endpoints):
    """Match on the exact policy role and verify image identity before scoring."""
    h = read("tables/image_consensus.csv")
    h = h[h.sample_component.eq("representative")].copy()
    require(len(h) == h.image_sha256.nunique() == 196, "Bad representative sample")
    require(h.pair_id.nunique() == 98, "Expected 98 matched pairs")
    require(h.groupby("pair_id").generator.nunique().eq(2).all(), "Missing matched generator")
    require(h.n_complete_pairs.eq(20).all(), "Incomplete human means")
    columns = KEY + ["image_sha256", "human_valence", "human_arousal"]
    aligned = endpoints.merge(h[columns], on=KEY + ["image_sha256"], validate="one_to_one")
    require(len(aligned) == len(h), "Image or policy does not match the endpoint file")
    return aligned


def human_support(h, fits):
    rows = []
    for gen, label in MODELS.items():
        subset = h[h.generator.eq(gen)]
        require(len(subset) == 98, "Unexpected number of images per generator")
        require(subset.groupby("cell_id").size().eq(2).all(), "Unbalanced target grid")
        for eps in EPSILONS:
            allowed = eligible(subset, fits, eps)
            for status in (True, False):
                group = subset[allowed.eq(status)]
                human = score(group, "human", eps)
                affect = score(group, "primary", eps)
                passed = affect & gates(group)
                if not status:
                    require(not affect.any(), "A primary score passed outside affine support")
                rows.append(
                    {
                        "generator": label,
                        "epsilon": eps,
                        "affine_range_eligible": int(status),
                        "cells": group.cell_id.nunique(),
                        "images": len(group),
                        "human_hits": human.sum(),
                        "affect_hits": affect.sum(),
                        "overlap_affect": (human & affect).sum(),
                        "full_accepts": passed.sum(),
                        "overlap_full": (human & passed).sum(),
                    }
                )
    compare("human_support", rows, ["generator", "epsilon", "affine_range_eligible"])
    for status in (1, 0):
        group = [
            r for r in rows if r["epsilon"] == NOMINAL and r["affine_range_eligible"] == status
        ]
        hits = sum(r["human_hits"] for r in group)
        n = sum(r["images"] for r in group)
        affect = sum(r["overlap_affect"] for r in group)
        overlap = sum(r["overlap_full"] for r in group)
        where = "within" if status else "outside"
        print(f"    Human mean hits {where} eligible cells: {hits}/{n}, {overlap} also accepted.")
        if hits:
            print(
                f"    Of those hits, {hits - affect} missed an automated affect threshold and "
                f"{affect - overlap} passed both thresholds but failed an additional check."
            )


def logged_attempts(fits):
    """Count all post-initial records, including cached candidates across policies."""
    attempts = read(
        "attempts.csv.gz",
        usecols=[
            *KEY,
            "attempt",
            "cell_id",
            "target_valence",
            "target_arousal",
            "accepted",
        ],
    )
    require(len(attempts) == 15813, "Unexpected number of attempt records")
    rows = []
    for gen, label in MODELS.items():
        group = attempts[attempts.generator.eq(gen)]
        require(group.cell_id.nunique() == 49, "Incomplete grid")
        allowed = eligible(group, fits, NOMINAL)
        retries = group.attempt.gt(1)
        require(not group.loc[~allowed, "accepted"].any(), "Acceptance outside affine support")
        # Check that every multi-attempt policy exhausted its budget in every excluded cell.
        blocked = group[~allowed & group.method.ne("one_shot")]
        sequences = blocked.groupby(KEY).attempt.apply(lambda s: sorted(s))
        require(
            len(sequences) == len(blocked.method.unique()) * 10 * blocked.cell_id.nunique(),
            "Incomplete excluded-cell runs",
        )
        require(all(seq == [1, 2, 3, 4] for seq in sequences), "Missing excluded-cell retries")
        rows.append(
            {
                "generator": label,
                "attempt_records": len(group),
                "post_initial": retries.sum(),
                "excluded_retries": (~allowed & retries).sum(),
                "marginal_ceiling": group.loc[allowed, "cell_id"].nunique(),
            }
        )
    compare("logged_attempts", rows, ["generator"])
    blocked = sum(r["excluded_retries"] for r in rows)
    total = sum(r["post_initial"] for r in rows)
    print(f"    Retries outside eligible cells: {blocked:,}/{total:,} ({blocked / total:.1%}).")


def rescored_endpoints(frame):
    """Change only the evaluator's V-A estimates. Keep G and endpoints fixed."""
    rows = []
    for (gen, method), group in frame.groupby(["generator", "method"], sort=True):
        require(len(group) == group.episode_id.nunique() == 490, "Expected 490 matched episodes")
        passed = gates(group)
        primary = score(group, "primary") & passed
        other = score(group, "secondary") & passed
        np.testing.assert_array_equal(primary, group.primary_accepted)
        rows.append(
            {
                "generator": MODELS[gen],
                "method": method,
                "n": len(group),
                "primary": primary.sum(),
                "primary_cells": group.loc[primary, "cell_id"].nunique(),
                "dino": other.sum(),
                "dino_cells": group.loc[other, "cell_id"].nunique(),
                "both": (primary & other).sum(),
                "primary_only": (primary & ~other).sum(),
                "dino_only": (other & ~primary).sum(),
                "neither": (~primary & ~other).sum(),
            }
        )
    compare("rescored_endpoints", rows, ["generator", "method"])
    for row in rows:
        if row["method"] == "optimized_bandit":
            print(
                f"    {row['generator']} selected LinUCB: {row['primary']} primary, "
                f"{row['dino']} DINOv2, {row['both']} shared per {row['n']} endpoints. "
                f"Cells: {row['primary_cells']} primary, {row['dino_cells']} DINOv2."
            )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    endpoints = read("endpoints.csv")
    require(len(endpoints) == 4900, "Incomplete endpoint table")
    require(set(endpoints.method) == set(METHODS), "Unexpected policies")
    fits = json.loads((DATA / "oasis_calibration_maps.json").read_text(encoding="utf-8"))
    for dim in AXES:
        primary = calibrated(endpoints["raw_" + dim], fits[dim], "original_affine")
        np.testing.assert_allclose(primary, endpoints["primary_" + dim], rtol=0, atol=1e-12)
        require(endpoints["secondary_" + dim].between(1, 7).all(), "Invalid DINOv2 score")
    human_support(representative(endpoints), fits)
    logged_attempts(fits)
    rescored_endpoints(endpoints)


if __name__ == "__main__":
    main()
