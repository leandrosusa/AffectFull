"""Recompute the aggregate human-study statistics and check the published tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DIMENSIONS = ("valence", "arousal")
GENERATORS = ("sdxl", "zimage_replication")
TOLERANCES = (0.50, 0.75, 1.00, 1.50)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(name):
    directory = DATA if name == "calibration_metrics" else DATA / "tables"
    return pd.read_csv(directory / f"{name}.csv")


def compare(name, rows, keys):
    """Match by identifiers before checking every recomputed numeric column."""
    actual = pd.DataFrame(rows).set_index(keys).sort_index()
    expected = table(name).set_index(keys).sort_index()
    check(actual.index.is_unique and expected.index.is_unique, f"Duplicate row keys in {name}")
    check(actual.index.equals(expected.index), f"Unexpected row keys in {name}")
    for col in actual:
        np.testing.assert_allclose(
            actual[col], expected[col], rtol=0, atol=1e-9, err_msg=f"{name}.{col}"
        )
    print(f"  {name}.csv: {len(actual)} rows verified")


def error(frame, prefix):
    return np.column_stack([frame[f"{prefix}_{d}"] - frame[f"target_{d}"] for d in DIMENSIONS])


def hits(frame, prefix, eps):
    return (np.abs(error(frame, prefix)) <= eps).all(axis=1)


def interval_alpha(frame, dim):
    """Recover interval alpha from counts, means and unbiased SDs per image."""
    n = frame[f"n_{dim}"].to_numpy()
    means = frame[f"human_{dim}"].to_numpy()
    variances = frame[f"sd_{dim}"].to_numpy() ** 2
    check((n >= 2).all(), "Each image needs at least two ratings")
    total_ss = ((n - 1) * variances + n * (means - np.average(means, weights=n)) ** 2).sum()
    observed = 2 * np.average(variances, weights=n)
    expected = 2 * total_ss / (n.sum() - 1)
    return 1 - observed / expected


def increasing_fit(x, y, queries):
    """Least-squares isotonic calibration using pooled adjacent violators.

    Combine tied scores before pooling. Interpolate between observed scores and
    extend the fitted endpoint values beyond the training domain.
    """
    knots, inverse, n = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=y)
    blocks = []
    for count, total in zip(n, sums):
        blocks.append((total, count, 1))
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[0] / a[1] <= b[0] / b[1]:
                break
            blocks[-2:] = [tuple(i + j for i, j in zip(a, b))]
    fitted = np.concatenate([np.full(width, total / count) for total, count, width in blocks])
    return np.interp(queries, knots, fitted)


def metrics(y, pred):
    e = pred - y
    cov = np.mean((y - y.mean()) * (pred - pred.mean()))
    denominator = pred.var() + y.var() + (pred.mean() - y.mean()) ** 2
    ranks = pd.DataFrame({"reference": y, "estimate": pred}).rank()
    return dict(
        n=len(y),
        mae=abs(e).mean(),
        rmse=np.sqrt(np.mean(e**2)),
        bias=e.mean(),
        pearson=np.corrcoef(y, pred)[0, 1],
        spearman=ranks.corr().iloc[0, 1],
        ccc=2 * cov / denominator,
    )


def calibration(frame):
    maps = json.loads((DATA / "oasis_calibration_maps.json").read_text(encoding="utf-8"))
    train = frame[
        (frame.human_split == "development") & (frame.sample_component == "representative")
    ]
    test = frame[frame.human_split == "test"]
    check(len(train) == 112 and len(test) == 119, "Unexpected calibration partitions")
    check(
        frame.groupby("template_id").human_split.nunique().eq(1).all(),
        "Template overlap between development and test sets",
    )
    rows = []
    for dim in DIMENSIONS:
        x = train["raw_" + dim].to_numpy()
        y = train["human_" + dim].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        for (g, component), part in test.groupby(["generator", "sample_component"]):
            raw = part["raw_" + dim].to_numpy()
            oasis = maps[dim]
            affine = np.clip(oasis["intercept"] + oasis["slope"] * raw, 1, 7)
            np.testing.assert_allclose(affine, part["primary_" + dim], rtol=0, atol=1e-9)
            predictions = {
                "raw": raw,
                "original_OASIS_affine": affine,
                "DINOv2": part["secondary_" + dim].to_numpy(),
                "OASIS_isotonic": np.interp(raw, oasis["iso_x"], oasis["iso_y"]),
                "synthetic_affine": np.clip(intercept + slope * raw, 1, 7),
                "synthetic_isotonic": increasing_fit(x, y, raw),
            }
            for label, pred in predictions.items():
                rows.append(
                    dict(
                        generator=g,
                        sample_component=component,
                        evaluator=label,
                        dimension=dim,
                        split="human_test",
                        n_training_images=len(train),
                        **metrics(part["human_" + dim].to_numpy(), pred),
                    )
                )
    compare(
        "calibration_metrics",
        rows,
        ["generator", "sample_component", "evaluator", "dimension", "split"],
    )


def human_tables(frame):
    alpha, operational, affect = [], [], []
    for (gen, component), part in frame.groupby(["generator", "sample_component"]):
        keys = dict(generator=gen, sample_component=component)
        for d in DIMENSIONS:
            alpha.append(dict(**keys, dimension=d, interval_alpha=interval_alpha(part, d)))
        # The recorded full decision stays fixed. Only the human tolerance varies
        # for the operational comparison. The affect-only comparison varies both.
        accepted = part.primary_accepted.to_numpy() == 1
        for eps in TOLERANCES:
            human = hits(part, "human", eps)
            judge = hits(part, "primary", eps)
            for hit, state in [(human, "near"), (~human, "far")]:
                for mask, label in [(accepted, "accept"), (~accepted, "reject")]:
                    operational.append(
                        dict(
                            **keys,
                            epsilon=eps,
                            category=f"human_{state}_auto_{label}",
                            n=(hit & mask).sum(),
                            total_images=len(part),
                        )
                    )
            affect.append(
                dict(
                    **keys,
                    epsilon=eps,
                    n=len(part),
                    human_near_fraction=human.mean(),
                    false_reject_count=(human & ~judge).sum(),
                    false_accept_count=(~human & judge).sum(),
                    agree_fraction=(human == judge).mean(),
                )
            )
    compare("reliability_points", alpha, ["generator", "sample_component", "dimension"])
    compare(
        "human_operational_decisions",
        operational,
        ["generator", "sample_component", "epsilon", "category"],
    )
    compare("human_affect_disagreement", affect, ["generator", "sample_component", "epsilon"])


def study_summary(frame):
    rep = frame[frame.sample_component == "representative"].copy()
    check(len(rep) == 196 and rep.pair_id.nunique() == 98, "Expected 98 pairs")
    check(rep.groupby("pair_id").generator.nunique().eq(2).all(), "Unmatched pairs")
    check(
        rep.groupby("pair_id")[["cell_id", "method", "episode_id"]].nunique().eq(1).all().all(),
        "Inconsistent pair assignments",
    )
    rep["hit"] = hits(rep, "human", 0.75)
    rep["distance"] = np.linalg.norm(error(rep, "human"), axis=1) / 6
    boundary = rep[["target_valence", "target_arousal"]].isin([1, 7]).any(axis=1)
    check(boundary.sum() == 96 and not rep.loc[boundary, "hit"].any(), "Boundary check failed")
    print("Representative images at tolerance 0.75")
    for g in GENERATORS:
        part = rep[rep.generator == g]
        check(
            part.cell_id.nunique() == 49 and part.groupby("cell_id").size().eq(2).all(),
            f"{g}: expected two images per cell",
        )
        print(
            f"  {g}: {part.hit.sum()}/{len(part)} hits, "
            f"{part.loc[part.hit, 'cell_id'].nunique()} occupied cells, "
            f"mean distance {part.distance.mean():.6f}"
        )
    pairs = rep.pivot(index="pair_id", columns="generator", values=["distance", "hit"])
    delta = {
        key: (
            pairs[key][GENERATORS[0]].astype(float) - pairs[key][GENERATORS[1]].astype(float)
        ).mean()
        for key in ["distance", "hit"]
    }
    paired = table("paired_generators")
    check(len(paired) == 1 and paired.iloc[0].matched_pairs == len(pairs), "Pair count mismatch")
    np.testing.assert_allclose(
        [delta["distance"], delta["hit"]],
        [paired.iloc[0].distance_difference, paired.iloc[0].hit_rate_difference],
        rtol=0,
        atol=1e-9,
    )
    print(f"  SDXL minus Z-Image: distance {delta['distance']:+.6f}, hit rate {delta['hit']:+.6f}")
    print("Containment of supplied marginal intervals across all 300 images")
    for eps, expected in zip(TOLERANCES[1:], [0, 4, 47]):
        inside = np.ones(len(frame), dtype=bool)
        outside = np.zeros(len(frame), dtype=bool)
        for d in DIMENSIONS:
            target = frame["target_" + d].to_numpy()
            low = frame[d + "_ci_low"].to_numpy()
            high = frame[d + "_ci_high"].to_numpy()
            inside &= (low >= target - eps) & (high <= target + eps)
            outside |= (high < target - eps) | (low > target + eps)
        check(inside.sum() == expected, "Unexpected containment count")
        if eps == 0.75:
            check(outside.sum() == 220, "Unexpected exclusion count")
        print(
            f"  epsilon {eps:.2f}: {inside.sum()} contained, {outside.sum()} disjoint, "
            f"{(~(inside | outside)).sum()} uncertain"
        )


def main():
    frame = table("image_consensus")
    check(
        len(frame) == frame.blind_id.nunique() == frame.image_sha256.nunique() == 300,
        "Expected 300 distinct images",
    )
    check(
        frame[["n_complete_pairs", "n_valence", "n_arousal"]].eq(20).all().all(),
        "Expected 20 complete ratings per image",
    )
    study_summary(frame)
    print("Recomputed tables")
    human_tables(frame)
    calibration(frame)
    print("Aggregate checks passed. Participant-level resampling was not performed.")


if __name__ == "__main__":
    main()
