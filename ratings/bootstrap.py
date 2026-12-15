"""Paired rater and target-cell bootstrap for a separately supplied ratings file."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "tables" / "image_consensus.csv"
METADATA = [
    "blind_id",
    "generator",
    "sample_component",
    "pair_id",
    "cell_id",
    "target_valence",
    "target_arousal",
]
RATINGS = ["rater_id", "blind_id", "valence", "arousal"]
GENERATORS = ("sdxl", "zimage_replication")
BOOTSTRAP_SEED = 20261115 + 103


def paired_bootstrap(ratings, manifest, draws=1000, seed=BOOTSTRAP_SEED):
    """Estimate SDXL minus Z-Image using complete rating pairs from eligible observers."""
    if draws < 2:
        raise ValueError("At least two bootstrap draws are required")
    if manifest.blind_id.duplicated().any() or manifest.blind_id.isna().any():
        raise ValueError("Manifest image keys must be unique and present")
    if not ratings.blind_id.isin(manifest.blind_id).all():
        raise ValueError("Unknown image key in ratings")
    if ratings[RATINGS].isna().any().any() or ratings.duplicated(["rater_id", "blind_id"]).any():
        raise ValueError("Expected one complete row per observed rater-image pair")
    scores = ratings[["valence", "arousal"]].to_numpy(dtype=float)
    if not ((scores >= 1) & (scores <= 7) & (scores == np.floor(scores))).all():
        raise ValueError("Ratings must be integers from 1 to 7")
    rep = manifest.loc[manifest.sample_component == "representative", METADATA].reset_index(
        drop=True
    )
    if rep.empty or rep.isna().any().any() or set(rep.generator) != set(GENERATORS):
        raise ValueError("Expected matched representative images from SDXL and Z-Image")
    grouped = rep.groupby("pair_id")
    if (
        not grouped.size().eq(2).all()
        or not grouped.generator.nunique().eq(2).all()
        or not grouped[["cell_id", "target_valence", "target_arousal"]].nunique().eq(1).all().all()
    ):
        raise ValueError("Each pair must match two generators at the same target")
    targets = rep[["target_valence", "target_arousal"]].to_numpy(float)
    if not ((targets >= 1) & (targets <= 7)).all():
        raise ValueError("Invalid target")
    index = rep.reset_index().pivot(index="pair_id", columns="generator", values="index")
    left, right = (index[g].to_numpy() for g in GENERATORS)
    cells = rep.loc[left, "cell_id"].to_numpy()
    names, counts = np.unique(cells, return_counts=True)
    if len(set(counts)) != 1:
        raise ValueError("Expected a balanced number of matched pairs per target cell")
    clusters = np.stack([np.flatnonzero(cells == c) for c in names])

    # Pivot before filtering images to preserve the entire eligible participant pool.
    matrices = [
        ratings.pivot(index="blind_id", columns="rater_id", values=d)
        .reindex(rep.blind_id)
        .to_numpy(float)
        for d in ("valence", "arousal")
    ]
    observed = np.isfinite(matrices[0]).astype(float)
    values = np.nan_to_num(np.stack(matrices))
    if (observed.sum(axis=1) < 2).any():
        raise ValueError("Every representative image needs at least two observations")
    n = observed.shape[1]

    def contrasts(weights):
        denominator = observed @ weights
        sums = (values @ weights).T
        means = np.divide(
            sums,
            denominator[:, None],
            out=np.full_like(sums, np.nan),
            where=denominator[:, None] > 0,
        )
        errors = means - targets
        distance = np.hypot(errors[:, 0] / 6, errors[:, 1] / 6)
        hit = (np.abs(errors) <= 0.75).all(axis=1).astype(float)
        return np.column_stack((distance[left] - distance[right], hit[left] - hit[right]))

    point = contrasts(np.ones(n)).mean(axis=0)
    rng = np.random.default_rng(seed)
    estimates = np.empty((draws, 2))
    for draw in range(draws):
        weights = rng.multinomial(n, np.repeat(1 / n, n))
        deltas = contrasts(weights)
        sample = rng.choice(len(names), len(names), replace=True)
        sampled = deltas[clusters[sample]]
        count = np.isfinite(sampled).sum(axis=1)
        means = np.divide(
            np.nansum(sampled, axis=1), count, out=np.full(count.shape, np.nan), where=count > 0
        )
        if not np.isfinite(means).any(axis=0).all():
            raise ValueError("Sparse ratings left a replicate empty")
        estimates[draw] = np.nanmean(means, axis=0)
    low, high = np.quantile(estimates, [0.025, 0.975], axis=0)
    return dict(
        comparison="sdxl minus zimage_replication",
        matched_pairs=len(index),
        draws=draws,
        seed=seed,
        distance_difference=float(point[0]),
        distance_ci_low=float(low[0]),
        distance_ci_high=float(high[0]),
        hit_rate_difference=float(point[1]),
        hit_ci_low=float(low[1]),
        hit_ci_high=float(high[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path, help="Local CSV of eligible, de-identified ratings")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    ratings = pd.read_csv(args.ratings, usecols=RATINGS, dtype={"blind_id": str, "rater_id": str})
    manifest = pd.read_csv(args.manifest, usecols=METADATA, dtype={"blind_id": str})
    print(json.dumps(paired_bootstrap(ratings, manifest, args.draws, args.seed), indent=2))


if __name__ == "__main__":
    main()
