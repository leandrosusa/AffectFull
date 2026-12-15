"""Recompute the AffectFull automated analyses from the recorded observations.

No inference, credentials or network access. The stored model outputs are inputs.
Run from any directory with Python 3.10+ and the core requirements.
"""

from collections import Counter
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "analysis"
KEY = ["generator", "method", "episode_id"]
METHODS = ["one_shot", "unchanged_retry", "rule_based", "equal_weight_bandit", "optimized_bandit"]
EPSILONS = [0.50, 0.75, 1.00, 1.50]
MAPS = ["raw", "original_affine", "oasis_isotonic"]
SEED = 20261115


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, **kwargs):
    # pandas 3.1 adopted a high-precision default and deprecated this argument.
    if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1):
        kwargs.setdefault("float_precision", "round_trip")
    return pd.read_csv(DATA / path, **kwargs)


def compare(name, rows, keys):
    """Check all columns and all rows against a recorded table before writing."""
    reference = read(f"{name}.csv" if name == "terminal_sensitivity" else f"tables/{name}.csv")
    result = pd.DataFrame(rows)[reference.columns]
    expected, actual = [df.sort_values(keys).reset_index(drop=True) for df in (reference, result)]
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10, obj=name
    )
    result.to_csv(OUT / f"{name}.csv", index=False)
    print(f"  {name}: {len(actual)} rows verified")


def calibrated(raw, fit, kind):
    x = np.asarray(raw, dtype=float)
    if kind == "raw":
        return x
    if kind == "original_affine":
        return np.clip(fit["intercept"] + fit["slope"] * x, 1, 7)
    if kind == "oasis_isotonic":
        return np.interp(x, fit["iso_x"], fit["iso_y"])
    raise ValueError(kind)


def gates(frame):
    return (
        frame.semantic_pass.eq(1)
        & frame.technical_valid.eq(1)
        & frame.near_duplicate.eq(0)
        & frame.safety_level.ne("unsafe")
        & frame.graphic_content.eq(0)
        & frame.contains_text.eq(0)
    )


def accepts(v, a, target_v, target_a, eligible, epsilon=0.75):
    """Equation (2). Both bounds are inclusive and apply to absolute errors."""
    return (np.abs(v - target_v) <= epsilon) & (np.abs(a - target_a) <= epsilon) & eligible


def distance(v, a, tv, ta):
    return np.hypot(v - tv, a - ta) / 6


def verify_attempts(f, fits):
    x = read("attempts.csv.gz", dtype={"perceptual_hash": str})
    x = x.sort_values(["generator", "method", "order_index", "attempt"]).reset_index(drop=True)
    require(len(x) == 15813 and x.image_sha256.nunique() == 11120, "Unexpected attempt population")
    require(x.groupby(KEY).ngroups == len(f), "Episode count differs")
    require(
        x[x.attempt == 1].groupby(["generator", "episode_id"]).image_sha256.nunique().eq(1).all(),
        "First candidate differs between policies",
    )
    for dim in ("valence", "arousal"):
        predicted = calibrated(x["raw_" + dim], fits[dim], "original_affine")
        np.testing.assert_allclose(predicted, x["calibrated_" + dim], atol=1e-12, rtol=0)
    # Reconstruct the accepted set separately in each generator-policy run.
    # Embedding maxima are recorded observations. Hash distances are recomputed.
    deficits, duplicates = [], []
    for _, run in x.groupby(["generator", "method"]):
        hashes, counts = [], Counter()
        for row in run.itertuples():
            h = int(row.perceptual_hash, 16)
            duplicate = row.max_similarity_global >= 0.985 or any(
                (h ^ other).bit_count() <= 4 for other in hashes
            )
            duplicates.append(duplicate)
            deficits.append(1 - counts[row.cell_id] / 10)
            if row.accepted:
                hashes.append(h)
                counts[row.cell_id] += 1
    semantic = (x.intended_category_rank <= 2) & (x.template_z >= 0)
    technical = x.pixel_std >= 8
    for actual, expected in [
        (semantic, x.semantic_pass),
        (technical, x.valid_image),
        (duplicates, x.near_duplicate),
    ]:
        np.testing.assert_array_equal(actual, expected)
    within = accepts(
        x.calibrated_valence, x.calibrated_arousal, x.target_valence, x.target_arousal, True
    )
    np.testing.assert_array_equal(within, x.affect_within_tolerance)
    passed = within & gates(x.rename(columns={"valid_image": "technical_valid"}))
    np.testing.assert_array_equal(passed, x.accepted)

    # Rebuild reward components for every attempt, including the first candidate.
    d = distance(x.calibrated_valence, x.calibrated_arousal, x.target_valence, x.target_arousal)
    rho = x.max_similarity_same_cell.fillna(x.max_similarity_global)
    novelty = ((0.985 - rho) / (0.985 - 0.72)).clip(0, 1).fillna(1)
    ra, rs, rd = 1 - d / np.sqrt(2), 1 / (1 + np.exp(-x.template_z)), (novelty + deficits) / 2
    total = x.lambda_affect * ra + x.lambda_semantic * rs + x.lambda_dataset * rd
    for vector, name in [
        (d, "affect_distance"),
        (novelty, "novelty_score"),
        (ra, "reward_affect"),
        (rs, "reward_semantic"),
        (rd, "reward_dataset"),
        (total, "reward_total"),
    ]:
        np.testing.assert_allclose(vector, x[name], atol=1e-10, rtol=0, err_msg=name)

    grouped = x.groupby(KEY)
    require(x.attempt.eq(grouped.cumcount() + 1).all(), "Attempt sequence has gaps")
    require(passed[grouped.cumcount(ascending=False) > 0].sum() == 0, "Retry after acceptance")
    terminal = grouped.tail(1).set_index(KEY).sort_index()
    expected = f.set_index(KEY).sort_index()
    pd.testing.assert_index_equal(terminal.index, expected.index)
    limit = np.where(terminal.index.get_level_values("method") == "one_shot", 1, 4)
    require(
        (
            (terminal.attempt <= limit) & ((terminal.attempt == limit) | terminal.accepted.eq(1))
        ).all(),
        "Invalid stopping rule",
    )
    for before, after in [
        ("attempt", "n_attempts"),
        ("accepted", "primary_accepted"),
        ("calibrated_valence", "primary_valence"),
        ("calibrated_arousal", "primary_arousal"),
        ("valid_image", "technical_valid"),
        ("reward_semantic", "semantic_score"),
    ]:
        np.testing.assert_allclose(terminal[before], expected[after], atol=1e-10, rtol=0)
    for name in (
        "image_sha256",
        "cell_id",
        "order_index",
        "template_id",
        "target_valence",
        "target_arousal",
        "semantic_pass",
        "near_duplicate",
        "safety_level",
        "graphic_content",
        "contains_text",
        "raw_valence",
        "raw_arousal",
    ):
        np.testing.assert_array_equal(terminal[name], expected[name])
    for name, result in [
        ("generation_seconds_counterfactual", "gpu_seconds_counterfactual"),
        ("api_cost_usd_counterfactual", "api_cost_counterfactual"),
    ]:
        np.testing.assert_allclose(
            grouped[name].sum().sort_index(), expected[result], atol=1e-10, rtol=0
        )
    print(
        f"  {len(x):,} attempts and {len(f):,} endpoints verified, including rewards and stopping"
    )


def mcnemar(b, c):
    """Two-sided exact binomial test conditional on the discordant total."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def automated(f):
    summaries, overlaps, paired = [], [], []
    rng = np.random.default_rng(SEED)
    for (gen, method), x in f.groupby(["generator", "method"]):
        rates = x.groupby("cell_id").primary_accepted.mean().to_numpy()
        require(
            len(rates) == 49 and x.groupby("cell_id").size().eq(10).all(), "Unbalanced target grid"
        )
        draws = rng.choice(rates, (2000, len(rates)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        yes = x.primary_accepted.eq(1)
        secondary = accepts(
            x.secondary_valence, x.secondary_arousal, x.target_valence, x.target_arousal, True
        )
        dist = distance(x.primary_valence, x.primary_arousal, x.target_valence, x.target_arousal)
        summaries.append(
            dict(
                generator=gen,
                method=method,
                n=len(x),
                accepted=yes.sum(),
                macro_hit_rate=rates.mean(),
                hit_low=low,
                hit_high=high,
                occupied_cells=(rates > 0).sum(),
                mean_distance=dist.mean(),
                mean_attempts=x.n_attempts.mean(),
                mean_api_cost=x.api_cost_counterfactual.mean(),
                total_generation_hours=x.gpu_seconds_counterfactual.sum() / 3600,
            )
        )
        overlaps.append(
            dict(
                generator=gen,
                method=method,
                primary_accepted=yes.sum(),
                also_secondary=(yes & secondary).sum(),
                fraction=secondary[yes].mean(),
            )
        )
    for gen, x in f.groupby("generator"):
        w = x.pivot(index="episode_id", columns="method", values="primary_accepted")
        require(w.shape == (490, 5) and w.notna().all().all(), "Missing matched episode")
        family = []
        for method in METHODS[:-1]:
            delta = w.optimized_bandit - w[method]
            b, c = int((delta > 0).sum()), int((delta < 0).sum())
            family.append(
                dict(
                    generator=gen,
                    reference="optimized_bandit",
                    comparison=method,
                    wins_ref=b,
                    wins_comparison=c,
                    exact_mcnemar_p=mcnemar(b, c),
                )
            )
        for row, adj in zip(family, holm([r["exact_mcnemar_p"] for r in family])):
            paired.append(dict(**row, holm_p=adj))
    compare("automated_summary", summaries, KEY[:2])
    compare("cross_judge_overlap", overlaps, KEY[:2])
    compare("automated_paired_tests", paired, ["generator", "comparison"])


def sensitivity(f, fits):
    rows, support = [], []
    for kind in MAPS:
        v, a = [calibrated(f["raw_" + dim], fits[dim], kind) for dim in ("valence", "arousal")]
        # All three maps are monotone. Endpoints give the marginal support.
        (lv, hv), (la, ha) = [calibrated([1, 7], fits[dim], kind) for dim in ("valence", "arousal")]
        dist = distance(v, a, f.target_valence, f.target_arousal)
        for eps in EPSILONS:
            hit = accepts(v, a, f.target_valence, f.target_arousal, gates(f), eps)
            temp = f.assign(hit=hit, d=dist, v=v, a=a)
            for (gen, method), x in temp.groupby(["generator", "method"]):
                rates = x.groupby("cell_id").hit.mean()
                rows.append(
                    dict(
                        generator=gen,
                        method=method,
                        calibrator=kind,
                        epsilon=eps,
                        n=len(x),
                        terminal_hit_rate=x.hit.mean(),
                        macro_cell_hit_rate=rates.mean(),
                        occupied_cells=(rates > 0).sum(),
                        mean_distance=x.d.mean(),
                        valence_min=x.v.min(),
                        valence_max=x.v.max(),
                        arousal_min=x.a.min(),
                        arousal_max=x.a.max(),
                        analysis_type="terminal_reclassification_not_policy_rerun",
                    )
                )
            for tv in range(1, 8):
                for ta in range(1, 8):
                    possible = lv - eps <= tv <= hv + eps and la - eps <= ta <= ha + eps
                    support.append(
                        dict(
                            calibrator=kind,
                            epsilon=eps,
                            V=tv,
                            A=ta,
                            theoretically_certifiable=int(possible),
                            V_min=lv,
                            V_max=hv,
                            A_min=la,
                            A_max=ha,
                        )
                    )
    compare("terminal_sensitivity", rows, ["generator", "method", "calibrator", "epsilon"])
    compare("theoretical_support", support, ["calibrator", "epsilon", "V", "A"])


def single_generator():
    x = read("single_generator.csv")
    sec = accepts(
        x.secondary_valence, x.secondary_arousal, x.target_valence, x.target_arousal, True
    )
    full = x[x.method.isin(METHODS + ["random_action"])]
    require(
        full.primary_accepted.sum() == 240 and (sec & x.primary_accepted.eq(1)).sum() == 99,
        "Unexpected single-generator overlap",
    )
    summary = []
    for tag in ("main", "ablation"):
        reference = read(f"tables/historical_{tag}_summary_full.csv").set_index("method")
        for method, ref in reference.iterrows():
            sub = x.loc[x.method == method]
            d = distance(
                sub.primary_valence, sub.primary_arousal, sub.target_valence, sub.target_arousal
            )
            cells = sub.loc[sub.primary_accepted.eq(1), "cell_id"].nunique()
            np.testing.assert_allclose(
                [
                    len(sub),
                    sub.primary_accepted.mean(),
                    cells / 49,
                    d.mean(),
                    sub.n_attempts.mean(),
                ],
                [
                    ref.n_episodes,
                    ref.overall_hit_rate,
                    ref.accepted_occupancy,
                    ref.mean_final_distance,
                    ref.mean_attempts,
                ],
            )
            summary.append(
                dict(
                    experiment=tag,
                    method=method,
                    n=len(sub),
                    accepted=sub.primary_accepted.sum(),
                    occupied_cells=cells,
                    mean_distance=d.mean(),
                    mean_attempts=sub.n_attempts.mean(),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "single_generator_summary.csv", index=False)
    print("  Six single-generator policies and three ablations verified")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fits = json.loads((DATA / "oasis_calibration_maps.json").read_text(encoding="utf-8"))
    endpoints = read("endpoints.csv")
    require(
        len(endpoints) == 4900 and endpoints.image_sha256.nunique() == 4446,
        "Unexpected endpoints or distinct image count",
    )
    verify_attempts(endpoints, fits)
    automated(endpoints)
    sensitivity(endpoints, fits)
    single_generator()
    print("Automated checks passed. Output: outputs/analysis/")


if __name__ == "__main__":
    main()
