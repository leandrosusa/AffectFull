from __future__ import annotations
import math
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr


def _corr(fn, y, p):
    try:
        if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
            return float("nan")
        return float(fn(y, p).statistic)
    except Exception:
        return float("nan")


def concordance_correlation_coefficient(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2 + 1e-12))


def regression_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y = y[mask]
    p = p[mask]
    error = p - y
    absolute = np.abs(error)
    return {
        "n": int(len(y)),
        "pearson_r": _corr(pearsonr, y, p),
        "spearman_rho": _corr(spearmanr, y, p),
        "ccc": concordance_correlation_coefficient(y, p),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "within_0_5": float(np.mean(absolute <= 0.5)),
        "within_1_0": float(np.mean(absolute <= 1.0)),
        "rounded_accuracy": float(
            np.mean(np.rint(p).clip(1, 7) == np.rint(y).clip(1, 7))
        ),
    }


def bootstrap_interval(
    values, repetitions=5000, confidence=0.95, seed=0, statistic=np.mean
):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for i in range(repetitions):
        estimates[i] = statistic(rng.choice(x, size=len(x), replace=True))
    alpha = (1 - confidence) / 2
    return float(np.quantile(estimates, alpha)), float(
        np.quantile(estimates, 1 - alpha)
    )


def macro_hit(frame: pd.DataFrame):
    return float(frame.groupby("cell_id").accepted.mean().mean())


def accepted_occupancy(frame, total_cells):
    return float(frame.loc[frame.accepted == 1, "cell_id"].nunique() / total_cells)


def quadrant(valence, arousal):
    v = "negative" if valence < 4 else "positive" if valence > 4 else "neutral"
    a = "low" if arousal < 4 else "high" if arousal > 4 else "mid"
    return f"{v}_{a}"
