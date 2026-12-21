"""Paired decisions on exactly the same station dates."""

import itertools

import numpy as np
import pandas as pd

from .panel import SEED


def alerts(keys, scores, rate=0.1, *, date=None):
    """Sort in descending score order within each group. Input rows follow time."""
    if not np.isfinite(scores).all() or not 0 <= rate <= 1:
        raise ValueError("Supply finite scores and a valid warning fraction")
    order = np.lexsort((np.arange(len(scores)) if date is None else date.asi8, -scores, keys))
    _, counts = np.unique(keys, return_counts=True)
    starts = np.cumsum(counts) - counts
    rank = np.arange(len(order)) - np.repeat(starts, counts)
    n = np.floor(rate * counts + 0.5).astype(int)
    flag = np.empty(len(order), dtype=bool)
    flag[order] = rank < np.repeat(n, counts)
    return flag


def summary(y, flag, prob=None):
    hits = int(y[flag].sum())
    n_pos = int(y.sum())
    n_warn = int(flag.sum())
    return {
        "days": len(y),
        "events": n_pos,
        "warnings": n_warn,
        "hits": hits,
        "recall": hits / n_pos if n_pos else np.nan,
        "precision": hits / n_warn if n_warn else np.nan,
        "brier": np.mean((y - prob) ** 2) if prob is not None and len(y) else np.nan,
    }


def interval(numerator, denominator, group, *, count=False):
    """Keep all paired alerts fixed when resampling whole clusters."""
    _, idx = np.unique(group, return_inverse=True)
    num = np.bincount(idx, weights=numerator)
    den = np.bincount(idx, weights=denominator)
    if len(den) < 2 or den.sum() == 0:
        return (np.nan, np.nan, 0) if count else (np.nan, np.nan)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(den), size=(3000, len(den)))
    total = den[draws].sum(1)
    sample = num[draws].sum(1)[total > 0] / total[total > 0]
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return (lo, hi, len(sample)) if count else (lo, hi)


def difference(y, first, second, sites, dates):
    paired = y * (first.astype(int) - second.astype(int))
    low, high, n = interval(paired, y, sites, count=True)
    left, right, m = interval(paired, y, dates.to_period("M").asi8, count=True)
    return {
        "gained": (paired > 0).sum(),
        "lost": (paired < 0).sum(),
        "delta": paired.sum() / y.sum() if y.sum() else np.nan,
        "lower": low,
        "upper": high,
        "month_lower": left,
        "month_upper": right,
        "station_draws": n,
        "month_draws": m,
    }


def reliability(y, prob):
    bins = np.array([0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001])
    for lo, hi in itertools.pairwise(bins):
        mask = (prob >= lo) & (prob < hi)
        if mask.sum():
            yield {
                "left": lo,
                "days": mask.sum(),
                "events": y[mask].sum(),
                "predicted": prob[mask].mean(),
                "observed": y[mask].mean(),
            }


def encode(site, date):
    return site * 10000 + date.year.to_numpy()


def episodes(y, flag, site, date):
    """Consecutive positive starts at the same station form an episode."""
    positive = np.flatnonzero(y)
    if not len(positive):
        return 0, 0
    dates = date.to_numpy(dtype="datetime64[D]")[positive]
    starts = np.flatnonzero(
        np.r_[True, (np.diff(site[positive]) != 0) | (np.diff(dates) != np.timedelta64(1, "D"))]
    )
    return len(starts), np.logical_or.reduceat(flag[positive], starts).sum()


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8g")
