"""Paired, fixed-budget verification on one common set of station days."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import CUTOFF, END

SEED = 42
N_DAYS = (pd.Timestamp(END) - CUTOFF).days


def quota(n):
    return (n + 5) // 10


def select(scores, sites):
    # Callers sort dates first. Stable ranks therefore break ties by earlier date.
    grouped = scores.groupby(sites)
    return grouped.rank(ascending=False, method="first") <= quota(grouped.transform("size"))


def online(scores):
    cutoff = scores.shift(1).rolling(90, min_periods=90).quantile(0.9)
    return scores.gt(cutoff)


def blocks(*, draws=5000, length=14):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(N_DAYS, size=(draws, -(-N_DAYS // length)))
    sample = (starts[:, :, None] + np.arange(length)) % N_DAYS
    sample = sample.reshape(draws, -1)[:, :N_DAYS]
    return np.stack([np.bincount(row, minlength=N_DAYS) for row in sample])


def ratio(x, n):
    return x / n if n else np.nan


def summarize(frame, alerts, score):
    events = frame.event
    hits = events & alerts
    onset = events & (frame.drop1 <= 0)
    flat = events & frame.drop1.eq(0)
    wetter = events & frame.drop1.lt(0)
    percentiles = score.groupby(frame.site).rank(pct=True)
    positive = frame[events]
    new_run = (positive.site != positive.site.shift()) | (positive.date.diff().dt.days != 1)
    runs = alerts.loc[positive.index].groupby(new_run.cumsum()).max()
    return {
        "days": len(frame),
        "events": events.sum(),
        "alerts": alerts.sum(),
        "hits": hits.sum(),
        "recall": ratio(hits.sum(), events.sum()),
        "precision": ratio(hits.sum(), alerts.sum()),
        "ap": average_precision_score(events, percentiles) if events.sum() else np.nan,
        "flat_or_wetter_events": onset.sum(),
        "flat_or_wetter_hits": (onset & alerts).sum(),
        "flat_events": flat.sum(),
        "flat_hits": (flat & alerts).sum(),
        "wetter_events": wetter.sum(),
        "wetter_hits": (wetter & alerts).sum(),
        "episodes": len(runs),
        "episodes_hit": runs.sum(),
    }


def compare(frame, decisions, pairs):
    weights = blocks()
    calendar = (frame.date - CUTOFF).dt.days
    counts = pd.DataFrame({"events": frame.event.astype(int)})
    for name, alerts in decisions.items():
        counts[name] = (frame.event & alerts).astype(int)
    daily = counts.groupby(calendar).sum().reindex(range(N_DAYS), fill_value=0)
    sampled = pd.DataFrame(weights @ daily.to_numpy(), columns=daily.columns)
    sampled = sampled[sampled.events > 0]
    total = counts.events.sum()
    if not total:
        raise ValueError("No events on the common test dates")
    rows = []
    for name in decisions:
        skill = sampled[name] / sampled.events
        low, high = skill.quantile([0.025, 0.975])
        rows.append(
            {
                "model": name,
                "reference": "absolute",
                "estimate": counts[name].sum() / total,
                "low": low,
                "high": high,
            }
        )
    for name, ref in pairs:
        gain = counts[name] - counts[ref]
        delta = (sampled[name] - sampled[ref]) / sampled.events
        low, high = delta.quantile([0.025, 0.975])
        rows.append(
            {
                "model": name,
                "reference": ref,
                "estimate": gain.sum() / total,
                "low": low,
                "high": high,
                "gained": (gain > 0).sum(),
                "lost": (gain < 0).sum(),
            }
        )
    return pd.DataFrame(rows)


def report(frame, scores, pairs, directory):
    if not scores.index.equals(frame.index) or not np.isfinite(scores).all().all():
        raise ValueError("Each forecast must have one finite score per row")
    if not frame.index.equals(frame.sort_values(["site", "date"]).index):
        raise ValueError("Sort by site and date before ranking")
    directory.mkdir(parents=True, exist_ok=True)
    decisions = scores.apply(lambda s: select(s, frame.site))
    rows = []
    for site, sub in [("all", frame), *frame.groupby("site")]:
        for name in scores:
            metrics = summarize(sub, decisions.loc[sub.index, name], scores.loc[sub.index, name])
            rows.append(dict(site=site, model=name, **metrics))
    table = pd.DataFrame(rows)
    intervals = compare(frame, decisions, pairs)
    ledger = (
        frame[["site", "date", "vwc", "drop1", "decline", "q90", "event"]]
        .join(scores.add_suffix("_score"))
        .join(decisions.astype(int).add_suffix("_alert"))
    )
    for name, df in [("metrics", table), ("recall", intervals), ("decisions", ledger)]:
        df.to_csv(directory / f"{name}.csv", index=False, float_format="%.9g")
    print(directory)
    print(
        table[table.site == "all"][
            ["model", "days", "events", "alerts", "hits", "recall", "precision", "ap"]
        ].to_string(index=False)
    )
    return decisions
