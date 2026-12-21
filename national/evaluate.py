"""Generate the national score tables and an auditable ledger for the primary test."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .inference import neural
from .metrics import alerts, difference, encode, episodes, interval, reliability, save, summary
from .model import KINDS
from .pack import LEADS, LEVELS, sites
from .panel import STEPS, build, profile
from .train import SEEDS
from .trees import fixed_bucket, models

OUT = Path("results/national")
SIMPLE = ("wetness", "trend", "bucket")
REGIONS = ["Pacific", "Mountain", "Plains", "Central", "East"]
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def subgroups(panel, idx):
    dates = panel.date[idx]
    yield "all", "all", np.ones(len(idx), dtype=bool)
    for i, name in enumerate(REGIONS):
        yield "region", name, panel.region[idx] == i
    for i, name in enumerate(SEASONS):
        yield "season", name, dates.month.to_numpy() % 12 // 3 == i
    for year in range(2020, 2023):
        yield "year", year, dates.year == year
    rain = panel.future[idx, :4, 0].sum(1)
    yield "rain", "<1 mm", rain < 1
    yield "rain", ">=1 mm", rain >= 1
    yield "onset", "24 h high", panel.peak[idx]
    yield "onset", "24 h high and <1 mm", panel.peak[idx] & (rain < 1)
    yield "onset", "no prior 24 h decline", panel.trend[idx] <= 0
    yield "onset", "wetting >10 ticks", panel.trend[idx] < -0.0105
    for i, name in enumerate(["<500", "500-1000", ">=1000"]):
        yield "annual_mm", name, np.digitize(panel.aridity[idx], [500, 1000]) == i
    for site in np.unique(panel.site[idx]):
        yield "station", site, panel.site[idx] == site


def detail(panel, idx, y, scores, flags, thresholds):
    site = panel.site[idx]
    date = panel.date[idx]
    info = sites()
    slices = []
    for group, name, mask in subgroups(panel, idx):
        for key, f in flags.items():
            ref = flags["history"]
            pair = (
                difference(y[mask], f[mask], ref[mask], site[mask], date[mask])
                if group != "station" and key in ("weather", "balance")
                else {}
            )
            label = info.site[name] if group == "station" else name
            slices.append(
                dict(group=group, value=label, model=key, **summary(y[mask], f[mask]), **pair)
            )
    save(slices, OUT / "slices.csv")
    ledger = pd.DataFrame(
        {
            "site": info.site.to_numpy()[site],
            "date": date,
            "initial": panel.initial[idx, 0],
            "final": panel.observed[idx, 3, 0],
            "threshold_ticks": panel.threshold[idx, 2],
            "event": y.astype(int),
            "high_24h": panel.peak[idx],
            "gauge_mm": panel.future[idx, :4, 0].sum(1),
            "forecast_mm": panel.forecast[idx, :4, 0].sum(1),
        }
    )
    fixed = []
    for key, f in flags.items():
        ledger[key] = scores[key]
        ledger[key + "_alert"] = f.astype(int)
        if key in ("weather", "history"):
            by_region = {
                r["region"]: r["cutoff"] for r in thresholds if r["model"] == key and r["step"] == 3
            }
            online = scores[key] >= np.array([by_region[i] for i in panel.region[idx]])
            ledger[key + "_online"] = online.astype(int)
            fixed.append(dict(model=key, alert_rate=online.mean(), **summary(y, online)))
    save(fixed, OUT / "fixed.csv")
    ledger.to_csv(
        OUT / "ledger.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "mtime": 0},
    )


def issued(site, date, scores, y, cutoff=None):
    valid = np.isfinite(y)
    flag = alerts(encode(site, date), scores, date=date) if cutoff is None else scores >= cutoff
    return dict(
        opportunities=len(y),
        issued=flag.sum(),
        unverified=flag[~valid].sum(),
        **summary(y[valid], flag[valid]),
    )


def issuance(panel, rows, labels, scores, thresholds):
    keep = np.isfinite(panel.threshold[rows, 2])
    idx = rows[keep]
    stats = []
    for name, score in scores.items():
        cutoffs = {"rank": None}
        if name in ("history", "weather"):
            trained = {
                r["region"]: r["cutoff"]
                for r in thresholds
                if r["model"] == name and r["step"] == 3
            }
            cutoffs["fixed"] = np.array([trained[i] for i in panel.region[idx]])
        for policy, cutoff in cutoffs.items():
            stats.append(
                dict(
                    model=name,
                    policy=policy,
                    **issued(
                        panel.site[idx], panel.date[idx], score[keep, 2], labels[keep, 2], cutoff
                    ),
                )
            )
    save(stats, OUT / "issuance.csv")


def decisions(panel, rows, labels, scores, task, thresholds):
    metrics = []
    pairs = []
    bins = []
    for j, h in enumerate(LEADS):
        ok = np.isfinite(labels[:, j])
        idx = rows[ok]
        site = panel.site[idx]
        date = panel.date[idx]
        groups = encode(site, date)
        y = labels[ok, j]
        chosen = {k: v[ok, j] for k, v in scores.items()}
        for key, p in chosen.items():
            if key not in SIMPLE:
                bins.extend(dict(hours=h, model=key, **b) for b in reliability(y, p))
        for rate in [0.05, 0.1, 0.2]:
            flags = {k: alerts(groups, p, rate, date=date) for k, p in chosen.items()}
            for key, f in flags.items():
                meta = {"hours": h, "budget": rate, "model": key}
                ep, caught = episodes(y, f, site, date)
                stat = summary(y, f, None if key in SIMPLE else chosen[key])
                metrics.append(dict(**meta, **stat, episodes=ep, detected=caught))
                if abs(rate - 0.1) < 1e-6:
                    for ref in (
                        ["history", "wetness", "weather", "residual"]
                        if task == "decline"
                        else ["residual"]
                    ):
                        if ref == key:
                            continue
                        pairs.append(
                            dict(**meta, reference=ref, **difference(y, f, flags[ref], site, date))
                        )
            if h == 48 and task == "decline" and abs(rate - 0.1) < 1e-6:
                detail(panel, idx, y, chosen, flags, thresholds)
    save(metrics, OUT / f"{task}.csv")
    save(pairs, OUT / f"{task}_pairs.csv")
    save(bins, OUT / f"{task}_reliability.csv")


def errors(initial, observed, continuous, site):
    stats = []
    for j, h in enumerate(LEADS):
        for d, depth in enumerate(LEVELS):
            mask = np.isfinite(initial[:, d]) & np.isfinite(observed[:, j, d])
            y = observed[mask, j, d]
            base = np.abs(y - initial[mask, d])
            for name, pred in continuous.items():
                if name == "weather" and d:
                    continue
                err = pred[mask, j, d] - y
                if not np.isfinite(err).all():
                    raise ValueError("Nonfinite predictions")
                gain = base - np.abs(err)
                lo, hi = interval(gain, np.ones(len(y)), site[mask])
                stats.append(
                    {
                        "hours": h,
                        "depth": depth,
                        "model": name,
                        "days": len(y),
                        "mae": np.abs(err).mean(),
                        "rmse": np.sqrt(np.mean(err**2)),
                        "bias": err.mean(),
                        "p95": np.quantile(np.abs(err), 0.95),
                        "gain": gain.mean(),
                        "lower": lo,
                        "upper": hi,
                    }
                )
    save(stats, OUT / "continuous.csv")


def trend_baseline(initial, history):
    current = history[:, 8:13] / 4
    yesterday = np.where(
        history[:, 43 + 15 : 43 + 20] > 0, current + history[:, 28:33] / 20, current
    )
    persistence = np.repeat(initial[:, None], 6, axis=1)
    trend = np.clip(
        persistence + (current - yesterday)[:, None] * (LEADS / 24)[None, :, None], 0, 1
    )
    return trend


def run(panel):
    rows = np.where(panel.date.year >= 2020)[0]
    labels, cross = panel.events()
    times = []
    start = perf_counter()
    scores, reg, cutoffs = models(panel, labels, rows)
    times.append({"stage": "tree fit and score", "seconds": perf_counter() - start})
    save(cutoffs, OUT / "cutoffs.csv")
    initial = panel.initial[rows]
    observed = panel.observed[rows][:, STEPS]
    current = panel.history[rows, 8:13] / 4
    bucket = fixed_bucket(current, panel.forecast[rows])[:, STEPS]
    persistence = np.repeat(initial[:, None], 6, axis=1)
    trend = trend_baseline(initial, panel.history[rows])
    continuous = {"persistence": persistence, "trend": trend, "bucket": bucket, "weather": reg}
    scores.update(
        wetness=np.repeat(panel.wetness[rows, None], 6, axis=1),
        trend=np.repeat(np.nan_to_num(panel.trend[rows, None]), 6, axis=1),
        bucket=initial[:, 0, None] - bucket[..., 0],
    )
    root = {"bucket": -profile(bucket)}
    replicas = []
    for kind in KINDS:
        start = perf_counter()
        prediction = neural(panel, rows, panel.forecast[rows], kind)
        times.append({"stage": kind + " score", "seconds": perf_counter() - start})
        continuous[kind] = prediction.vwc
        scores[kind] = prediction.drop
        root[kind] = prediction.crossing
        for seed in SEEDS:
            single = neural(panel, rows, panel.forecast[rows, :4], kind, [seed])
            valid = np.isfinite(labels[rows, 2])
            y = labels[rows[valid], 2]
            prob = single.drop[valid, 2]
            idx = rows[valid]
            flag = alerts(encode(panel.site[idx], panel.date[idx]), prob)
            replicas.append(dict(model=kind, seed=seed, **summary(y, flag, prob)))
    save(replicas, OUT / "seeds.csv")
    save(times, Path("cache") / "timings.csv")
    errors(initial, observed, continuous, panel.site[rows])
    issuance(panel, rows, labels[rows], scores, cutoffs)
    decisions(panel, rows, labels[rows], scores, "decline", cutoffs)
    decisions(panel, rows, cross[rows], root, "crossing", cutoffs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    Path("cache").mkdir(exist_ok=True)
    with threadpool_limits(1):
        run(build())
        from .timing import run as audit_timing

        audit_timing(OUT)
