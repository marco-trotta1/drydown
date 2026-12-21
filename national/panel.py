"""Construct causal predictors, masks and cross-region time splits."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pack import CLOCK, DATA, LEADS, REFERENCE, SEASON, sites, threshold

STEPS = LEADS // 12 - 1
DEPTH_MM = np.array([75, 75, 150, 450, 250], dtype="f4")
WEIGHTS = np.array([0.25, 0.25, 0.5], dtype="f4")
SEED = 8325


def profile(vwc):
    return (vwc[..., :3] * WEIGHTS).sum(axis=-1)


def reference(vwc, weather):
    """Use starts at noon and require endpoints before the reference period ends."""
    n = len(vwc)
    decline = np.full((n, 4, len(LEADS)), np.nan)
    crossing = np.full((n, 4), np.nan)
    median = np.full((n, 4, 5), 0.25)
    climate = np.full((n, 4, 2, 2), np.nan)
    ranks = np.full(vwc.shape[:2], np.nan, dtype="f4")
    for site, v in enumerate(vwc):
        for season in range(4):
            index = (SEASON == season) & (CLOCK.hour == 12)
            ref = index & REFERENCE
            shallow = profile(v[ref])
            if np.isfinite(shallow).sum() >= 60:
                crossing[site, season] = np.nanquantile(shallow, 0.2)
            for d in range(5):
                valid = v[ref, d]
                valid = np.sort(valid[np.isfinite(valid)])
                if len(valid):
                    median[site, season, d] = np.median(valid) / 1000
                    if d == 0:
                        ranks[site, index] = np.searchsorted(
                            valid, v[index, 0], side="right"
                        ) / len(valid)
            for k, h in enumerate(LEADS):
                decline[site, season, k] = threshold(v[:, 0], season, h // 12)
            for slot, hour in enumerate([0, 12]):
                rows = REFERENCE & (SEASON == season) & (CLOCK.hour == hour)
                w = weather[site, rows]
                climate[site, season, slot] = np.nansum(w, axis=0) / np.maximum(
                    1, np.isfinite(w).sum(axis=0)
                )
    return decline, crossing, median, climate, ranks


def meteorology(name, site, date):
    with np.load(DATA / f"{name}.npz") as source:
        times = source["dates"]
        data = source["weather"]
    keys = pd.Index(times).get_indexer(date.to_numpy(dtype="datetime64[D]"))
    result = data[site, keys]
    result[keys < 0] = np.nan
    return result


@dataclass
class Panel:
    site: np.ndarray
    date: pd.DatetimeIndex
    region: np.ndarray
    aridity: np.ndarray
    history: np.ndarray
    initial: np.ndarray
    observed: np.ndarray
    recent: np.ndarray
    forecast: np.ndarray
    climate: np.ndarray
    future: np.ndarray
    threshold: np.ndarray
    crossing: np.ndarray
    peak: np.ndarray
    wetness: np.ndarray
    trend: np.ndarray

    def folds(self):
        for region in range(5):
            outside = self.region != region
            yield (
                region,
                np.where(outside & (self.date.year < 2019))[0],
                np.where(outside & (self.date.year == 2019))[0],
                np.where(~outside & (self.date.year >= 2020))[0],
            )

    def events(self):
        decrease = np.rint(self.initial[:, 0, None] * 1000) - np.rint(
            self.observed[:, STEPS, 0] * 1000
        )
        drop = np.where(np.isfinite(decrease + self.threshold), decrease > self.threshold, np.nan)
        y = profile(self.observed[:, STEPS])
        eligible = np.isfinite(y) & (profile(self.initial) >= self.crossing)[:, None]
        cross = np.where(eligible, y < self.crossing[:, None], np.nan)
        return drop, cross


def predictors(vwc, lag6, site, i, median, wetness):
    season = SEASON[i]
    hist = vwc[site[:, None], i[:, None] - [0, 1, 2, 4, 14]].copy()
    hist = np.concatenate([hist[:, :1], lag6[site, i, None], hist[:, 1:]], axis=1) / 1000
    typical = median[site, season].astype("f4")
    return encode_history(hist, typical, wetness, CLOCK[i])


def encode_history(hist, typical, wetness, dates):
    filled = np.where(np.isfinite(hist), hist, typical[:, None])
    phase = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    trend = hist[:, 3, 0] - hist[:, 0, 0]
    delta = filled[:, 1:] - filled[:, :1]
    scalars = [wetness, np.sin(phase), np.cos(phase)]
    features = np.column_stack(
        [
            *scalars,
            typical * 4,
            filled[:, 0] * 4,
            (filled[:, 0] - typical) * 10,
            delta.reshape(len(hist), -1) * 20,
            np.isfinite(hist).reshape(len(hist), -1),
        ]
    ).astype("f4")
    return features, trend, hist[:, 0]


def build():
    info = sites()
    with np.load(DATA / "observations.npz") as data:
        v = data["vwc"]
        weather = np.stack([data["rain"], data["temp"]], axis=-1)
        lag6, high = data["lag6"], data["peak"]
    decline, crossing, median, climate, ranks = reference(v, weather)
    eligible = (CLOCK.year >= 2016) & (CLOCK.hour == 12)
    for stop in pd.to_datetime(["2019-01-01", "2020-01-01", "2023-01-01"]):
        eligible &= ~((CLOCK < stop) & (CLOCK + pd.Timedelta(days=7) >= stop))
    site, i = np.where(eligible[None] & np.isfinite(v[:, :, 0]) & np.isfinite(ranks))
    date = CLOCK[i].normalize()
    forecast = meteorology("hres", site, date)
    ok = np.isfinite(forecast).all(axis=(1, 2))
    site, i, date, forecast = site[ok], i[ok], date[ok], forecast[ok]
    season = SEASON[i]
    wetness = ranks[site, i]
    features, trend, initial = predictors(v, lag6, site, i, median, wetness)
    ahead = i[:, None] + np.arange(1, 15)
    recent = weather[site[:, None], i[:, None] - [1, 0]]
    mean_rain = np.nanmean(weather[:, REFERENCE, 0], axis=1) * 730.5
    return Panel(
        site,
        date,
        info.region.to_numpy()[site],
        mean_rain[site],
        features,
        initial,
        v[site[:, None], ahead] / 1000,
        recent,
        forecast,
        climate[site, season].astype("f4"),
        weather[site[:, None], ahead],
        decline[site, season],
        (crossing[site, season] / 1000).astype("f4"),
        high[site, i] == v[site, i, 0],
        wetness,
        trend,
    )
