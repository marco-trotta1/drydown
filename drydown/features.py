"""Define the target from historical station data. Keep predictors separate."""

import numpy as np
import pandas as pd

from .archive import END, START, STATIONS, TEST
from .prepare import ATM, DATA

M1 = ["vwc", "wetness", "drop1", "drop2", "drop7", "sin_year", "cos_year"]
M2 = M1 + ["mean_temp", "max_temp", "mean_dew", "mean_wind", "energy"]
M3 = M2 + ["rain"]
FEATURES = {"M1": M1, "M2": M2, "M3": M3}
KEY = ["site", "date"]
CUTOFF = pd.Timestamp(TEST)
HISTORY_END = pd.Timestamp("2022-01-01")
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def station_days(raw, site):
    # Calendar alignment prevents a missing reading from extending a 48-hour interval.
    dates = pd.date_range("2016-01-01", pd.Timestamp(END) + pd.Timedelta(days=1))
    x = raw.set_index("date", verify_integrity=True).reindex(dates)
    vwc = x.vwc.where(x.vwc.between(0, 1) & x.soil_c.gt(0))
    ticks = (vwc * 1000).round()
    frame = pd.DataFrame({"site": site, "date": dates, "vwc": vwc}, index=dates)
    frame["decline"] = ticks - ticks.shift(-2)
    for lag in (1, 2, 7):
        frame[f"drop{lag}"] = ticks.shift(lag) - ticks
    phase = 2 * np.pi * (dates.dayofyear - 1) / 365.25
    frame["sin_year"], frame["cos_year"] = np.sin(phase), np.cos(phase)
    frame["season"] = np.take(SEASONS, (dates.month % 12) // 3)
    calibration = []
    for season in SEASONS:
        mask = frame.season == season
        history = frame[mask & (dates < HISTORY_END)]
        pairs = history.loc[history.date + pd.Timedelta(days=2) < HISTORY_END, "decline"].dropna()
        if len(pairs) < 100:
            raise ValueError(f"Insufficient calibration pairs for {site} {season}")
        # The linear quantile on integer ticks has at most one decimal place.
        threshold = round(pairs.quantile(0.90), 1)
        sample = np.sort(history.vwc.dropna())
        frame.loc[mask, "wetness"] = np.searchsorted(sample, vwc[mask], side="right") / len(sample)
        frame.loc[mask, "q90"] = threshold
        calibration.append([site, season, len(pairs), threshold])
    frame["event"] = frame.decline.gt(frame.q90.clip(lower=0))
    return frame[(dates >= pd.Timestamp(START)) & (dates < pd.Timestamp(END))], calibration


def observations():
    raw = pd.read_csv(DATA / "uscrn.csv", parse_dates=["date"])
    frames, calibration = [], []
    for site in STATIONS:
        frame, table = station_days(raw[raw.site == site], site)
        frames.append(frame)
        calibration.extend(table)
    days = pd.concat(frames, ignore_index=True)
    return days, pd.DataFrame(calibration, columns=["site", "season", "pairs", "q90_ticks"])


def aggregate(steps):
    """Normalize all providers to eight complete intervals per site and cycle."""
    if steps.empty or not steps.site.isin(STATIONS).all() or steps[KEY].isna().any().any():
        raise ValueError("Supply known stations and dates")
    if steps.duplicated(KEY + ["lead_h"]).any() or not steps.lead_h.isin(range(12, 55, 6)).all():
        raise ValueError("Invalid or duplicate lead")
    groups = steps.groupby(KEY, sort=True)
    if not groups.size().eq(8).all() or not np.isfinite(steps[ATM]).all().all():
        raise ValueError("Each cycle needs eight complete intervals")
    return groups.agg(
        mean_temp=("temp_c", "mean"),
        max_temp=("temp_c", "max"),
        mean_dew=("dew_c", "mean"),
        mean_wind=("wind_ms", "mean"),
        energy=("solar_mj_m2", "sum"),
        rain=("rain_mm", "sum"),
    ).reset_index()


def native(soil):
    if (
        not soil.lead_h.isin([6, 54]).all()
        or not np.isfinite(soil[["layer1", "layer2"]]).all().all()
    ):
        raise ValueError("Invalid soil endpoints")
    wide = soil.pivot(index=KEY, columns="lead_h", values=["layer1", "layer2"])
    if wide.shape[1] != 4 or wide.isna().any().any():
        raise ValueError("Supply both soil endpoints for each cycle")
    return pd.DataFrame(
        {f"L{i}": wide[f"layer{i}"][6] - wide[f"layer{i}"][54] for i in (1, 2)}
    ).reset_index()


def split(frame, site):
    """Exclude the held-out location and purge labels that touch the test calendar."""
    before = frame.date + pd.Timedelta(days=2) < CUTOFF
    train = frame[(frame.site != site) & before]
    test = frame[(frame.site == site) & (frame.date >= CUTOFF)]
    if train.empty or test.empty:
        raise ValueError(f"Empty fold for {site}")
    return train, test
