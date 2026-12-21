"""Build small, auditable station extracts from the hourly and gridded archives."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/national")
HOURS = pd.date_range("2012-01-01", "2023-01-01", freq="h", inclusive="left")
CLOCK = HOURS[::12]
ORIGIN = pd.Timestamp("2019-12-31 12:00")
LEADS = np.array([12, 24, 48, 72, 120, 168])
SEASON = (CLOCK.month.to_numpy() % 12) // 3
REFERENCE = CLOCK.year < 2016
EDGES = [-115, -103, -95, -84]
LEVELS = [5, 10, 20, 50, 100]


def hourly(paths):
    columns = [0, 1, 2, 6, 7, 9, 12, *range(28, 38)]
    raw = pd.concat(
        [
            pd.read_csv(p, sep=r"\s+", header=None, usecols=columns, dtype={0: str, 1: str, 2: str})
            for p in paths
        ]
    )
    raw.index = pd.to_datetime(raw[1] + raw[2], format="%Y%m%d%H%M")
    if raw[0].nunique() != 1 or not raw.index.is_unique:
        raise ValueError(f"Station identity or hour collision at {paths[0]}")
    wban = raw[0].iloc[0]
    lon, lat = raw[[6, 7]].median()
    if (raw[[6, 7]].max() - raw[[6, 7]].min()).max() > 0.1:
        raise ValueError(f"Station moved over 0.1 degree at {wban}")
    raw = raw.reindex(HOURS)
    v = raw.loc[:, 28:32].to_numpy()
    soil_t = raw.loc[:, 33:37].to_numpy()
    v = np.where((v >= 0) & (v <= 1) & (soil_t > 0), np.rint(1000 * v), np.nan)
    rain = raw[12].where(raw[12] >= 0).rolling(12).sum()
    t = raw[9].where(raw[9].between(-80, 65))
    mean = (t + t.shift(6)) / 2
    peak = pd.Series(v[:, 0]).rolling(25).max()
    return (wban, lon, lat), {
        "trace": v[HOURS >= ORIGIN, 0],
        "vwc": v[::12],
        "rain": rain.values[::12],
        "temp": mean.values[::12],
        "peak": peak.values[::12],
        "lag6": pd.DataFrame(v).shift(6).values[::12],
    }


def threshold(values, season, steps):
    i = np.where(REFERENCE & (SEASON == season) & (CLOCK.hour == 12))[0]
    i = i[REFERENCE[i + steps]]
    delta = values[i] - values[i + steps]
    delta = delta[np.isfinite(delta)]
    return max(0, round(float(np.quantile(delta, 0.9)), 1)) if len(delta) >= 60 else np.nan


def observations():
    from .noaa import files

    grouped = defaultdict(list)
    for _, file in files():
        grouped[file.name[14:-4]].append(file)
    records = []
    inventory = []
    for site, paths in sorted(grouped.items()):
        (wban, lon, lat), fields = hourly(paths)
        valid = sum(np.isfinite(threshold(fields["vwc"][:, 0], season, 4)) for season in range(4))
        inventory.append(
            {
                "site": site,
                "wban": wban,
                "longitude": lon,
                "latitude": lat,
                "region": np.searchsorted(EDGES, lon, side="right"),
                "valid_seasons": valid,
            }
        )
        if valid:
            records.append(fields)
        print(site, valid, flush=True)
    stations = pd.DataFrame(inventory)
    if not stations.wban.is_unique:
        raise ValueError("Duplicate station identifiers")
    stations.to_csv(DATA / "sites.csv", index=False)
    np.savez_compressed(
        DATA / "observations.npz",
        **{k: np.stack([r[k] for r in records]).astype("f4") for k in records[0]},
    )


def sites():
    table = pd.read_csv(DATA / "sites.csv", dtype={"wban": str})
    return table[table.valid_seasons > 0].reset_index(drop=True)


def cells():
    stations = sites()
    x = np.rint((stations.longitude.to_numpy() + 129) / 1.5).astype(int)
    y = np.rint((stations.latitude.to_numpy() - 21) / 1.5).astype(int)
    if min(x) < 0 or max(x) >= 45 or min(y) < 0 or max(y) >= 22:
        raise ValueError("Station outside the crop")
    return x, y


def aggregate(p, t):
    """Convert adjacent six-hour rain totals and temperatures to 12-hour steps."""
    return np.stack([p[..., ::2] + p[..., 1::2], (t[..., ::2] + t[..., 1::2]) / 2], axis=-1)


def weatherbench(name):
    from .weather import CACHE, RAIN, TEMP, dates, metadata

    _, meta, _, lead = metadata(name)
    x, y = cells()
    values = []
    days = dates(name)
    endpoints = []
    length = 168 if name == "hres" else 48
    interval = 12 if name == "gencast" else 6
    select = np.where((lead > 12) & (lead <= 12 + length))[0]
    np.testing.assert_array_equal(lead[select], np.arange(12 + interval, 13 + length, interval))
    for day in days:
        inputs = []
        for key, field in [
            ("p", "total_precipitation_12hr" if interval == 12 else RAIN),
            ("t", TEMP),
        ]:
            spec = meta[field + "/.zarray"]
            if meta[field + "/.zattrs"]["_ARRAY_DIMENSIONS"] != [
                "time",
                "prediction_timedelta",
                "longitude",
                "latitude",
            ]:
                raise ValueError(f"Unexpected axes in {name}")
            n = spec["chunks"][1]
            parts = [
                np.load(CACHE / name / f"{day}-{key}{k}.npy")[:, x, y]
                for k in range(1 + max(select) // n)
            ]
            inputs.append(np.concatenate(parts)[select].T)
        rain = np.maximum(inputs[0] * 1000, 0)
        temp = inputs[1] - 273.15
        values.append(aggregate(rain, temp) if interval == 6 else np.stack([rain, temp], axis=-1))
        if name == "hres" and day.year == 2020:
            endpoint = values[-1][:, :4].copy()
            endpoint[..., 1] = temp[:, 1:8:2]
            endpoints.append(endpoint)
    if endpoints:
        save("hres_endpoint", [d for d in days if d.year == 2020], np.stack(endpoints, axis=1))
    save(name, days, np.stack(values, axis=1))


def usa():
    from .american import CACHE, DAYS, MEMBERS

    x, y = cells()
    values = []
    for member in ["gfs", *MEMBERS]:
        raw = np.stack(
            [
                np.stack(
                    [np.load(CACHE / f"{day}-{member}-{h}.npy")[:, x, y] for h in range(18, 61, 6)],
                    axis=-1,
                )
                for day in DAYS
            ],
            axis=2,
        )
        values.append(aggregate(*raw))
    save("gfs", DAYS, values[0])
    save("gefs", DAYS, np.stack(values[1:], axis=2))


def save(name, days, weather):
    missing = ~np.isfinite(weather).all(axis=(-2, -1))
    print(name, weather.shape, "missing", missing.sum(), flush=True)
    if (
        np.nanmin(weather[..., 0]) < 0
        or np.nanmax(weather[..., 0]) > 1500
        or np.nanmax(np.abs(weather[..., 1])) > 90
    ):
        raise ValueError(f"Check units in {name}")
    np.savez_compressed(
        DATA / f"{name}.npz",
        dates=np.array(days, dtype="datetime64[D]"),
        weather=weather.astype("f4"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["noaa", "hres", "graphcast", "wn2", "gencast", "usa"])
    source = parser.parse_args().source
    DATA.mkdir(exist_ok=True, parents=True)
    if source == "noaa":
        observations()
    elif source == "usa":
        usa()
    else:
        weatherbench(source)
