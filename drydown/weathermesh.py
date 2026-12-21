"""Adapt a station extract of WM-6 Global ensemble means. No credentials required."""

from pathlib import Path

import numpy as np
import pandas as pd

from .features import CUTOFF, END, KEY, STATIONS, aggregate, native

SOLAR = "solar_radiation_downwards_3h"
RAIN = "total_precipitation_3h"
FIELDS = ["temperature_2m", "dewpoint_2m", "wind_speed_10m", SOLAR]
SOIL = ["soil_moisture_level_1", "soil_moisture_level_2"]
IDENTITY = ["site", "initialization_time", "forecast_hour"]


def template():
    """Write the exact station, cycle and lead request with blank values."""
    grid = pd.read_csv("data/runs.csv").query("source == 'gfs' and status == 'ok'")
    grid = grid.drop_duplicates("site").set_index("site")
    dates = pd.date_range(CUTOFF, pd.Timestamp(END), inclusive="left")
    index = pd.MultiIndex.from_product(
        [list(STATIONS), dates.strftime("%Y-%m-%dT00:00:00Z"), range(6, 55, 3)], names=IDENTITY
    )
    out = index.to_frame(index=False).join(grid[["grid_lat", "grid_lon"]], on="site")
    out[FIELDS + [RAIN] + SOIL] = np.nan
    return out


def extract(path, *, reviewed=False):
    x = pd.read_csv(path)
    required = IDENTITY + FIELDS + ([RAIN] if reviewed else [])
    if x.empty or not set(required).issubset(x):
        raise ValueError(f"Required columns are {required}")
    if not x.site.isin(STATIONS).all() or x.duplicated(IDENTITY).any():
        raise ValueError("Unknown station or duplicate site, cycle and lead")
    x["date"] = pd.to_datetime(x.initialization_time, format="%Y-%m-%dT00:00:00Z")
    if not (x.date.ge(CUTOFF) & x.date.lt(pd.Timestamp(END))).all():
        raise ValueError("Supply only 00 UTC test cycles")
    if not x.forecast_hour.isin(range(6, 55, 3)).all():
        raise ValueError("Supply three-hour leads from +6 to +54")
    if {"grid_lat", "grid_lon"}.intersection(x):
        expected = template().drop_duplicates("site").set_index("site")
        for name in ("grid_lat", "grid_lon"):
            if name not in x or not np.allclose(
                x[name], x.site.map(expected[name]), atol=1e-6, rtol=0
            ):
                raise ValueError("Use the same grid cells as GFS")
    x = x.sort_values(KEY + ["forecast_hour"])
    intervals = x[x.forecast_hour > 6].copy()
    if not x.groupby(KEY).forecast_hour.apply(lambda h: (h > 6).sum() == 16).all():
        raise ValueError("Supply every interval from +9 through +54")
    for col in FIELDS + ([RAIN] if reviewed else []):
        if not np.isfinite(pd.to_numeric(intervals[col])).all():
            raise ValueError(f"Missing values in {col}")
    if (
        not intervals.temperature_2m.between(150, 350).all()
        or not intervals.dewpoint_2m.between(130, 350).all()
    ):
        raise ValueError("Use kelvin for temperature and dew point")
    if (intervals[[SOLAR, "wind_speed_10m"]] < 0).any().any():
        raise ValueError("Negative surface energy or speed")
    # A station peak below 1 W/m² across full days suggests a flux export.
    if (intervals.groupby("site")[SOLAR].max() < 10800).any():
        raise ValueError("Check solar units. Supply three-hour energy in J/m²")
    intervals["lead_h"] = ((intervals.forecast_hour + 5) // 6) * 6
    intervals["temp_c"] = intervals.temperature_2m - 273.15
    intervals["dew_c"] = intervals.dewpoint_2m - 273.15
    intervals["wind_ms"] = intervals.wind_speed_10m
    intervals["solar_mj_m2"] = intervals[SOLAR] / 1e6
    if reviewed and intervals[RAIN].lt(0).any():
        raise ValueError("Negative precipitation")
    intervals["rain_mm"] = intervals[RAIN] if reviewed else 0.0
    six = (
        intervals.groupby(KEY + ["lead_h"])
        .agg(
            temp_c=("temp_c", "last"),
            dew_c=("dew_c", "last"),
            wind_ms=("wind_ms", "last"),
            solar_mj_m2=("solar_mj_m2", "sum"),
            rain_mm=("rain_mm", "sum"),
        )
        .reset_index()
    )
    if not reviewed:
        six = six.drop(columns="rain_mm")
    soil = None
    if set(SOIL).intersection(x) and x[x.columns.intersection(SOIL)].notna().any().any():
        endpoints = x[x.forecast_hour.isin([6, 54])]
        if (
            not set(SOIL).issubset(x)
            or not endpoints[SOIL].apply(lambda s: s.between(0, 1)).all().all()
        ):
            raise ValueError("Supply both soil fractions at each endpoint")
        soil = native(
            endpoints.rename(
                columns={"forecast_hour": "lead_h", SOIL[0]: "layer1", SOIL[1]: "layer2"}
            )
        )
    return six, soil


def read(path, *, reviewed=False):
    six, soil = extract(path, reviewed=reviewed)
    if reviewed:
        return aggregate(six), soil
    return aggregate(six.assign(rain_mm=0)).drop(columns="rain"), soil


if __name__ == "__main__":
    Path("private").mkdir(exist_ok=True)
    template().to_csv("private/wm6_template.csv", index=False, mode="x")
