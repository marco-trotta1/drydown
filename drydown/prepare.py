"""Convert NOAA station records and point forecasts into a compact offline snapshot."""

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import (
    DEW,
    END,
    PRODUCT,
    RAIN,
    RH,
    SOLAR,
    STATIONS,
    TEST,
    batches,
    observations,
    path_for,
    query,
)

DATA = Path("data")
ATM = ["temp_c", "dew_c", "wind_ms", "solar_mj_m2", "rain_mm"]


def sensors():
    sites = {name: (site, code) for site, (name, code, *_) in STATIONS.items()}
    rows = []
    for path in observations():
        site, wban = sites[path.stem[14:]]
        for line in path.read_text().splitlines():
            fields = line.split()
            if fields[0] != wban:
                raise ValueError(f"Wrong WBAN in {path}")
            if fields[2] == "0600":
                rows.append([site, fields[1], float(fields[28]), float(fields[33])])
    frame = pd.DataFrame(rows, columns=["site", "date", "vwc", "soil_c"])
    frame.date = pd.to_datetime(frame.date, format="%Y%m%d")
    frame.loc[frame.vwc < 0, "vwc"] = np.nan
    frame.loc[frame.soil_c < -100, "soil_c"] = np.nan
    frame = frame[frame.date <= pd.Timestamp(END + timedelta(days=1))]
    frame.set_index(["site", "date"], verify_integrity=True).sort_index().to_csv(DATA / "uscrn.csv")


def gauges():
    """Verification only. Each hour ends at the NOAA timestamp."""
    totals, hours = [], []
    for site, (station, *_) in STATIONS.items():
        hourly = []
        for year in (2025, 2026):
            path = Path("cache") / f"CRNH0203-{year}-{station}.txt"
            for row in map(str.split, path.read_text().splitlines()):
                moisture = float(row[28])
                valid = 0 <= moisture <= 1 and float(row[33]) > 0
                hourly.append(
                    [row[1] + row[2], float(row[12]), round(moisture * 1000) if valid else np.nan]
                )
        values = pd.DataFrame(hourly, columns=["timestamp", "mm", "ticks"])
        values.index = pd.to_datetime(values.timestamp, format="%Y%m%d%H%M")
        times = pd.date_range(
            pd.Timestamp(TEST) + pd.Timedelta(hours=7),
            pd.Timestamp(END) + pd.Timedelta(hours=30),
            freq="h",
        )
        covered = values.ticks.loc[times[0] - pd.Timedelta(hours=25) : times[-1]]
        hours.append(covered.rename(site))
        rain = values.mm.where(values.mm >= 0).reindex(times)
        sums = rain.rolling(48).sum().iloc[47::24]
        for end, total in sums.items():
            totals.append([site, (end - pd.Timedelta(hours=48)).date(), total])
    pd.concat(hours, axis=1).to_csv(
        DATA / "hourly.csv.gz",
        index_label="utc",
        float_format="%.0f",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(totals, columns=["site", "date", "observed_mm"]).to_csv(
        DATA / "gauges.csv", index=False, float_format="%.1f"
    )


def atmospheric(source, forecast):
    """Return consecutive six-hour intervals that end at leads +12 through +54."""
    step = 1 if source == "gfs" else 6
    hours = np.arange(0, 55, step)
    times = pd.Timestamp(forecast["initTime"]) + pd.to_timedelta(hours, unit="h")
    if not np.array_equal(hours, forecast["leadTimeHours"]) or not times.equals(
        pd.to_datetime(forecast["validTimes"])
    ):
        raise ValueError("Unexpected forecast time axis")
    series = {k: np.asarray(v, dtype=float) for k, v in forecast["data"].items()}
    end = np.arange(12, 55, 6) // step
    temp = series["temperature_2m"][end]
    if source == "gfs":
        humidity = series[RH][end]
        if np.any((humidity <= 0) | (humidity > 100)):
            raise ValueError("Invalid relative humidity")
        gamma = np.log(humidity / 100) + 17.625 * temp / (243.04 + temp)
        dew = 243.04 * gamma / (17.625 - gamma)
    else:
        dew = series[DEW][end]
    wind = np.hypot(series["wind_u_10m"][end], series["wind_v_10m"][end])
    # GFS averages shortwave since the last reset. Select only six-hour endpoints.
    solar = series[SOLAR][end] * 21600 / 1e6
    rain = series[RAIN][6 // step + 1 :].reshape(8, -1).sum(axis=1) * step * 3600
    return np.column_stack((temp, dew, wind, solar, rain))


def validate(result, *, source, day, site):
    expected = query(source, day, site)
    point = result["point"]
    lon, lat = point["selected"]["longitude"], point["selected"]["latitude"]
    if (
        result["dataProduct"]["id"] != PRODUCT[source]
        or point["requested"] != expected["location"]
        or max(abs(lat - STATIONS[site][2]), abs(lon - STATIONS[site][3])) > 0.125
    ):
        raise ValueError("Unexpected product or grid cell")
    units = {
        "temperature_2m": "degree_Celsius",
        DEW: "degree_Celsius",
        RH: "percent",
        "wind_u_10m": "m s-1",
        "wind_v_10m": "m s-1",
        SOLAR: "W m-2",
        RAIN: "kg m-2 s-1",
    }
    for var in expected["variables"]:
        if result["variables"][var]["unit"] != units[var]:
            raise ValueError(f"Unexpected units for {var}")
    (forecast,) = result["forecasts"]
    if forecast["initTime"] != expected["initTime"]:
        raise ValueError("Unexpected cycle")
    return forecast


def weather():
    rows, manifest = [], []
    for source, days in batches():
        results = json.loads(path_for(source, days).read_text())
        keys = [(day, site) for day in days for site in STATIONS]
        for (day, site), result in zip(keys, results, strict=True):
            if result is None:
                manifest.append([source, site, day, "unavailable"])
                continue
            forecast = validate(result, source=source, day=day, site=site)
            values = atmospheric(source, forecast)
            valid = np.isfinite(values).all()
            grid = result["point"]["selected"]
            manifest.append(
                [
                    source,
                    site,
                    day,
                    "ok" if valid else "incomplete",
                    result["dataProduct"]["version"],
                    result["snapshotId"],
                    grid["latitude"],
                    grid["longitude"],
                ]
            )
            if valid:
                for lead, record in zip(range(12, 55, 6), values, strict=True):
                    rows.append([source, site, day, lead, *record])
    frame = pd.DataFrame(rows, columns=["source", "site", "date", "lead_h", *ATM])
    frame.to_csv(
        DATA / "atmosphere.csv.gz",
        index=False,
        float_format="%.8f",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(
        manifest,
        columns=["source", "site", "date", "status", "version", "snapshot", "grid_lat", "grid_lon"],
    ).to_csv(DATA / "runs.csv", index=False)


def checksums():
    paths = [
        "hourly.csv.gz",
        "uscrn.csv",
        "gauges.csv",
        "gfs_soil.csv",
        "atmosphere.csv.gz",
        "runs.csv",
    ]
    return "".join(
        f"{hashlib.sha256((DATA / f).read_bytes()).hexdigest()}  data/{f}\n" for f in paths
    )


if __name__ == "__main__":
    sensors()
    gauges()
    weather()
    (DATA / "SHA256SUMS").write_text(checksums())
