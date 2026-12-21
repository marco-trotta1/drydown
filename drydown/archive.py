"""Download public forecasts for the five stations. Resume from local batches."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

CACHE = Path("cache")
START = date(2022, 4, 1)
TEST = date(2025, 4, 1)
END = date(2026, 4, 1)  # exclusive
STATIONS = {
    "OR": ("OR_Corvallis_10_SSW", "04236", 44.42, -123.33),
    "AZ": ("AZ_Tucson_11_W", "53131", 32.24, -111.17),
    "KS": ("KS_Manhattan_6_SSW", "53974", 39.10, -96.61),
    "OH": ("OH_Wooster_3_SSE", "54856", 40.76, -81.91),
    "SC": ("SC_Blackville_3_W", "63826", 33.36, -81.33),
}
PRODUCT = {"gfs": "noaa-gfs-forecast", "aifs": "ecmwf-aifs-single-forecast"}
SOLAR = "downward_short_wave_radiation_flux_surface"
RAIN = "precipitation_surface"
RH = "relative_humidity_2m"
DEW = "dew_point_temperature_2m"
API = "https://api.dynamical.org/v1/forecasts"


def batches():
    for source, start in [("gfs", START), ("aifs", TEST)]:
        for offset in range(0, (END - start).days, 2):
            first = start + timedelta(days=offset)
            days = [first + timedelta(days=i) for i in range(min(2, (END - first).days))]
            yield source, days


def query(source, day, site):
    _, _, lat, lon = STATIONS[site]
    return {
        "dataProductId": PRODUCT[source],
        "location": {"latitude": lat, "longitude": lon},
        "initTime": f"{day}T00:00:00Z",
        "maxLeadTimeHours": 54,
        "variables": [
            "temperature_2m",
            RH if source == "gfs" else DEW,
            "wind_u_10m",
            "wind_v_10m",
            RAIN,
            SOLAR,
        ],
    }


def fetch(queries):
    for attempt in range(5):
        try:
            response = requests.post(API, json={"queries": queries}, timeout=100)
            if response.status_code in (400, 404, 422):
                if len(queries) > len(STATIONS):
                    return fetch(queries[:5]) + fetch(queries[5:])
                print(queries[0]["initTime"], response.text[:240], flush=True)
                if "no forecast" in response.text.lower() or "not found" in response.text.lower():
                    return [None] * len(queries)
            response.raise_for_status()
            rows = response.json()["results"]
            if len(rows) != len(queries):
                raise ValueError("Incomplete response")
            return rows
        except requests.RequestException as exc:
            if attempt == 4:
                raise
            delay = 5 * 2**attempt
            if exc.response is not None:
                delay = max(delay, int(exc.response.headers.get("Retry-After", 0)))
            print("Retry", queries[0]["initTime"], str(exc)[:120], delay, flush=True)
            time.sleep(delay)


def path_for(source, days):
    return CACHE / f"{source}-{days[0]}.json"


def download(batch):
    source, days = batch
    path = path_for(source, days)
    if path.exists():
        return
    try:
        rows = fetch([query(source, day, s) for day in days for s in STATIONS])
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(rows, separators=(",", ":")))
        tmp.replace(path)
    except requests.RequestException as exc:
        print(path, exc, flush=True)


def observations():
    for station, *_ in STATIONS.values():
        for year in range(2016, 2027):
            name = f"CRNH0203-{year}-{station}.txt"
            path = CACHE / name
            if not path.exists():
                url = f"https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/{year}/{name}"
                response = requests.get(url, timeout=90)
                response.raise_for_status()
                path.write_bytes(response.content)
            yield path


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-aifs", action="store_true", help="Use the point API for AIFS too"
    )
    args = parser.parse_args()
    jobs = [b for b in batches() if args.include_aifs or b[0] == "gfs"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n, _ in enumerate(pool.map(download, jobs), 1):
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} batches checked", flush=True)
    list(observations())
    missing = [str(path_for(*b)) for b in jobs if not path_for(*b).exists()]
    if missing:
        raise SystemExit(
            f"Retry to fetch {len(missing)} missing batches. First missing file is {missing[0]}."
        )
