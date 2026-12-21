"""Stream WeatherBench 2 Zarr v2 tiles. Cache only the continental crop."""

import argparse
import datetime as dt
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from numcodecs import get_codec

ROOT = "https://storage.googleapis.com/weatherbench2/datasets/"
STORES = {
    "hres": "hres/2016-2022-0012",
    "graphcast": "graphcast_hres_init_v2/2022",
    "wn2": "fgn/2022",
    "gencast": "gencast/2020",
}
CACHE = Path("cache/v2/tiles")
LOCAL = threading.local()
TEMP = "2m_temperature"
RAIN = "total_precipitation_6hr"
FIRST = dt.date(2016, 1, 1)


def get(url):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    for retry in range(6):
        try:
            r = LOCAL.client.get(url, timeout=150)
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            if retry == 5 or (exc.response is not None and exc.response.status_code == 404):
                raise
            time.sleep(2**retry * 2)


def dates(name):
    if name == "hres":
        start, end, stride = FIRST, dt.date(2022, 12, 31), 1
    elif name == "gencast":
        start, end, stride = (
            dt.date(2020, 1, 1),
            dt.date(2020, 12, 24),
            1,
        )
    else:
        start, end, stride = dt.date(2022, 1, 1), dt.date(2022, 12, 21), 1
    return [start + dt.timedelta(days=i) for i in range(0, (end - start).days + 1, stride)]


def decode(raw, spec):
    if spec["order"] != "C" or spec["filters"] or spec["fill_value"] not in ("NaN", None):
        raise ValueError("Unsupported Zarr encoding")
    values = get_codec(spec["compressor"]).decode(raw)
    return np.frombuffer(values, dtype=spec["dtype"]).reshape(spec["chunks"])


def metadata(name):
    suffix = "_mean" if name in ("gencast", "wn2") else ""
    root = ROOT + STORES[name] + "-240x121_equiangular_with_poles_conservative" + suffix + ".zarr/"
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "metadata.json"
    if not path.exists():
        path.write_bytes(get(root + ".zmetadata"))
    meta = json.loads(path.read_text())["metadata"]
    axis = {}
    for key in ("time", "prediction_timedelta", "latitude", "longitude"):
        file = folder / (key + ".bin")
        if not file.exists():
            file.write_bytes(get(root + key + "/0"))
        axis[key] = decode(file.read_bytes(), meta[key + "/.zarray"])
    np.testing.assert_allclose(axis["latitude"], np.arange(-90, 91, 1.5))
    np.testing.assert_allclose(axis["longitude"], np.arange(0, 360, 1.5))
    if meta["prediction_timedelta/.zattrs"]["units"] != "hours" or not meta["time/.zattrs"][
        "units"
    ].startswith("hours since "):
        raise ValueError("Unexpected time unit")
    origin = dt.date.fromisoformat(meta["time/.zattrs"]["units"].split("since ")[1][:10])
    indices = {
        origin + dt.timedelta(hours=int(h)): i for i, h in enumerate(axis["time"]) if h % 24 == 0
    }
    return root, meta, indices, axis["prediction_timedelta"]


def jobs(name, days, horizon):
    root, meta, index, lead = metadata(name)
    rain = "total_precipitation_12hr" if name == "gencast" else RAIN
    for day in days:
        for field, short in [(rain, "p"), (TEMP, "t")]:
            spec = meta[field + "/.zarray"]
            n = spec["chunks"][-3]
            for k in np.unique(np.where((lead > 12) & (lead <= 12 + horizon))[0] // n):
                file = CACHE / name / f"{day}-{short}{k}.npy"
                if file.exists():
                    continue
                key = (
                    str(index[day]) + (".0." if len(spec["chunks"]) == 5 else ".") + str(k) + ".0.0"
                )
                yield root + field + "/" + key, spec, file


def fetch(job):
    url, spec, path = job
    try:
        raw = get(url)
        # Cropped axes 231 to 297 east and 21 to 52.5 north.
        region = decode(raw, spec)[0, ..., 154:199, 74:96]
        with path.with_suffix(".part").open("wb") as output:
            np.save(output, region)
        path.with_suffix(".part").replace(path)
        return len(raw)
    except requests.RequestException as exc:
        print("Missing", path, exc, flush=True)
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=STORES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    name = args.name
    pending = list(jobs(name, dates(name), 168 if name == "hres" else 48))
    print(name, len(pending), "tiles", flush=True)
    start = time.monotonic()
    size = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, amount in enumerate(pool.map(fetch, pending), 1):
            size += amount
            if i % 80 == 0 or i == len(pending):
                print(
                    i,
                    len(pending),
                    round(size / 1e6, 1),
                    "MB",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
