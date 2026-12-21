"""Read AIFS from the public Icechunk store and cache the same point fields."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import icechunk
import numpy as np
import zarr

from .archive import CACHE, PRODUCT, STATIONS, batches, path_for, query

STORE = "https://dynamical-ecmwf-aifs-single.s3.us-west-2.amazonaws.com/ecmwf-aifs-single-forecast/v0.1.0.icechunk"
SNAPSHOT = "Z0T48TP0KZ1P8EWF4WFG"


def extract(ds, day, pool):
    init = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
    (i,) = np.flatnonzero(ds["init_time"][:] == int(init.timestamp()))
    leads = ds["lead_time"][:10] / 3600
    lat, lon = ds["latitude"][:], ds["longitude"][:]
    y = np.array([np.argmin(abs(lat - v[2])) for v in STATIONS.values()])
    x = np.array([np.argmin(abs(lon - v[3])) for v in STATIONS.values()])
    variables = query("aifs", day, "OR")["variables"]

    def read(name):
        return ds[name].vindex[int(i), np.arange(10)[:, None], y, x]

    data = dict(zip(variables, pool.map(read, variables), strict=True))
    rows = []
    for j, site in enumerate(STATIONS):
        q = query("aifs", day, site)
        series = {
            k: [float(t) if np.isfinite(t) else None for t in v[:, j]] for k, v in data.items()
        }
        forecast = {
            "initTime": q["initTime"],
            "leadTimeHours": leads.tolist(),
            "validTimes": [
                (init + timedelta(hours=float(h))).strftime("%Y-%m-%dT%H:%M:%SZ") for h in leads
            ],
            "data": series,
        }
        rows.append(
            {
                "dataProduct": {"id": PRODUCT["aifs"], "version": "0.1.0"},
                "snapshotId": SNAPSHOT,
                "point": {
                    "requested": q["location"],
                    "selected": {"latitude": float(lat[y[j]]), "longitude": float(lon[x[j]])},
                },
                "variables": {k: {"unit": ds[k].attrs["units"]} for k in variables},
                "forecasts": [forecast],
            }
        )
    return rows


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    repo = icechunk.Repository.open(icechunk.http_storage(STORE))
    session = repo.readonly_session(snapshot_id=SNAPSHOT)
    group = zarr.open_group(session.store, mode="r", use_consolidated=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for source, days in batches():
            if source != "aifs":
                continue
            path = path_for(source, days)
            if path.exists():
                continue
            rows = [row for day in days for row in extract(group, day, pool)]
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(rows, separators=(",", ":")))
            tmp.replace(path)
            print(path, flush=True)
