"""Extract two native GFS soil layers at the verification endpoints only."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from .archive import CACHE, END, STATIONS, TEST

ROOT = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
LAYERS = ("0-0.1", "0.1-0.4")


def byte_range(index, *, stamp, lead, layer):
    lines = index.splitlines()
    key = f":d={stamp}00:SOILW:{layer} m below ground:{lead} hour fcst:"
    (i,) = [i for i, line in enumerate(lines) if key in line]
    return int(lines[i].split(":")[1]), int(lines[i + 1].split(":")[1]) - 1


def download(job):
    day, lead = job
    stamp = day.strftime("%Y%m%d")
    url = f"{ROOT}/gfs.{stamp}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03}"
    prefix = CACHE / f"{day}-{lead}"
    with requests.Session() as session:
        retry = Retry(total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        index = None
        for layer in LAYERS:
            path = Path(f"{prefix}-{layer}.grb")
            if path.exists():
                continue
            if index is None:
                response = session.get(f"{url}.idx", timeout=45)
                response.raise_for_status()
                index = response.text
            start, end = byte_range(index, stamp=stamp, lead=lead, layer=layer)
            with session.get(
                url, headers={"Range": f"bytes={start}-{end}"}, timeout=60, stream=True
            ) as r:
                if r.status_code != 206 or len(r.content) != end - start + 1:
                    raise ValueError(f"Invalid byte range for {path} (HTTP {r.status_code})")
                path.write_bytes(r.content)


def jobs():
    return [(TEST + timedelta(days=i), h) for i in range((END - TEST).days) for h in (6, 54)]


def extract(day, lead):
    import rasterio

    points = [(lon, lat) for _, _, lat, lon in STATIONS.values()]
    values = {}
    for layer in LAYERS:
        path = CACHE / f"{day}-{lead}-{layer}.grb"
        with rasterio.open(path) as grid:
            tags = grid.tags(1)
            if (
                tags["GRIB_ELEMENT"] != "SOILW"
                or tags["GRIB_SHORT_NAME"] != f"{layer}-DBLL"
                or int(tags["GRIB_REF_TIME"]) != pd.Timestamp(day, tz="UTC").timestamp()
                or int(tags["GRIB_FORECAST_SECONDS"]) != lead * 3600
            ):
                raise ValueError(f"Unexpected GRIB metadata in {path}")
            for lon, lat in points:
                x, y = grid.xy(*grid.index(lon, lat))
                if not (
                    grid.bounds.left <= lon < grid.bounds.right
                    and grid.bounds.bottom <= lat < grid.bounds.top
                    and max(abs(x - lon), abs(y - lat)) <= 0.125
                ):
                    raise ValueError(f"Invalid nearest soil cell in {path}")
            values[layer] = [float(x[0]) for x in grid.sample(points)]
    return values


def build():
    rows = []
    for day, lead in jobs():
        values = extract(day, lead)
        for i, site in enumerate(STATIONS):
            rows.append([site, day, lead, *[round(values[layer][i], 6) for layer in LAYERS]])
    data = pd.DataFrame(rows, columns=["site", "date", "lead_h", "layer1", "layer2"])
    if not data[["layer1", "layer2"]].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Invalid soil fraction")
    data.to_csv("data/gfs_soil.csv", index=False)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(download, jobs()), 1):
            if n % 25 == 0:
                print(f"{n}/{len(jobs())} endpoints checked", flush=True)
    build()
