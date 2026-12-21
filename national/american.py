"""Extract GFS and GEFS forecasts from the NOAA Open Data GRIB archives."""

import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from rasterio.io import MemoryFile
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

CACHE = Path("cache/v2/usa")
DAYS = [dt.date(2022, m, d) for m in range(1, 13) for d in (1, 15)]
MEMBERS = ["gec00", *[f"gep{i:02d}" for i in range(1, 31)]]
LOCAL = threading.local()


def address(day, member, lead):
    date = day.strftime("%Y%m%d")
    if member == "gfs":
        return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{date}/00/atmos/gfs.t00z.pgrb2.0p50.f{lead:03}"
    return f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{date}/00/atmos/pgrb2ap5/{member}.t00z.pgrb2a.0p50.f{lead:03}"


def crop(message, day, lead, element):
    with MemoryFile(message) as file, file.open() as grid:
        tags = grid.tags(1)
        init = dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)
        if (
            int(tags["GRIB_REF_TIME"]) != int(init.timestamp())
            or int(tags["GRIB_VALID_TIME"]) != int(init.timestamp()) + lead * 3600
        ):
            raise ValueError("Incorrect forecast clock")
        if (
            tags["GRIB_ELEMENT"] != ("APCP06" if element == "APCP" else element)
            or tags["GRIB_UNIT"] != {"TMP": "[C]", "APCP": "[kg/(m^2)]"}[element]
        ):
            raise ValueError(str(tags))
        row, col = grid.index(-129.5, 53)
        if not np.allclose(grid.xy(row, col), [-129.5, 53], rtol=0, atol=1e-6):
            raise ValueError("Unexpected NOAA grid")
        raw = grid.read(1, window=((row, row + 66), (col, col + 135)))
        # Match the 1.5 degree WeatherBench cell centers with 3 by 3 means.
        return raw[::-1].reshape(22, 3, 45, 3).mean(axis=(1, 3)).T.astype("f4")


def get_tile(day, member, lead):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    client = LOCAL.session
    url = address(day, member, lead)
    index = client.get(url + ".idx", timeout=50)
    index.raise_for_status()
    lines = index.text.splitlines()
    result = []
    for variable, key in [
        ("APCP", f":APCP:surface:{lead - 6}-{lead} hour acc fcst:"),
        ("TMP", f":TMP:2 m above ground:{lead} hour fcst:"),
    ]:
        (i,) = [i for i, line in enumerate(lines) if key in line]
        start = int(lines[i].split(":")[1])
        end = int(lines[i + 1].split(":")[1]) - 1
        with client.get(
            url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=70
        ) as r:
            if r.status_code != 206 or len(r.content) != end - start + 1:
                raise ValueError(f"Unexpected response at {url}")
            result.append(crop(r.content, day, lead, variable))
    return np.stack(result)


def download(job):
    day, member, lead = job
    path = CACHE / f"{day}-{member}-{lead}.npy"
    if not path.exists():
        try:
            values = get_tile(*job)
        except (requests.RequestException, ValueError) as error:
            print(path, str(error)[:230], flush=True)
            return
        with path.with_suffix(".part").open("wb") as f:
            np.save(f, values)
        path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    jobs = [
        (day, member, h) for member in ["gfs", *MEMBERS] for day in DAYS for h in range(18, 61, 6)
    ]
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(download, jobs), 1):
            if i % 100 == 0:
                print(i, len(jobs), round(time.monotonic() - start, 1), flush=True)
