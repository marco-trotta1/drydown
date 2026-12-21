"""Retrieve the public USCRN station files. Keep missing hours explicit."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02"
CACHE = Path("cache")
YEARS = range(2012, 2023)


def fetch(url, path):
    if not path.exists():
        for attempt in range(5):
            try:
                r = requests.get(url, timeout=90)
                r.raise_for_status()
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(3 * (2**attempt))
    return path


def files():
    index_2022 = fetch(f"{ROOT}/2022/", CACHE / "uscrn-2022.html").read_text()
    for year in YEARS:
        url = f"{ROOT}/{year}/"
        index = fetch(url, CACHE / f"uscrn-{year}.html").read_text()
        names = re.findall(rf'href="(CRNH0203-{year}-[A-Za-z0-9_-]+\.txt)"', index)
        if len(names) < 90:
            raise ValueError(f"Unexpected NOAA directory for {year}")
        for name in sorted(set(names)):
            if (
                name[14:16] not in ("HI", "AK", "ON")
                and f'href="CRNH0203-2022-{name[14:]}"' in index_2022
            ):
                yield url + name, CACHE / name


def download(pair):
    return fetch(*pair)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    jobs = list(files())
    print(len(jobs), "station files", flush=True)
    with ThreadPoolExecutor(5) as pool:
        for i, path in enumerate(pool.map(download, jobs), 1):
            if i % 50 == 0:
                print(i, path, flush=True)
