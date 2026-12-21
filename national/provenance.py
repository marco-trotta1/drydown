"""Pin the exact NOAA files, archive metadata and cropped inputs before fitting."""

import gzip
import hashlib
import subprocess
from pathlib import Path

from .noaa import CACHE, files


def main():
    inputs = [p for _, p in files()]
    inputs.extend(CACHE.glob("uscrn-20*.html"))
    inputs.extend((CACHE / "v2" / "tiles").glob("*/*"))
    inputs.extend((CACHE / "v2" / "usa").glob("*.npy"))
    out = Path("data/national")
    with (
        (out / "raw.sha256.gz").open("wb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as log,
    ):
        for path in sorted(inputs):
            log.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n".encode())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (out / "fit-revision.txt").write_text(commit + "\n")


if __name__ == "__main__":
    main()
