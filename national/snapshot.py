"""Verify the byte identity of the station extracts and saved model parameters."""

import argparse
import hashlib
from pathlib import Path


def manifest():
    files = [
        *Path("data/national").glob("*.npz"),
        Path("data/national/sites.csv"),
        *Path("models").glob("*.npz"),
    ]
    if len(files) != 70:
        raise ValueError(
            f"Expected 9 extracts, the inventory and 60 models. Found {len(files)} files"
        )
    return "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in sorted(files)
    )


def verify():
    if manifest() != Path("data/national/SHA256SUMS").read_text():
        raise ValueError("The extract or weights differ from the release. Check git diff.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        Path("data/national/SHA256SUMS").write_text(manifest())
    else:
        verify()
