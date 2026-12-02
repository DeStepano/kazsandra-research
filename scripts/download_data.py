#!/usr/bin/env python3
"""Download and extract the three official KazSAnDRA SC splits."""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
FILES = {
    "train": "06_sc_train_ib.zip",
    "valid": "09_sc_valid.zip",
    "test": "10_sc_test.zip",
}


def download_data(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, zip_name in FILES.items():
        archive = out / zip_name
        if not archive.exists():
            request = urllib.request.Request(
                BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                archive.write_bytes(response.read())
        with zipfile.ZipFile(archive) as zf:
            csv_name = next(name for name in zf.namelist() if name.endswith(".csv"))
            target = out / f"{split}.csv"
            target.write_bytes(zf.read(csv_name))
            print(f"extracted {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    download_data(args.out_dir)


if __name__ == "__main__":
    main()
