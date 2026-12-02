#!/usr/bin/env python3
"""Download and extract the three official KazSAnDRA SC splits."""

from __future__ import annotations

import argparse
import csv
import urllib.request
import zipfile
from pathlib import Path

from kazsandra.constants import OFFICIAL_ROWS, SPLIT_FILES

BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
FILES = {
    "train": "06_sc_train_ib.zip",
    "valid": "09_sc_valid.zip",
    "test": "10_sc_test.zip",
}


def extract_csv(
    archive_path: str | Path,
    split: str,
    out_dir: str | Path,
    expected_rows: int | None = None,
) -> Path:
    """Extract a split CSV to its canonical name and verify its row count."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / SPLIT_FILES[split]
    temp = target.with_name(target.name + ".tmp")
    try:
        with zipfile.ZipFile(archive_path) as zf:
            csv_name = next(name for name in zf.namelist() if name.endswith(".csv"))
            temp.write_bytes(zf.read(csv_name))
        if expected_rows is not None:
            with temp.open(newline="", encoding="utf-8") as handle:
                rows = sum(1 for _ in csv.reader(handle)) - 1
            if rows != expected_rows:
                temp.unlink(missing_ok=True)
                raise ValueError(
                    f"{split} split row-count mismatch: expected {expected_rows}, "
                    f"found {rows}; kept existing {target}"
                )
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return target


def download_data(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, zip_name in FILES.items():
        archive = out / zip_name
        if not archive.exists():
            part = archive.with_name(archive.name + ".part")
            request = urllib.request.Request(
                BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"}
            )
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    part.write_bytes(response.read())
                part.replace(archive)
            except Exception:
                part.unlink(missing_ok=True)
                raise
        target = extract_csv(
            archive, split, out, expected_rows=OFFICIAL_ROWS[split]
        )
        print(f"extracted {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    download_data(args.out_dir)


if __name__ == "__main__":
    main()
