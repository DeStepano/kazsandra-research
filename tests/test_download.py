import importlib.util
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from kazsandra.constants import SPLIT_FILES

ROOT = Path(__file__).resolve().parents[1]


def _load_downloader():
    spec = importlib.util.spec_from_file_location(
        "download_data", ROOT / "scripts" / "download_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


downloader = _load_downloader()


def _make_archive(tmp_path: Path, csv_text: str) -> Path:
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/sample.csv", csv_text)
    return archive


def test_extract_csv_writes_canonical_filename(tmp_path):
    archive = _make_archive(tmp_path, "text,label\na,0\nb,1\nc,2\n")
    out = tmp_path / "extracted"

    target = downloader.extract_csv(archive, "valid", out, expected_rows=3)

    assert target == out / SPLIT_FILES["valid"]
    frame = pd.read_csv(target)
    assert list(frame.columns) == ["text", "label"]
    assert frame["label"].tolist() == [0, 1, 2]


def test_extract_csv_rejects_row_count_mismatch(tmp_path):
    archive = _make_archive(tmp_path, "text,label\na,0\nb,1\nc,2\n")
    target = tmp_path / SPLIT_FILES["valid"]
    stale = "stale,label\nx,9\n"
    target.write_text(stale, encoding="utf-8")

    with pytest.raises(ValueError, match="row-count mismatch"):
        downloader.extract_csv(archive, "valid", tmp_path, expected_rows=4)

    assert target.exists()
    assert target.read_text(encoding="utf-8") == stale
    assert not (tmp_path / (target.name + ".tmp")).exists()
