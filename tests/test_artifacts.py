from pathlib import Path

import numpy as np

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS

LOGITS_DIR = Path(__file__).resolve().parents[1] / "results" / "logits"


def _split_for(path: Path) -> str:
    for split in OFFICIAL_ROWS:
        if path.name.endswith(f"_{split}_logits.npy") or path.name.endswith(
            f"_{split}_labels.npy"
        ):
            return split
    raise AssertionError(f"unexpected artifact name: {path.name}")


def test_committed_logits_and_labels_have_expected_shapes():
    paths = sorted(LOGITS_DIR.glob("*.npy"))
    assert paths

    for path in paths:
        rows = OFFICIAL_ROWS[_split_for(path)]
        array = np.load(path)
        if path.name.endswith("_logits.npy"):
            if path.name.startswith("corn_"):
                assert array.shape == (rows, NUM_CLASSES - 1), path.name
            else:
                assert array.shape == (rows, NUM_CLASSES), path.name
            assert np.isfinite(array).all(), path.name
        elif path.name.endswith("_labels.npy"):
            assert array.shape == (rows,), path.name
            assert np.issubdtype(array.dtype, np.integer), path.name
            assert np.all((array >= 0) & (array <= NUM_CLASSES - 1)), path.name
        else:
            raise AssertionError(f"unexpected artifact name: {path.name}")
