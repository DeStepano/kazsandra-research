from pathlib import Path

import numpy as np

LOGITS_DIR = Path(__file__).resolve().parents[1] / "results" / "logits"
EXPECTED_ROWS = 17516
NUM_CLASSES = 5


def test_committed_logits_and_labels_have_expected_shapes():
    paths = sorted(LOGITS_DIR.glob("*.npy"))
    assert paths

    for path in paths:
        array = np.load(path)
        if path.name.endswith("_logits.npy"):
            assert array.shape == (EXPECTED_ROWS, NUM_CLASSES), path.name
            assert np.isfinite(array).all(), path.name
        elif path.name.endswith("_labels.npy"):
            assert array.shape == (EXPECTED_ROWS,), path.name
            assert np.issubdtype(array.dtype, np.integer), path.name
            assert np.all((array >= 0) & (array <= 4)), path.name
        else:
            raise AssertionError(f"unexpected artifact name: {path.name}")
