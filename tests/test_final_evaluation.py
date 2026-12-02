from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kazsandra.constants import SPLIT_FILES
from kazsandra.data import cross_split_mask, dedup_test_mask, load_splits
from kazsandra.metrics import group_bootstrap_ci, paired_bootstrap


def test_paired_bootstrap_and_group_bootstrap_shapes():
    y = np.repeat(np.arange(5), 10)
    a = y.copy()
    b = np.full_like(y, 4)
    groups = np.repeat(np.arange(10), 5)
    paired = paired_bootstrap(y, a, b, n=100, seed=42)
    grouped = group_bootstrap_ci(y, a, groups, n=100, seed=42)
    assert set(paired) == {"delta", "low", "high", "sd"}
    assert set(grouped) == {"low", "high", "sd"}
    assert paired["delta"] > 0.0
    assert grouped["low"] <= grouped["high"]


def test_cross_split_mask_is_superset_of_strict_dedup():
    train = pd.DataFrame({"text": ["alpha beta", "train only"]})
    valid = pd.DataFrame({"text": ["valid only"]})
    test = pd.DataFrame(
        {"text": ["Alpha, beta!", "test dup", "test dup", "unique test"]}
    )

    cross = cross_split_mask(train, valid, test)
    strict = dedup_test_mask(train, valid, test)

    assert cross.tolist() == [False, True, True, True]
    assert strict.tolist() == [False, True, False, True]
    assert np.all(strict <= cross)


def test_official_cross_split_and_strict_dedup_counts():
    data = Path(__file__).resolve().parents[1] / "data"
    required = [data / name for name in SPLIT_FILES.values()]
    if not all(path.exists() for path in required):
        pytest.skip("official data not present")

    splits = load_splits(data)
    cross = cross_split_mask(splits["train"], splits["valid"], splits["test"])
    strict = dedup_test_mask(splits["train"], splits["valid"], splits["test"])

    assert int(cross.sum()) == 16854
    assert int(strict.sum()) == 16829
    assert np.all(strict <= cross)
