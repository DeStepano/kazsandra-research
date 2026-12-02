import numpy as np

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
