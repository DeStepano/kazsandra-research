import numpy as np

from kazsandra.metrics import (
    bootstrap_ci,
    confusion_matrix,
    group_bootstrap_ci,
    macro_f1,
    paired_bootstrap,
    report,
    tune_bias,
)


def test_confusion_matrix_counts():
    cm = confusion_matrix(np.array([0, 1, 1, 4]), np.array([0, 1, 2, 4]))
    assert cm.shape == (5, 5)
    assert cm[0, 0] == 1
    assert cm[1, 1] == 1
    assert cm[1, 2] == 1
    assert cm[4, 4] == 1
    assert cm.sum() == 4


def test_perfect_prediction_has_macro_f1_one():
    y = np.array([0, 1, 2, 3, 4] * 10)
    assert macro_f1(y, y) == 1.0


def test_report_contains_all_five_classes():
    y = np.array([0, 1, 2, 3, 4] * 10)
    result = report(y, y)
    assert result["macro_f1"] == 1.0
    assert result["accuracy"] == 1.0
    assert result["weighted_f1"] == 1.0
    assert len(result["per_class_f1"]) == 5
    assert result["support"] == [10, 10, 10, 10, 10]


def test_tune_bias_never_worsens_validation():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 50)
    logits = rng.normal(size=(len(y), 5))
    logits[:, 0] += 1.5
    raw = macro_f1(y, logits.argmax(1))
    bias, tuned = tune_bias(y, logits, rounds=2)
    assert bias.shape == (5,)
    assert tuned >= raw


def test_bootstrap_is_reproducible():
    y = np.repeat(np.arange(5), 20)
    pred = y.copy()
    pred[::7] = 4
    first = bootstrap_ci(y, pred, n=200, seed=123)
    second = bootstrap_ci(y, pred, n=200, seed=123)
    assert first == second
    assert first["low"] <= first["high"]


def test_paired_bootstrap_detects_better_predictions():
    y = np.repeat(np.arange(5), 20)
    good = y.copy()
    bad = np.full_like(y, 4)
    result = paired_bootstrap(y, good, bad, n=200, seed=42)
    assert result["delta"] > 0.5
    assert result["low"] > 0.0


def test_group_bootstrap_is_reproducible():
    y = np.repeat(np.arange(5), 20)
    pred = y.copy()
    pred[::5] = 4
    groups = np.repeat(np.arange(50), 2)
    first = group_bootstrap_ci(y, pred, groups, n=200, seed=7)
    second = group_bootstrap_ci(y, pred, groups, n=200, seed=7)
    assert first == second
    assert first["low"] <= first["high"]