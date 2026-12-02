import numpy as np
import pytest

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


def test_confusion_matrix_rejects_negative_label():
    with pytest.raises(ValueError, match="y_pred labels"):
        confusion_matrix([1], [-1])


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


def test_hand_computed_non_perfect_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    result = report(y_true, y_pred)
    np.testing.assert_allclose(
        result["precision"], [1.0, 2 / 3, 0, 0, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        result["recall"], [0.5, 1.0, 0, 0, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        result["per_class_f1"], [2 / 3, 4 / 5, 0, 0, 0], atol=1e-12, rtol=0
    )
    assert result["support"] == [2, 2, 0, 0, 0]
    assert abs(result["accuracy"] - 0.75) < 1e-12
    assert abs(result["weighted_f1"] - 11 / 15) < 1e-12
    assert abs(result["macro_f1"] - 22 / 75) < 1e-12


def test_tune_bias_never_worsens_validation():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 50)
    logits = rng.normal(size=(len(y), 5))
    logits[:, 0] += 1.5
    raw = macro_f1(y, logits.argmax(1))
    bias, tuned = tune_bias(y, logits, rounds=2)
    assert bias.shape == (5,)
    assert tuned >= raw


def test_tune_bias_without_near_zero_grid_never_worsens():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 50)
    logits = rng.normal(size=(len(y), 5))
    logits[:, 0] += 1.5
    raw = macro_f1(y, logits.argmax(1))
    bias, tuned = tune_bias(y, logits, rounds=2, grid=np.array([0.5]))
    assert bias.shape == (5,)
    assert tuned >= raw


def test_tune_bias_zero_rounds_returns_raw():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 50)
    logits = rng.normal(size=(len(y), 5))
    logits[:, 0] += 1.5
    raw = macro_f1(y, logits.argmax(1))
    bias, tuned = tune_bias(y, logits, rounds=0)
    assert tuned == raw
    np.testing.assert_array_equal(bias, np.zeros(5))


def test_tune_bias_rejects_wrong_class_count():
    with pytest.raises(ValueError, match="5 columns"):
        tune_bias([0], np.zeros((1, 4)))


def test_bootstrap_is_reproducible():
    y = np.repeat(np.arange(5), 20)
    pred = y.copy()
    pred[::7] = 4
    first = bootstrap_ci(y, pred, n=200, seed=123)
    second = bootstrap_ci(y, pred, n=200, seed=123)
    assert first == second
    assert first["low"] <= first["high"]


def test_bootstrap_ci_brackets_observed_and_varies():
    y = np.repeat(np.arange(5), 20)
    pred = y.copy()
    pred[::7] = 4
    observed = macro_f1(y, pred)
    result = bootstrap_ci(y, pred, n=300, seed=11)
    assert result["low"] <= observed <= result["high"]
    assert result["sd"] > 0.0


def test_bootstrap_ci_rejects_length_mismatch():
    with pytest.raises(ValueError, match="y_pred length"):
        bootstrap_ci([0, 1], [0], n=10)


def test_paired_bootstrap_detects_better_predictions():
    y = np.repeat(np.arange(5), 20)
    good = y.copy()
    bad = np.full_like(y, 4)
    result = paired_bootstrap(y, good, bad, n=200, seed=42)
    assert result["delta"] > 0.5
    assert result["low"] > 0.0


def test_paired_bootstrap_rejects_length_mismatch():
    with pytest.raises(ValueError, match="pred_a length"):
        paired_bootstrap([0, 1], [0], [0, 1], n=10)
    with pytest.raises(ValueError, match="pred_b length"):
        paired_bootstrap([0, 1], [0, 1], [0], n=10)


def test_group_bootstrap_rejects_length_mismatch():
    with pytest.raises(ValueError, match="y_pred length"):
        group_bootstrap_ci([0, 1], [0], [0, 1], n=10)
    with pytest.raises(ValueError, match="groups and labels"):
        group_bootstrap_ci([0, 1], [0, 1], [0], n=10)


def test_group_bootstrap_is_reproducible():
    y = np.repeat(np.arange(5), 20)
    pred = y.copy()
    pred[::5] = 4
    groups = np.repeat(np.arange(50), 2)
    first = group_bootstrap_ci(y, pred, groups, n=200, seed=7)
    second = group_bootstrap_ci(y, pred, groups, n=200, seed=7)
    assert first == second
    assert first["low"] <= first["high"]


def test_group_bootstrap_differs_from_iid_when_clustered():
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 1, 1, 1])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    observed = macro_f1(y_true, y_pred)
    grouped = group_bootstrap_ci(y_true, y_pred, groups, n=300, seed=5)
    iid = bootstrap_ci(y_true, y_pred, n=300, seed=5)
    assert grouped["low"] == grouped["high"] == observed
    assert iid["sd"] > 0.0
    assert (grouped["low"], grouped["high"]) != (iid["low"], iid["high"])
