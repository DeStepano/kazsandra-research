import numpy as np

from kazsandra import phase4_search
from kazsandra.phase4_folds import make_group_folds
from kazsandra.phase4_search import (
    ALL6,
    nested_evaluate,
    screen_subsets,
    select_on_train,
)


def test_screen_subsets_enumerates_all_and_includes_reference():
    arrays = {}
    labels = np.array([0, 1, 0, 1, 0, 1])
    for i, name in enumerate(["a", "b", "c"]):
        logits = np.zeros((6, 5))
        logits[:, i] = 2.0
        arrays[name] = {"logits": logits, "labels": labels}
    shortlist = screen_subsets(arrays, ["a", "b", "c"], labels, k=2, must_include=["a"])
    assert len(shortlist) == 2
    assert ("a",) in shortlist


def _synthetic_arrays(n_rows=100, seed=3):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(5), n_rows // 5)
    groups = np.repeat(np.arange(n_rows // 2), 2)
    arrays = {
        name: {
            "logits": rng.normal(size=(len(labels), 5)),
            "labels": labels,
        }
        for name in [*ALL6, "xlmr_repro"]
    }
    return arrays, labels, groups


def test_select_on_train_returns_inner_fold_metadata():
    arrays, labels, groups = _synthetic_arrays()
    result = select_on_train(
        arrays, list(arrays), labels, groups, k_a=4, k_b=2, inner_seed=17
    )
    assert result["inner_seed"] == 17
    assert len(result["inner_folds"]) == len(labels)
    assert set(result["inner_folds"]) == set(range(5))


def test_nested_evaluate_reports_all6_and_analysis_fields():
    arrays, labels, groups = _synthetic_arrays()
    outer = make_group_folds(labels, groups, n_splits=5, seed=42)
    result = nested_evaluate(
        arrays,
        list(arrays),
        labels,
        groups,
        outer,
        k_a=8,
        k_b=3,
        inner_seed=17,
        bootstrap_n=50,
        bootstrap_seed=42,
    )
    assert len(result["selections"]) == 5
    assert np.asarray(result["predictions"]).shape == labels.shape
    assert np.asarray(result["all6_predictions"]).shape == labels.shape
    assert np.asarray(result["probabilities"]).shape == (len(labels), 5)
    assert np.asarray(result["all6_probabilities"]).shape == (len(labels), 5)
    assert np.isfinite(result["score"])
    assert np.isfinite(result["all6_score"])
    assert result["paired_group_bootstrap"]["n"] == 50
    assert result["paired_group_bootstrap"]["seed"] == 42
    assert set(result["model_inclusion_frequency"]) == set(arrays)
    assert sum(item["count"] for item in result["subset_frequency"]) == 5
    for fold in result["selections"]:
        assert fold["inner_seed"] == 17
        assert len(fold["bias"]) == 5
        assert len(fold["all6_bias"]) == 5
        assert len(fold["support"]) == 5
        assert np.isfinite(fold["macro_f1"])
        assert np.isfinite(fold["all6_macro_f1"])
        assert len(fold["predictions"]) == fold["holdout_rows"]
        assert len(fold["all6_predictions"]) == fold["holdout_rows"]
        assert len(fold["inner_folds"]) == len(fold["train_row_ids"])


def test_nested_evaluate_propagates_inner_seed_to_select(monkeypatch):
    arrays, labels, groups = _synthetic_arrays()
    outer = make_group_folds(labels, groups, n_splits=5, seed=42)
    captured = {}

    def fake_select(arrays_, model_names_, labels_, groups_, **kwargs):
        captured.update(kwargs)
        return {
            "selected_subset": list(ALL6[:1]),
            "bias": [0.0] * 5,
            "inner_score": 0.1,
            "shortlist": [list(ALL6[:1])],
            "inner_folds": [0] * len(labels_),
            "inner_seed": kwargs["inner_seed"],
        }

    monkeypatch.setattr(phase4_search, "select_on_train", fake_select)
    result = nested_evaluate(
        arrays,
        list(arrays),
        labels,
        groups,
        outer,
        k_a=2,
        k_b=1,
        inner_seed=13,
        bootstrap_n=10,
    )

    assert captured["inner_seed"] == 13
    assert all(fold["inner_seed"] == 13 for fold in result["selections"])
