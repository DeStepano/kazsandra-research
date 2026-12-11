from itertools import combinations

import numpy as np

from kazsandra import phase4_search
from kazsandra.ensemble import average_probabilities
from kazsandra.metrics import macro_f1
from kazsandra.phase4_folds import make_group_folds
from kazsandra.phase4_search import (
    ALL6,
    nested_evaluate,
    screen_subsets,
    select_on_train,
)


def _slow_screen_subsets(arrays, model_names, labels, k, must_include=()):
    labels = np.asarray(labels, dtype=np.int64)
    scores = []
    for size in range(1, len(model_names) + 1):
        for subset in combinations(model_names, size):
            probs = average_probabilities(
                [arrays[name]["logits"] for name in subset]
            )
            scores.append((macro_f1(labels, probs.argmax(1)), subset))
    scores.sort(key=lambda item: item[0], reverse=True)
    selected = [subset for _, subset in scores[:k]]
    for required in must_include:
        required = tuple(required)
        if required not in selected:
            selected[-1] = required
    return selected


def test_screen_subsets_matches_slow_reference():
    rng = np.random.default_rng(11)
    labels = np.repeat(np.arange(5), 12)
    names = ["m0", "m1", "m2", "m3", "m4"]
    arrays = {
        name: {"logits": rng.normal(size=(len(labels), 5)), "labels": labels}
        for name in names
    }
    arrays["m4"]["logits"] = arrays["m0"]["logits"].copy()
    fast = screen_subsets(
        arrays, names, labels, k=12, must_include=[("m1", "m3")]
    )
    slow = _slow_screen_subsets(
        arrays, names, labels, k=12, must_include=[("m1", "m3")]
    )
    assert fast == slow


def test_screen_subsets_softmax_once_per_model(monkeypatch):
    rng = np.random.default_rng(5)
    labels = np.repeat(np.arange(5), 4)
    names = ["m0", "m1", "m2", "m3"]
    arrays = {
        name: {"logits": rng.normal(size=(len(labels), 5)), "labels": labels}
        for name in names
    }
    calls = []
    original = phase4_search.softmax

    def counting_softmax(logits):
        calls.append(np.asarray(logits).shape)
        return original(logits)

    monkeypatch.setattr(phase4_search, "softmax", counting_softmax)
    screen_subsets(arrays, names, labels, k=3)
    assert calls == [(len(labels), 5)] * len(names)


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
