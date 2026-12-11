import numpy as np

from kazsandra.phase4_folds import make_group_folds
from kazsandra.phase4_search import nested_evaluate, screen_subsets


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


def test_nested_evaluate_respects_pool_and_is_finite():
    rng = np.random.default_rng(3)
    labels = np.repeat(np.arange(5), 20)
    groups = np.repeat(np.arange(50), 2)
    arrays = {
        name: {
            "logits": rng.normal(size=(len(labels), 5)),
            "labels": labels,
        }
        for name in ["base", "seed_123", "seed_2024", "mbert", "no_weights",
                     "mdeberta_base_ce", "xlmr_repro"]
    }
    outer = make_group_folds(labels, groups, n_splits=5, seed=42)
    result = nested_evaluate(
        arrays,
        list(arrays),
        labels,
        groups,
        outer,
        k_a=8,
        k_b=3,
    )
    assert len(result["selections"]) == 5
    assert set(result["selections"][0]["selected_subset"]) <= set(arrays)
    assert np.isfinite(result["score"])
