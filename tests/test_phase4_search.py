import numpy as np

from kazsandra.phase4_search import screen_subsets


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
