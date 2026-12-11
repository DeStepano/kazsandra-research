from itertools import combinations

import numpy as np

from kazsandra.ensemble import average_probabilities
from kazsandra.metrics import macro_f1


def screen_subsets(arrays, model_names, labels, k, must_include=()):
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
