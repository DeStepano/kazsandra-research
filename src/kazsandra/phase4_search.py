from itertools import combinations

import numpy as np

from kazsandra.ensemble import average_probabilities, probabilities_to_logits
from kazsandra.metrics import macro_f1, tune_bias
from kazsandra.phase4_folds import make_group_folds

ALL6 = (
    "base",
    "seed_123",
    "seed_2024",
    "mbert",
    "no_weights",
    "mdeberta_base_ce",
)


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


def _subset_logits(arrays, subset):
    return probabilities_to_logits(
        average_probabilities([arrays[name]["logits"] for name in subset])
    )


def select_on_train(
    arrays,
    model_names,
    labels,
    groups,
    k_a=256,
    k_b=32,
    inner_seed=42,
    must_include=(),
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    inner_folds = make_group_folds(labels, groups, n_splits=5, seed=inner_seed)
    shortlist = screen_subsets(
        arrays, model_names, labels, k=k_a, must_include=must_include
    )
    candidates = []
    for subset in shortlist:
        oof = np.empty(len(labels), dtype=np.int64)
        for fold in np.unique(inner_folds):
            train = inner_folds != fold
            holdout = ~train
            train_logits = _subset_logits(arrays, subset)[train]
            train_bias, _ = tune_bias(labels[train], train_logits)
            holdout_logits = _subset_logits(arrays, subset)[holdout]
            oof[holdout] = (holdout_logits + train_bias).argmax(axis=1)
        score = macro_f1(labels, oof)
        candidates.append((score, subset))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_subset = candidates[0]
    full_bias, _ = tune_bias(labels, _subset_logits(arrays, best_subset))
    return {
        "selected_subset": list(best_subset),
        "bias": full_bias.tolist(),
        "inner_score": float(best_score),
        "shortlist": [list(item[1]) for item in candidates[:k_b]],
    }


def nested_evaluate(
    arrays,
    model_names,
    labels,
    groups,
    outer_folds,
    k_a=256,
    k_b=32,
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    outer_folds = np.asarray(outer_folds)
    oof_pred = np.empty(len(labels), dtype=np.int64)
    selections = []
    for fold in np.unique(outer_folds):
        train = outer_folds != fold
        holdout = ~train
        train_arrays = {
            name: {
                "logits": arrays[name]["logits"][train],
                "labels": labels[train],
            }
            for name in model_names
        }
        selected = select_on_train(
            train_arrays,
            model_names,
            labels[train],
            groups[train],
            k_a=k_a,
            k_b=k_b,
            must_include=[ALL6],
        )
        subset = tuple(selected["selected_subset"])
        holdout_logits = _subset_logits(arrays, subset)[holdout]
        oof_pred[holdout] = (
            holdout_logits + np.asarray(selected["bias"])
        ).argmax(axis=1)
        selections.append(
            {
                "fold": int(fold),
                "selected_subset": selected["selected_subset"],
                "inner_score": selected["inner_score"],
                "shortlist": selected["shortlist"],
            }
        )
    return {
        "predictions": oof_pred.tolist(),
        "score": float(macro_f1(labels, oof_pred)),
        "selections": selections,
    }
