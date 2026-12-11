import sys
from collections import Counter
from itertools import combinations

import numpy as np

from kazsandra.constants import NUM_CLASSES
from kazsandra.ensemble import (
    average_probabilities,
    probabilities_to_logits,
    softmax,
)
from kazsandra.metrics import macro_f1, paired_group_bootstrap, tune_bias
from kazsandra.phase4_folds import make_group_folds

ALL6 = (
    "base",
    "seed_123",
    "seed_2024",
    "mbert",
    "no_weights",
    "mdeberta_base_ce",
)


def _report_screen_progress(done, total, every):
    if every and (done == total or done % every == 0):
        print(
            f"[screen_subsets] {done}/{total} subsets",
            file=sys.stderr,
            flush=True,
        )


def screen_subsets(
    arrays,
    model_names,
    labels,
    k,
    must_include=(),
    progress_every=None,
):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = {
        name: softmax(arrays[name]["logits"]) for name in model_names
    }
    total = (1 << len(model_names)) - 1
    done = 0
    scores = []
    for size in range(1, len(model_names) + 1):
        for subset in combinations(model_names, size):
            probs = np.mean([probabilities[name] for name in subset], axis=0)
            scores.append((macro_f1(labels, probs.argmax(1)), subset))
            done += 1
            if progress_every:
                _report_screen_progress(done, total, progress_every)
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
    progress_every=None,
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    inner_folds = make_group_folds(labels, groups, n_splits=5, seed=inner_seed)
    shortlist = screen_subsets(
        arrays,
        model_names,
        labels,
        k=k_a,
        must_include=must_include,
        progress_every=progress_every,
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
        "stage_a_shortlist": [list(subset) for subset in shortlist],
        "inner_folds": inner_folds.tolist(),
        "inner_seed": int(inner_seed),
    }


def nested_evaluate(
    arrays,
    model_names,
    labels,
    groups,
    outer_folds,
    k_a=256,
    k_b=32,
    inner_seed=42,
    bootstrap_n=10000,
    bootstrap_seed=42,
    progress_every=None,
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    outer_folds = np.asarray(outer_folds)
    n_rows = len(labels)
    oof_probs = np.zeros((n_rows, NUM_CLASSES), dtype=np.float64)
    all6_probs = np.zeros((n_rows, NUM_CLASSES), dtype=np.float64)
    oof_pred = np.empty(n_rows, dtype=np.int64)
    all6_pred = np.empty(n_rows, dtype=np.int64)
    selections = []
    subset_counts: Counter = Counter()
    model_counts: Counter = Counter()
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
            inner_seed=inner_seed,
            must_include=[ALL6],
            progress_every=progress_every,
        )
        subset = tuple(selected["selected_subset"])
        bias = np.asarray(selected["bias"], dtype=np.float64)
        holdout_probs = average_probabilities(
            [arrays[name]["logits"][holdout] for name in subset]
        )
        holdout_pred = (
            probabilities_to_logits(holdout_probs) + bias
        ).argmax(axis=1)
        oof_probs[holdout] = holdout_probs
        oof_pred[holdout] = holdout_pred

        all6_bias, _ = tune_bias(
            labels[train], _subset_logits(train_arrays, ALL6)
        )
        all6_holdout_probs = average_probabilities(
            [arrays[name]["logits"][holdout] for name in ALL6]
        )
        all6_holdout_pred = (
            probabilities_to_logits(all6_holdout_probs) + all6_bias
        ).argmax(axis=1)
        all6_probs[holdout] = all6_holdout_probs
        all6_pred[holdout] = all6_holdout_pred

        subset_counts[subset] += 1
        for name in subset:
            model_counts[name] += 1
        selections.append(
            {
                "fold": int(fold),
                "selected_subset": list(subset),
                "inner_score": selected["inner_score"],
                "shortlist": selected["shortlist"],
                "stage_a_shortlist": selected.get("stage_a_shortlist", []),
                "bias": bias.tolist(),
                "all6_bias": all6_bias.tolist(),
                "inner_seed": selected["inner_seed"],
                "holdout_rows": int(holdout.sum()),
                "row_ids": np.flatnonzero(holdout).tolist(),
                "train_row_ids": np.flatnonzero(train).tolist(),
                "inner_folds": selected["inner_folds"],
                "predictions": holdout_pred.tolist(),
                "all6_predictions": all6_holdout_pred.tolist(),
                "macro_f1": float(macro_f1(labels[holdout], holdout_pred)),
                "all6_macro_f1": float(
                    macro_f1(labels[holdout], all6_holdout_pred)
                ),
                "support": np.bincount(
                    labels[holdout], minlength=NUM_CLASSES
                ).astype(int).tolist(),
            }
        )

    paired = paired_group_bootstrap(
        labels,
        oof_pred,
        all6_pred,
        groups,
        n=bootstrap_n,
        seed=bootstrap_seed,
    )
    folds_total = len(selections)
    return {
        "predictions": oof_pred.tolist(),
        "probabilities": oof_probs,
        "all6_predictions": all6_pred.tolist(),
        "all6_probabilities": all6_probs,
        "score": float(macro_f1(labels, oof_pred)),
        "all6_score": float(macro_f1(labels, all6_pred)),
        "paired_group_bootstrap": paired,
        "selections": selections,
        "subset_frequency": [
            {"subset": list(subset), "count": int(count)}
            for subset, count in sorted(
                subset_counts.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "model_inclusion_frequency": {
            name: float(model_counts.get(name, 0) / folds_total)
            for name in model_names
        },
    }
