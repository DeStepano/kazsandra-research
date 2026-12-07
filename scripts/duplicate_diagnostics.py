#!/usr/bin/env python3
"""Aggregate duplicate and error-overlap diagnostics for the frozen all6 model.

Only counts, rates, and macro-F1 values are written.  Review text never
appears in the output.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import MODELS, ensemble_logits, load_model_arrays
from kazsandra.metrics import macro_f1, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    splits = {
        split: add_normalized(frame)
        for split, frame in load_splits(DATA).items()
    }
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]

    all6_valid = ensemble_logits(arrays, list(MODELS), "valid")
    all6_test = ensemble_logits(arrays, list(MODELS), "test")
    bias, _ = tune_bias(valid_labels, all6_valid)
    all6_pred = (all6_test + bias).argmax(axis=1)

    primary = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
    primary_valid = ensemble_logits(arrays, primary, "valid")
    primary_test = ensemble_logits(arrays, primary, "test")
    primary_bias, _ = tune_bias(valid_labels, primary_valid)
    primary_pred = (primary_test + primary_bias).argmax(axis=1)

    full = pd.concat(
        [train[["norm", "label"]], valid[["norm", "label"]], test[["norm", "label"]]],
        ignore_index=True,
    )
    grouped = full.groupby("norm")["label"].agg(["size", "nunique"])
    multi = grouped["size"] > 1
    conflict = multi & (grouped["nunique"] > 1)

    train_text = set(train["norm"])
    valid_text = set(valid["norm"])
    test_norm = test["norm"].to_list()
    cross = np.array([text in train_text or text in valid_text for text in test_norm])

    group_counts = {}
    for text, label in zip(full["norm"], full["label"]):
        group_counts.setdefault(text, np.zeros(5, dtype=np.int64))[int(label)] += 1
    conflict_test = np.array(
        [np.count_nonzero(group_counts[text]) > 1 for text in test_norm]
    )
    test_group_counts = test["norm"].value_counts()
    inner_dup = test["norm"].map(test_group_counts).to_numpy() > 1

    def subset(mask: np.ndarray, name: str) -> dict:
        labels = test_labels[mask]
        pred = all6_pred[mask]
        errors = labels != pred
        return {
            "name": name,
            "rows": int(mask.sum()),
            "errors": int(errors.sum()),
            "error_rate": float(errors.mean()) if len(errors) else 0.0,
            "macro_f1": float(macro_f1(labels, pred)) if len(labels) else 0.0,
        }

    output = {
        "test_rows": int(len(test_labels)),
        "groups_total": int(len(grouped)),
        "groups_multi": int(multi.sum()),
        "groups_conflict": int(conflict.sum()),
        "test_cross_split": int(cross.sum()),
        "test_inner_duplicate": int(inner_dup.sum()),
        "test_conflict": int(conflict_test.sum()),
        "subsets": {
            "cross_split": subset(cross, "cross_split"),
            "unique_cross": subset(~cross, "unique_cross"),
            "conflict": subset(conflict_test, "conflict"),
            "non_conflict": subset(~conflict_test, "non_conflict"),
        },
        "error_overlap": {
            "both_correct": int(((all6_pred == test_labels) & (primary_pred == test_labels)).sum()),
            "all6_only_correct": int(((all6_pred == test_labels) & (primary_pred != test_labels)).sum()),
            "primary_only_correct": int(((all6_pred != test_labels) & (primary_pred == test_labels)).sum()),
            "both_wrong": int(((all6_pred != test_labels) & (primary_pred != test_labels)).sum()),
        },
        "domains": {},
    }
    domain = test["domain"].astype(str).to_numpy()
    for name in sorted(set(domain)):
        mask = domain == name
        output["domains"][name] = {
            **subset(mask, name),
            "cross_split": int((mask & cross).sum()),
            "conflict": int((mask & conflict_test).sum()),
        }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "duplicate_diagnostics.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)
    print("cross-split test rows", output["test_cross_split"])
    print("conflict test rows", output["test_conflict"])


if __name__ == "__main__":
    main()
