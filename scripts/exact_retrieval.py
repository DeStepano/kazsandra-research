#!/usr/bin/env python3
"""Exact normalized-text label lookup for validation and test."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import MODELS, ensemble_logits, load_model_arrays
from kazsandra.metrics import macro_f1, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"
MODEL_NAMES = list(MODELS)


def group_stats(frame):
    groups = defaultdict(Counter)
    for text, label in zip(frame["norm"], frame["label"].astype(int)):
        groups[text][label] += 1
    return groups


def apply_lookup(texts, base_pred, groups, threshold):
    pred = base_pred.copy()
    covered = 0
    overridden = 0
    for index, text in enumerate(texts):
        counts = groups.get(text)
        if not counts:
            continue
        covered += 1
        total = sum(counts.values())
        label, count = counts.most_common(1)[0]
        if count / total >= threshold:
            overridden += 1
            pred[index] = label
    return pred, covered, overridden


def main() -> None:
    splits = {name: add_normalized(frame) for name, frame in load_splits(DATA).items()}
    arrays = {name: {split: load_model_arrays(LOGITS, name, split) for split in ("valid", "test")} for name in MODEL_NAMES}
    valid_labels = arrays[MODEL_NAMES[0]]["valid"]["labels"]
    test_labels = arrays[MODEL_NAMES[0]]["test"]["labels"]
    valid_base = ensemble_logits(arrays, MODEL_NAMES, "valid")
    test_base = ensemble_logits(arrays, MODEL_NAMES, "test")
    bias, _ = tune_bias(valid_labels, valid_base)
    valid_pred = (valid_base + bias).argmax(axis=1)
    test_pred = (test_base + bias).argmax(axis=1)
    train_groups = group_stats(splits["train"])
    all_groups = group_stats(splits["train"])
    for text, label in zip(splits["valid"]["norm"], splits["valid"]["label"].astype(int)):
        all_groups[text][label] += 1
    valid_text = splits["valid"]["norm"].astype(str).to_numpy()
    test_text = splits["test"]["norm"].astype(str).to_numpy()

    output = {"base": {"valid": report(valid_labels, valid_pred), "test": report(test_labels, test_pred)}, "thresholds": {}}
    for threshold in (0.5, 0.67, 0.75, 0.8, 0.9, 1.0):
        vp, vc, vo = apply_lookup(valid_text, valid_pred, train_groups, threshold)
        tp, tc, to = apply_lookup(test_text, test_pred, all_groups, threshold)
        output["thresholds"][str(threshold)] = {
            "valid": {**report(valid_labels, vp), "covered": vc, "overridden": vo},
            "test": {**report(test_labels, tp), "covered": tc, "overridden": to},
        }
        print(threshold, "valid", macro_f1(valid_labels, vp), "test", macro_f1(test_labels, tp), "test covered", tc, "overridden", to)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "exact_retrieval.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("saved", METRICS / "exact_retrieval.json")


if __name__ == "__main__":
    main()
