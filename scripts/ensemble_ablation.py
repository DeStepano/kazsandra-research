#!/usr/bin/env python3
"""Leave-one-out, rescue/harm and short-review diagnostics for all6."""

from __future__ import annotations

import json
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


def pred_with_bias(logits, labels):
    bias, tuned = tune_bias(labels, logits)
    return (logits + bias).argmax(axis=1), tuned, bias


def main() -> None:
    arrays = {
        name: {
            split: load_model_arrays(LOGITS, name, split)
            for split in ("valid", "test")
        }
        for name in MODEL_NAMES
    }
    valid_labels = arrays[MODEL_NAMES[0]]["valid"]["labels"]
    test_labels = arrays[MODEL_NAMES[0]]["test"]["labels"]
    all6_valid = ensemble_logits(arrays, MODEL_NAMES, "valid")
    all6_test = ensemble_logits(arrays, MODEL_NAMES, "test")
    all6_pred, all6_valid_tuned, all6_bias = pred_with_bias(all6_valid, valid_labels)
    all6_test_pred = (all6_test + all6_bias).argmax(axis=1)
    all6_test_correct = all6_test_pred == test_labels
    output = {
        "all6": {
            "valid_macro_f1": float(all6_valid_tuned),
            "test": report(test_labels, all6_test_pred),
        },
        "leave_one_out": {},
        "model_vs_ensemble": {},
        "error_correlation": {},
        "short_reviews": {},
    }

    model_preds = {}
    for name in MODEL_NAMES:
        _, tuned, bias = pred_with_bias(arrays[name]["valid"]["logits"], valid_labels)
        pred = (arrays[name]["test"]["logits"] + bias).argmax(axis=1)
        model_preds[name] = pred
        correct = pred == test_labels
        output["model_vs_ensemble"][name] = {
            "valid_macro_f1": float(tuned),
            "test_macro_f1": float(macro_f1(test_labels, pred)),
            "rescue": int((correct & ~all6_test_correct).sum()),
            "harm": int((~correct & all6_test_correct).sum()),
        }

    for drop in MODEL_NAMES:
        keep = [name for name in MODEL_NAMES if name != drop]
        valid = ensemble_logits(arrays, keep, "valid")
        test = ensemble_logits(arrays, keep, "test")
        pred, tuned, bias = pred_with_bias(valid, valid_labels)
        test_pred = (test + bias).argmax(axis=1)
        correct = test_pred == test_labels
        output["leave_one_out"][drop] = {
            "kept": keep,
            "valid_macro_f1": float(tuned),
            "test": report(test_labels, test_pred),
            "delta_test_macro_f1": float(macro_f1(test_labels, test_pred) - macro_f1(test_labels, all6_test_pred)),
            "unique_contribution": int((~correct & all6_test_correct).sum()),
            "harm_to_ensemble": int((correct & ~all6_test_correct).sum()),
        }

    errors = {name: model_preds[name] != test_labels for name in MODEL_NAMES}
    for left in MODEL_NAMES:
        output["error_correlation"][left] = {}
        for right in MODEL_NAMES:
            a, b = errors[left], errors[right]
            if a.std() == 0 or b.std() == 0:
                value = None
            else:
                value = float(np.corrcoef(a.astype(float), b.astype(float))[0, 1])
            output["error_correlation"][left][right] = value

    splits = {name: add_normalized(frame) for name, frame in load_splits(DATA).items()}
    test = splits["test"]
    words = test["text_cleaned"].fillna(test["text"]).astype(str).str.split().str.len().to_numpy()
    masks = {
        "0-5": words <= 5,
        "6-10": (words > 5) & (words <= 10),
        "11-20": (words > 10) & (words <= 20),
        "21-50": (words > 20) & (words <= 50),
        "51+": words > 50,
    }
    for name, mask in masks.items():
        output["short_reviews"][name] = report(test_labels[mask], all6_test_pred[mask])
        output["short_reviews"][name]["rows"] = int(mask.sum())

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "ensemble_ablation.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("saved", target)
    print("all6", all6_test_pred.mean(), macro_f1(test_labels, all6_test_pred))
    for drop, item in output["leave_one_out"].items():
        print(drop, round(item["delta_test_macro_f1"], 5), item["unique_contribution"], item["harm_to_ensemble"])


if __name__ == "__main__":
    main()
