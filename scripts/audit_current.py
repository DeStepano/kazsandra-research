#!/usr/bin/env python3
"""Recompute base/all6/best-by-valid from immutable saved logits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.ensemble import ensemble_logits, load_model_arrays
from kazsandra.metrics import bootstrap_ci, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
MODELS = ["base", "seed_123", "seed_2024", "mbert", "no_weights", "mdeberta"]
COMBOS = {
    "base": ["base"],
    "all6": MODELS,
    "best_by_valid": ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"],
}


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    for model in MODELS:
        if not np.array_equal(arrays[model]["valid"]["labels"], valid_labels):
            raise ValueError(f"{model}: valid labels do not match base labels")
        if not np.array_equal(arrays[model]["test"]["labels"], test_labels):
            raise ValueError(f"{model}: test labels do not match base labels")

    expected = json.loads(
        (METRICS / "ensemble_final.json").read_text(encoding="utf-8")
    )
    output = {}
    for name, names in COMBOS.items():
        valid_logits = ensemble_logits(arrays, names, "valid")
        test_logits = ensemble_logits(arrays, names, "test")
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        raw = report(test_labels, test_logits.argmax(axis=1))
        tuned = report(test_labels, (test_logits + bias).argmax(axis=1))
        ci = bootstrap_ci(test_labels, (test_logits + bias).argmax(axis=1), n=10000, seed=42)
        output[name] = {
            "models": names,
            "valid_tuned": float(valid_tuned),
            "bias": np.round(bias, 3).tolist(),
            "test_raw": raw,
            "test_tuned": tuned,
            "bootstrap_ci": ci,
        }
        expected_f1 = expected[name]["test_tuned"]["macro_f1"]
        if abs(tuned["macro_f1"] - expected_f1) >= 1e-6:
            raise RuntimeError(
                f"{name}: tuned test macro-F1 {tuned['macro_f1']!r} does not "
                f"match frozen {expected_f1!r}"
            )
        print(
            name,
            "valid_tuned", round(valid_tuned, 5),
            "test_raw", round(raw["macro_f1"], 5),
            "test_tuned", round(tuned["macro_f1"], 5),
            "accuracy", round(tuned["accuracy"], 5),
            "bias", output[name]["bias"],
        )

    (METRICS / "audit_current.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("saved", METRICS / "audit_current.json")


if __name__ == "__main__":
    main()
