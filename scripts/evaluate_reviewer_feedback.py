#!/usr/bin/env python3
"""Paired comparison of the primary Phase 1 ensemble with XLM-R baselines.

All class-bias vectors are fitted on validation only. Test labels are used
only for the final paired evaluation. The official-recipe XLM-R run has a
different training recipe; the Phase 1 base XLM-R is the matched training
configuration comparator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.constants import OFFICIAL_ROWS
from kazsandra.ensemble import ensemble_logits, load_model_arrays
from kazsandra.metrics import paired_bootstrap, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"

PRIMARY_MODELS = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
COMPARATORS = {
    "xlmr_base_phase1": ["base"],
    "xlmr_official_recipe_phase2": ["xlmr_repro"],
}
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42


def main() -> None:
    names = sorted(set(PRIMARY_MODELS + ["xlmr_repro"]))
    arrays = {
        name: {
            split: load_model_arrays(LOGITS, name, split)
            for split in ("valid", "test")
        }
        for name in names
    }
    reference_labels = arrays["base"]["test"]["labels"]
    for split in ("valid", "test"):
        expected = OFFICIAL_ROWS[split]
        if len(arrays["base"][split]["labels"]) != expected:
            raise ValueError(f"{split}: expected {expected} official rows")
        for name in names:
            if not np.array_equal(
                arrays[name][split]["labels"], arrays["base"][split]["labels"]
            ):
                raise ValueError(f"{name}/{split}: labels are not aligned")

    valid_labels = arrays["base"]["valid"]["labels"]
    output = {
        "protocol": {
            "primary_ensemble": "best_by_valid",
            "primary_models": PRIMARY_MODELS,
            "test_rows": int(len(reference_labels)),
            "bias_fit_split": "valid",
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "note": (
                "All models use the same validation-only class-bias calibration "
                "and the same official test rows. The Phase 1 base XLM-R shares "
                "the Phase 1 training recipe; the Phase 2 official-recipe XLM-R "
                "uses a different training recipe and is an external comparator."
            ),
        },
        "models": {},
        "paired_comparisons": {},
    }

    primary_valid = ensemble_logits(arrays, PRIMARY_MODELS, "valid")
    primary_test = ensemble_logits(arrays, PRIMARY_MODELS, "test")
    primary_bias, primary_valid_score = tune_bias(valid_labels, primary_valid)
    primary_raw_pred = primary_test.argmax(axis=1)
    primary_pred = (primary_test + primary_bias).argmax(axis=1)
    output["models"]["best_by_valid"] = {
        "valid_macro_f1_calibrated": float(primary_valid_score),
        "test_raw": report(reference_labels, primary_raw_pred),
        "test_calibrated": report(reference_labels, primary_pred),
        "bias": primary_bias.tolist(),
    }

    for comparator, model_names in COMPARATORS.items():
        valid_logits = ensemble_logits(arrays, model_names, "valid")
        test_logits = ensemble_logits(arrays, model_names, "test")
        bias, valid_score = tune_bias(valid_labels, valid_logits)
        raw_pred = test_logits.argmax(axis=1)
        pred = (test_logits + bias).argmax(axis=1)
        output["models"][comparator] = {
            "valid_macro_f1_calibrated": float(valid_score),
            "test_raw": report(reference_labels, raw_pred),
            "test_calibrated": report(reference_labels, pred),
            "bias": bias.tolist(),
        }
        output["paired_comparisons"][comparator] = {
            "calibrated_primary_minus_comparator": {
                **paired_bootstrap(
                    reference_labels,
                    primary_pred,
                    pred,
                    n=BOOTSTRAP_N,
                    seed=BOOTSTRAP_SEED,
                ),
                "n": BOOTSTRAP_N,
                "seed": BOOTSTRAP_SEED,
            },
            "raw_primary_minus_comparator": {
                **paired_bootstrap(
                    reference_labels,
                    primary_raw_pred,
                    raw_pred,
                    n=BOOTSTRAP_N,
                    seed=BOOTSTRAP_SEED,
                ),
                "n": BOOTSTRAP_N,
                "seed": BOOTSTRAP_SEED,
            },
        }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "reviewer_comparison.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("saved", target)
    for name, result in output["models"].items():
        print(
            name,
            "raw", round(result["test_raw"]["macro_f1"], 5),
            "calibrated", round(result["test_calibrated"]["macro_f1"], 5),
        )
    for name, result in output["paired_comparisons"].items():
        print(name, result["calibrated_primary_minus_comparator"])


if __name__ == "__main__":
    main()
