#!/usr/bin/env python3
"""Evaluate Phase 2 models and ensembles from saved logits.

The official benchmark is unchanged.  Phase 2 results are reported separately
and are marked as exploratory until the final method is frozen.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS
from kazsandra.ensemble import (
    MODELS,
    threshold_bce_logits_to_class_logits,
    ensemble_logits,
    load_model_arrays,
    probabilities_to_logits,
    weighted_probabilities,
)
from kazsandra.metrics import bootstrap_ci, paired_bootstrap, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"

PHASE2_MODELS = {
    "xlmr_repro": "xlmr_repro",
    "kaz_roberta": "kaz_roberta",
    "kazbert": "kazbert",
    "corn": "corn",
}

COMBOS = {
    "all6": list(MODELS),
    "all6_plus_xlmr_repro": list(MODELS) + ["xlmr_repro"],
    "all6_plus_kaz_roberta": list(MODELS) + ["kaz_roberta"],
    "all6_plus_kazbert": list(MODELS) + ["kazbert"],
    "all6_plus_corn": list(MODELS) + ["corn"],
    "all6_plus_xlmr_kazbert": list(MODELS) + ["xlmr_repro", "kazbert"],
    "all6_plus_all_phase2": list(MODELS) + list(PHASE2_MODELS),
}

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 42

# Validation-selected weighted ensemble.  We keep Phase 1 as one group,
# then weight the official XLM-R reproduction and KazBERT separately.
WEIGHTED_NAMES = list(MODELS) + ["xlmr_repro", "kazbert"]
WEIGHTED_WEIGHTS = [0.5] * len(MODELS) + [1.25, 2.0]


def load_phase2_arrays() -> dict:
    arrays: dict = {name: {} for name in PHASE2_MODELS}
    for name, prefix in PHASE2_MODELS.items():
        for split in ("valid", "test"):
            logits = np.load(LOGITS / f"{prefix}_{split}_logits.npy")
            labels = np.load(LOGITS / f"{prefix}_{split}_labels.npy")
            if name == "corn":
                logits = threshold_bce_logits_to_class_logits(logits)
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(f"{name}/{split}: expected five-class logits")
            if len(labels) != len(logits):
                raise ValueError(f"{name}/{split}: labels/logits length mismatch")
            arrays[name][split] = {"logits": logits, "labels": labels}
    return arrays


def validate_arrays(arrays: dict) -> None:
    base = arrays["base"]
    for split in ("valid", "test"):
        if len(base[split]["labels"]) != OFFICIAL_ROWS[split]:
            raise ValueError(
                f"base/{split}: expected {OFFICIAL_ROWS[split]} labels, "
                f"got {len(base[split]['labels'])}"
            )
    for model, splits in arrays.items():
        for split in ("valid", "test"):
            if not np.array_equal(splits[split]["labels"], base[split]["labels"]):
                raise RuntimeError(
                    f"{model}/{split}: labels do not match the base model"
                )


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    arrays.update(load_phase2_arrays())
    validate_arrays(arrays)

    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    output: dict = {
        "protocol": {
            "primary_metric": "macro_f1",
            "test_rows": int(len(test_labels)),
            "selection": "class bias tuned on validation only",
            "phase": "phase2_exploratory",
        },
        "standalone": {},
        "ensembles": {},
        "bootstrap": {},
    }

    for name in PHASE2_MODELS:
        valid_logits = arrays[name]["valid"]["logits"]
        test_logits = arrays[name]["test"]["logits"]
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        valid_pred = (valid_logits + bias).argmax(axis=1)
        test_pred = (test_logits + bias).argmax(axis=1)
        output["standalone"][name] = {
            "valid_raw": report(valid_labels, valid_logits.argmax(axis=1)),
            "valid_tuned": report(valid_labels, valid_pred),
            "test_raw": report(test_labels, test_logits.argmax(axis=1)),
            "test_tuned": report(test_labels, test_pred),
            "valid_macro_f1_tuned": float(valid_tuned),
            "bias": bias.tolist(),
        }
        print(
            name,
            "valid", round(valid_tuned, 5),
            "test", round(output["standalone"][name]["test_tuned"]["macro_f1"], 5),
        )

    for name, names in COMBOS.items():
        valid_logits = ensemble_logits(arrays, names, "valid")
        test_logits = ensemble_logits(arrays, names, "test")
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        test_pred = (test_logits + bias).argmax(axis=1)
        output["ensembles"][name] = {
            "models": names,
            "valid_macro_f1_tuned": float(valid_tuned),
            "bias": bias.tolist(),
            "test_raw": report(test_labels, test_logits.argmax(axis=1)),
            "test_tuned": report(test_labels, test_pred),
        }
        print(
            name,
            "valid", round(valid_tuned, 5),
            "test", round(output["ensembles"][name]["test_tuned"]["macro_f1"], 5),
        )

    weighted_valid_logits = probabilities_to_logits(
        weighted_probabilities(
            [arrays[name]["valid"]["logits"] for name in WEIGHTED_NAMES],
            WEIGHTED_WEIGHTS,
        )
    )
    weighted_test_logits = probabilities_to_logits(
        weighted_probabilities(
            [arrays[name]["test"]["logits"] for name in WEIGHTED_NAMES],
            WEIGHTED_WEIGHTS,
        )
    )
    weighted_bias, weighted_valid = tune_bias(valid_labels, weighted_valid_logits)
    weighted_test_pred = (weighted_test_logits + weighted_bias).argmax(axis=1)
    output["weighted"] = {
        "models": WEIGHTED_NAMES,
        "weights": WEIGHTED_WEIGHTS,
        "valid_macro_f1_tuned": float(weighted_valid),
        "bias": weighted_bias.tolist(),
        "test_raw": report(test_labels, weighted_test_logits.argmax(axis=1)),
        "test_tuned": report(test_labels, weighted_test_pred),
    }
    print(
        "weighted",
        "valid", round(weighted_valid, 5),
        "test", round(output["weighted"]["test_tuned"]["macro_f1"], 5),
    )

    all6_pred = (
        ensemble_logits(arrays, list(MODELS), "test")
        + np.array(output["ensembles"]["all6"]["bias"])
    ).argmax(axis=1)
    selected = "weighted_all6_xlmr_kazbert"
    selected_pred = weighted_test_pred
    output["bootstrap"] = {
        "all6_ci": {
            **bootstrap_ci(test_labels, all6_pred, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
        "selected_ci": {
            **bootstrap_ci(
                test_labels, selected_pred, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
            ),
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
        "paired_selected_minus_all6": {
            **paired_bootstrap(
                test_labels,
                selected_pred,
                all6_pred,
                n=BOOTSTRAP_N,
                seed=BOOTSTRAP_SEED,
            ),
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
        "selected_combo": selected,
    }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "phase2_ensemble.json"
    if os.environ.get("KAZSANDRA_PHASE2_TARGET"):
        target = Path(os.environ["KAZSANDRA_PHASE2_TARGET"])
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)


if __name__ == "__main__":
    main()
