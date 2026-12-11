#!/usr/bin/env python3
"""Evaluate the new MLM/sqrt models alone and in ensembles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.ensemble import MODELS, ensemble_logits, load_model_arrays
from kazsandra.metrics import (
    bootstrap_ci,
    macro_f1,
    paired_bootstrap,
    report,
    tune_bias,
)

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"

NEW_MODELS = {
    "xlmr_mlm": "xlmr_mlm",
    "xlmr_sqrt": "xlmr_sqrt",
    "xlmr_repro": "xlmr_repro",
    "kazbert": "kazbert",
}

COMBOS = {
    "all6": list(MODELS),
    "all6_plus_sqrt": list(MODELS) + ["xlmr_sqrt"],
    "all6_plus_mlm": list(MODELS) + ["xlmr_mlm"],
    "all6_plus_sqrt_mlm": list(MODELS) + ["xlmr_sqrt", "xlmr_mlm"],
    "all6_plus_sqrt_mlm_repro": list(MODELS)
    + ["xlmr_sqrt", "xlmr_mlm", "xlmr_repro"],
    "all6_plus_sqrt_mlm_repro_kazbert": list(MODELS)
    + ["xlmr_sqrt", "xlmr_mlm", "xlmr_repro", "kazbert"],
}

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 42


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    for name, prefix in NEW_MODELS.items():
        arrays[name] = {
            split: {
                "logits": np.load(LOGITS / f"{prefix}_{split}_logits.npy"),
                "labels": np.load(LOGITS / f"{prefix}_{split}_labels.npy"),
            }
            for split in ("valid", "test")
        }
    base = arrays["base"]
    for model, splits in arrays.items():
        for split in ("valid", "test"):
            if not np.array_equal(splits[split]["labels"], base[split]["labels"]):
                raise RuntimeError(f"{model}/{split}: labels do not match base")
    valid_labels = base["valid"]["labels"]
    test_labels = base["test"]["labels"]
    output: dict = {"models": {}, "ensembles": {}, "bootstrap": {}}
    for name in NEW_MODELS:
        logits = arrays[name]["test"]["logits"]
        valid_logits = arrays[name]["valid"]["logits"]
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        output["models"][name] = {
            "valid_raw": report(valid_labels, valid_logits.argmax(1)),
            "valid_tuned": report(valid_labels, (valid_logits + bias).argmax(1)),
            "test_raw": report(test_labels, logits.argmax(1)),
            "test_tuned": report(test_labels, (logits + bias).argmax(1)),
            "valid_macro_f1_tuned": float(valid_tuned),
            "bias": bias.tolist(),
        }
    predictions = {}
    for name, names in COMBOS.items():
        valid_logits = ensemble_logits(arrays, names, "valid")
        test_logits = ensemble_logits(arrays, names, "test")
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        pred = (test_logits + bias).argmax(1)
        predictions[name] = pred
        output["ensembles"][name] = {
            "models": names,
            "valid_macro_f1_tuned": float(valid_tuned),
            "bias": bias.tolist(),
            "test_raw": report(test_labels, test_logits.argmax(1)),
            "test_tuned": report(test_labels, pred),
        }
        print(
            name,
            "valid", round(valid_tuned, 6),
            "test", round(macro_f1(test_labels, pred), 6),
        )
    selected = "all6_plus_sqrt_mlm_repro"
    output["bootstrap"] = {
        "selected": selected,
        "selected_ci": {
            **bootstrap_ci(
                test_labels, predictions[selected], n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
            ),
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
        "paired_selected_minus_all6": {
            **paired_bootstrap(
                test_labels,
                predictions[selected],
                predictions["all6"],
                n=BOOTSTRAP_N,
                seed=BOOTSTRAP_SEED,
            ),
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "new_models_ensemble.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)


if __name__ == "__main__":
    main()
