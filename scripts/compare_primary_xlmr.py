#!/usr/bin/env python3
"""Compare the primary best-by-valid ensemble with XLM-R baselines.

All class-bias values are selected on validation only.  The output is used in
the report and contains no review text.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import ensemble_logits, load_model_arrays
from kazsandra.metrics import (
    bootstrap_ci,
    macro_f1,
    paired_bootstrap,
    paired_group_bootstrap,
    report,
    tune_bias,
)

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
PRIMARY = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
N_BOOTSTRAP = 10_000
SEED = 42


def main() -> None:
    arrays = {
        name: {
            split: load_model_arrays(LOGITS, name, split)
            for split in ("valid", "test")
        }
        for name in ("base", "xlmr_repro", "no_weights")
    }
    # Build the primary ensemble from its five Phase 1 members.
    primary_valid = ensemble_logits(
        {
            name: {
                split: load_model_arrays(LOGITS, name, split)
                for split in ("valid", "test")
            }
            for name in PRIMARY
        },
        PRIMARY,
        "valid",
    )
    primary_test = ensemble_logits(
        {
            name: {
                split: load_model_arrays(LOGITS, name, split)
                for split in ("valid", "test")
            }
            for name in PRIMARY
        },
        PRIMARY,
        "test",
    )

    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    splits = load_splits(ROOT / "data")
    test_frame = add_normalized(splits["test"])
    groups = test_frame["norm"].to_numpy()
    if not np.array_equal(test_frame["label"].to_numpy(), test_labels):
        raise ValueError("test CSV labels and saved labels are not aligned")
    primary_bias, primary_valid_score = tune_bias(valid_labels, primary_valid)
    primary_pred = (primary_test + primary_bias).argmax(axis=1)

    output: dict = {
        "rows": int(len(test_labels)),
        "bootstrap": {"n": N_BOOTSTRAP, "seed": SEED},
        "primary": {
            "valid_macro_f1_tuned": float(primary_valid_score),
            "bias": primary_bias.tolist(),
            "test_raw": report(test_labels, primary_test.argmax(axis=1)),
            "test_tuned": report(test_labels, primary_pred),
        },
        "baselines": {},
        "paired": {},
    }

    for name in ("base", "xlmr_repro", "no_weights"):
        valid_logits = arrays[name]["valid"]["logits"]
        test_logits = arrays[name]["test"]["logits"]
        bias, valid_score = tune_bias(valid_labels, valid_logits)
        pred = (test_logits + bias).argmax(axis=1)
        output["baselines"][name] = {
            "valid_macro_f1_tuned": float(valid_score),
            "bias": bias.tolist(),
            "test_raw": report(test_labels, test_logits.argmax(axis=1)),
            "test_tuned": report(test_labels, pred),
        }
        output["paired"][f"primary_minus_{name}"] = {
            **paired_group_bootstrap(
                test_labels, primary_pred, pred, groups, n=N_BOOTSTRAP, seed=SEED
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "method": "paired_group_bootstrap",
        }

    output["primary_ci"] = {
        **bootstrap_ci(test_labels, primary_pred, n=N_BOOTSTRAP, seed=SEED),
        "n": N_BOOTSTRAP,
        "seed": SEED,
    }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "primary_vs_xlmr.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)
    print("primary", macro_f1(test_labels, primary_pred))
    for key, value in output["paired"].items():
        print(key, value["delta"], value["low"], value["high"])


if __name__ == "__main__":
    main()
