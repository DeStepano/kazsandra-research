#!/usr/bin/env python3
"""Evaluate a freshly trained Phase 1 pool from checkpoint outputs.

This script reads only ``<checkpoint-root>/<model>/{valid,test}_{logits,labels}.npy``
written by ``train_phase1.py`` and ``evaluate_phase1_checkpoints.py``.  It never
reads the historical flat files under ``results/logits/``.  Test evaluation uses
a class bias fitted on validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kazsandra.metrics import report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["base", "seed_123", "seed_2024", "mbert", "no_weights", "mdeberta"]
PRIMARY = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
ENSEMBLES = {"primary": PRIMARY, "all6": ORDER}
NUM_CLASSES = 5


def softmax(logits) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def average_logits(logits_list) -> np.ndarray:
    probabilities = np.mean([softmax(item) for item in logits_list], axis=0)
    return np.log(np.clip(probabilities, 1e-12, 1.0))


def load_checkpoint_arrays(root: Path) -> dict:
    arrays = {}
    for name in ORDER:
        arrays[name] = {}
        for split in ("valid", "test"):
            model_root = root / name
            logits = np.load(model_root / f"{split}_logits.npy")
            labels = np.load(model_root / f"{split}_labels.npy")
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(
                    f"{name}/{split}: expected {NUM_CLASSES}-class logits, got {logits.shape}"
                )
            if len(labels) != len(logits):
                raise ValueError(f"{name}/{split}: labels/logits length mismatch")
            if not np.isfinite(logits).all():
                raise ValueError(f"{name}/{split}: non-finite logits")
            arrays[name][split] = {"logits": logits, "labels": labels}
    for name in ORDER:
        for split in ("valid", "test"):
            if not np.array_equal(arrays[name][split]["labels"], arrays["base"][split]["labels"]):
                raise ValueError(
                    f"{name}/{split}: labels and row order do not match base; "
                    "re-run evaluation with shuffle=False"
                )
    return arrays


def evaluate_pool(arrays: dict) -> dict:
    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    output = {
        "protocol": {
            "source": "fresh checkpoint outputs; does not read results/logits",
            "bias": "class bias fitted on validation only and fixed for test",
            "models": ORDER,
        },
        "ensembles": {},
    }
    for ensemble, names in ENSEMBLES.items():
        valid_logits = average_logits([arrays[name]["valid"]["logits"] for name in names])
        test_logits = average_logits([arrays[name]["test"]["logits"] for name in names])
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        output["ensembles"][ensemble] = {
            "models": names,
            "bias": bias.tolist(),
            "valid_raw": report(valid_labels, valid_logits.argmax(axis=1)),
            "valid_tuned": report(valid_labels, (valid_logits + bias).argmax(axis=1)),
            "valid_macro_f1_tuned": float(valid_tuned),
            "test_raw": report(test_labels, test_logits.argmax(axis=1)),
            "test_tuned": report(test_labels, (test_logits + bias).argmax(axis=1)),
        }
        print(
            ensemble,
            "valid", round(valid_tuned, 6),
            "test raw", round(output["ensembles"][ensemble]["test_raw"]["macro_f1"], 6),
            "test tuned", round(output["ensembles"][ensemble]["test_tuned"]["macro_f1"], 6),
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "results" / "metrics" / "new_phase1_ensemble.json"))
    args = parser.parse_args()
    arrays = load_checkpoint_arrays(Path(args.checkpoint_root))
    output = evaluate_pool(arrays)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("saved", target)


if __name__ == "__main__":
    main()
