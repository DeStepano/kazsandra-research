from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from kazsandra.ensemble import (
    corn_logits_to_class_logits,
    softmax,
    validate_probabilities,
)
from kazsandra.constants import NUM_CLASSES


def load_manifest(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if "models" not in data or not data["models"]:
        raise ValueError("manifest must contain a non-empty models mapping")
    return data


def load_validation_arrays(manifest: dict, logits_dir: str | Path, base_labels) -> dict:
    root = Path(logits_dir)
    base_labels = np.asarray(base_labels, dtype=np.int64)
    arrays: dict = {}
    for name, spec in manifest["models"].items():
        prefix = spec["prefix"]
        logits = np.load(root / f"{prefix}_valid_logits.npy")
        labels = np.load(root / f"{prefix}_valid_labels.npy")
        if spec.get("conversion") == "threshold_bce":
            logits = corn_logits_to_class_logits(logits)
        if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
            raise ValueError(f"{name}: expected 5-class logits")
        if len(labels) != len(logits) or not np.array_equal(labels, base_labels):
            raise ValueError(f"{name}: labels do not match base labels")
        if not np.isfinite(logits).all():
            raise ValueError(f"{name}: non-finite logits")
        validate_probabilities(softmax(logits))
        arrays[name] = {"logits": logits, "labels": labels, "block": spec["block"]}
    return arrays
