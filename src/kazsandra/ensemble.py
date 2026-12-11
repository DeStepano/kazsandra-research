"""Softmax ensembles and saved-logit loading."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from kazsandra.constants import NUM_CLASSES

MODELS = {
    "base": "base",
    "seed_123": "seed_123",
    "seed_2024": "seed_2024",
    "mbert": "mbert",
    "no_weights": "no_weights",
    "mdeberta": "mdeberta_base_ce",
}


def softmax(logits) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def average_probabilities(logits_list) -> np.ndarray:
    if not logits_list:
        raise ValueError("at least one logits array is required")
    return np.mean([softmax(item) for item in logits_list], axis=0)


def enumerate_subsets(names: list[str]) -> list[tuple[str, ...]]:
    return [
        subset
        for size in range(1, len(names) + 1)
        for subset in combinations(names, size)
    ]


def average_temperature_probabilities(logits_list, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not logits_list:
        raise ValueError("at least one logits array is required")
    return np.mean(
        [softmax(np.asarray(item, dtype=np.float64) / float(temperature))
         for item in logits_list],
        axis=0,
    )


def validate_probabilities(probabilities) -> None:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES:
        raise ValueError(f"probabilities must have shape (n, {NUM_CLASSES})")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("probabilities must sum to one")


def weighted_probabilities(logits_list, weights) -> np.ndarray:
    if len(logits_list) != len(weights):
        raise ValueError("one weight per logits array is required")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")
    if weights.sum() <= 0:
        raise ValueError("weights must sum to a positive value")
    weights = weights / weights.sum()
    probabilities = [softmax(item) for item in logits_list]
    return np.sum(
        [weight * probability for weight, probability in zip(weights, probabilities)],
        axis=0,
    )


def temperature_scale(logits, temperature: float) -> np.ndarray:
    """Return temperature-scaled logits, not probabilities.

    Apply :func:`softmax` to the result to obtain a calibrated distribution.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return np.asarray(logits, dtype=np.float64) / float(temperature)


def probabilities_to_logits(probabilities) -> np.ndarray:
    return np.log(np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0))


def corn_logits_to_class_logits(logits) -> np.ndarray:
    """Reconstruct five-class logits from independent cumulative-threshold BCE outputs.

    This is a heuristic conversion, not the formal CORN decoder: sigmoid
    probabilities are made monotone before differencing because independently
    trained thresholds can cross. The historical function name is retained
    for compatibility with existing evaluation scripts and saved artifacts.
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES - 1:
        raise ValueError(
            f"legacy CORN-named threshold logits must have shape (n, {NUM_CLASSES - 1}), "
            f"got {values.shape}"
        )
    cumulative = 1.0 / (1.0 + np.exp(-values))
    cumulative = np.minimum.accumulate(cumulative, axis=1)
    classes = np.empty((len(values), NUM_CLASSES), dtype=np.float64)
    classes[:, 0] = 1.0 - cumulative[:, 0]
    classes[:, 1] = cumulative[:, 0] - cumulative[:, 1]
    classes[:, 2] = cumulative[:, 1] - cumulative[:, 2]
    classes[:, 3] = cumulative[:, 2] - cumulative[:, 3]
    classes[:, 4] = cumulative[:, 3]
    classes = np.clip(classes, 1e-12, 1.0)
    classes = classes / classes.sum(axis=1, keepdims=True)
    return np.log(classes)


# Preferred descriptive name. The old alias is kept for existing artifact names
# and downstream notebooks that still import corn_logits_to_class_logits.
threshold_bce_logits_to_class_logits = corn_logits_to_class_logits


def load_model_arrays(results_dir: str | Path, model: str, split: str) -> dict:
    root = Path(results_dir)
    prefix = MODELS.get(model, model)
    logits = np.load(root / f"{prefix}_{split}_logits.npy")
    labels = np.load(root / f"{prefix}_{split}_labels.npy")
    if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(f"{model}/{split}: expected {NUM_CLASSES}-class logits")
    if len(labels) != len(logits):
        raise ValueError(f"{model}/{split}: labels/logits length mismatch")
    return {"logits": logits, "labels": labels}


def ensemble_logits(
    arrays: dict[str, dict[str, np.ndarray]],
    names: list[str],
    split: str,
) -> np.ndarray:
    return probabilities_to_logits(
        average_probabilities([arrays[name][split]["logits"] for name in names])
    )


def load_expected(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
