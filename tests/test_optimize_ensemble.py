import importlib.util
from pathlib import Path

import numpy as np


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "optimize_ensemble.py"
    spec = importlib.util.spec_from_file_location("optimize_ensemble_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toy_data():
    rng = np.random.default_rng(7)
    n_valid, n_test, n_models, n_classes = 50, 20, 3, 5
    valid_labels = np.tile(np.arange(n_classes), n_valid // n_classes)
    test_labels = np.tile(np.arange(n_classes), n_test // n_classes)
    valid_logits = rng.normal(size=(n_valid, n_models, n_classes))
    test_logits = rng.normal(size=(n_test, n_models, n_classes))
    # Make the signal non-trivial but keep all five classes present.
    valid_logits[np.arange(n_valid), :, valid_labels] += 0.7
    test_logits[np.arange(n_test), :, test_labels] += 0.7
    return valid_logits, valid_labels, test_logits, test_labels


def test_fit_and_evaluate_fits_bias_on_validation_only():
    module = _load_module()
    valid_logits, valid_labels, test_logits, test_labels = _toy_data()
    weights = module.normalize([0.5, 0.3, 0.2])
    first = module.fit_and_evaluate(
        valid_logits, valid_labels, test_logits, test_labels, weights, "probability"
    )
    altered_labels = (test_labels + 1) % 5
    second = module.fit_and_evaluate(
        valid_logits, valid_labels, test_logits, altered_labels, weights, "probability"
    )

    assert np.array_equal(first["bias"], second["bias"])
    assert np.array_equal(first["test_predictions"], second["test_predictions"])
    assert first["test"]["tuned"]["confusion"] != second["test"]["tuned"]["confusion"]
    assert first["test"]["tuned"]["macro_f1"] != second["test"]["tuned"]["macro_f1"]
