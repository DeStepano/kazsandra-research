from pathlib import Path

import numpy as np
import pytest

from kazsandra.ensemble import threshold_bce_logits_to_class_logits
from kazsandra.phase4_data import load_manifest, load_validation_arrays

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "configs" / "phase4_models.yaml"


def _identity_manifest():
    return {
        "models": {
            "base": {"block": "phase1", "prefix": "base", "conversion": "identity"}
        }
    }


def _threshold_manifest():
    return {
        "models": {
            "threshold_bce": {
                "block": "phase2",
                "prefix": "corn",
                "conversion": "threshold_bce",
            }
        }
    }


def _save(tmp_path, prefix, logits, labels):
    np.save(tmp_path / f"{prefix}_valid_logits.npy", logits)
    np.save(tmp_path / f"{prefix}_valid_labels.npy", labels)


def test_load_manifest_parses_checked_in_config():
    manifest = load_manifest(MANIFEST_PATH)

    assert len(manifest["models"]) == 16
    assert manifest["models"]["base"] == {
        "block": "phase1",
        "prefix": "base",
        "conversion": "identity",
    }
    assert manifest["models"]["threshold_bce"] == {
        "block": "phase2",
        "prefix": "corn",
        "conversion": "threshold_bce",
    }
    assert {spec["block"] for spec in manifest["models"].values()} == {
        "phase1",
        "repro",
        "kazakh",
        "phase2",
        "extra",
    }


@pytest.mark.parametrize("content", ["", "models:\n", "models: {}\n", "- one\n"])
def test_load_manifest_rejects_empty_or_invalid_yaml(tmp_path, content):
    path = tmp_path / "manifest.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="models"):
        load_manifest(path)


def test_loader_accepts_valid_arrays(tmp_path):
    logits = np.arange(10, dtype=np.float64).reshape(2, 5) / 10
    labels = np.array([0, 4])
    _save(tmp_path, "base", logits, labels)

    arrays = load_validation_arrays(_identity_manifest(), tmp_path, labels)

    assert set(arrays) == {"base"}
    np.testing.assert_array_equal(arrays["base"]["logits"], logits)
    np.testing.assert_array_equal(arrays["base"]["labels"], labels)
    assert arrays["base"]["block"] == "phase1"


def test_loader_converts_threshold_bce_logits(tmp_path):
    raw = np.array([[2.0, 1.0, 0.0, -1.0], [-2.0, 0.5, 0.5, 2.0]])
    labels = np.array([1, 4])
    _save(tmp_path, "corn", raw, labels)

    arrays = load_validation_arrays(_threshold_manifest(), tmp_path, labels)

    expected = threshold_bce_logits_to_class_logits(raw)
    assert arrays["threshold_bce"]["logits"].shape == (2, 5)
    np.testing.assert_allclose(arrays["threshold_bce"]["logits"], expected)


def test_loader_rejects_infinite_threshold_bce_logits(tmp_path):
    raw = np.zeros((2, 4))
    raw[0, 0] = np.inf
    labels = np.array([0, 1])
    _save(tmp_path, "corn", raw, labels)

    with pytest.raises(ValueError, match="non-finite"):
        load_validation_arrays(_threshold_manifest(), tmp_path, labels)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_loader_rejects_non_finite_logits(tmp_path, bad):
    logits = np.zeros((2, 5))
    logits[0, 0] = bad
    labels = np.array([0, 1])
    _save(tmp_path, "base", logits, labels)

    with pytest.raises(ValueError, match="non-finite"):
        load_validation_arrays(_identity_manifest(), tmp_path, labels)


def test_loader_rejects_label_mismatch(tmp_path):
    np.save(tmp_path / "base_valid_logits.npy", np.zeros((2, 5)))
    np.save(tmp_path / "base_valid_labels.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="labels"):
        load_validation_arrays(_identity_manifest(), tmp_path, np.array([0, 0]))


def test_loader_rejects_bad_shape(tmp_path):
    np.save(tmp_path / "base_valid_logits.npy", np.zeros((2, 4)))
    np.save(tmp_path / "base_valid_labels.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="5-class"):
        load_validation_arrays(_identity_manifest(), tmp_path, np.array([0, 1]))
