import numpy as np
import pytest

from kazsandra.phase4_data import load_manifest, load_validation_arrays


def test_loader_rejects_label_mismatch(tmp_path):
    manifest = {"models": {"base": {"block": "phase1", "prefix": "base", "conversion": "identity"}}}
    np.save(tmp_path / "base_valid_logits.npy", np.zeros((2, 5)))
    np.save(tmp_path / "base_valid_labels.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="labels"):
        load_validation_arrays(manifest, tmp_path, np.array([0, 0]))


def test_loader_rejects_bad_shape(tmp_path):
    manifest = {"models": {"base": {"block": "phase1", "prefix": "base", "conversion": "identity"}}}
    np.save(tmp_path / "base_valid_logits.npy", np.zeros((2, 4)))
    np.save(tmp_path / "base_valid_labels.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="5-class"):
        load_validation_arrays(manifest, tmp_path, np.array([0, 1]))
