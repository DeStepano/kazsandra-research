import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_new_phase1_ensemble.py"
    spec = importlib.util.spec_from_file_location("evaluate_new_phase1_ensemble_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_pool(root, n=30, mismatch=False):
    rng = np.random.default_rng(11)
    for name in ("base", "seed_123", "seed_2024", "mbert", "no_weights", "mdeberta"):
        directory = root / name
        directory.mkdir(parents=True)
        for split in ("valid", "test"):
            labels = np.tile(np.arange(5), n // 5)
            if mismatch and name == "mdeberta" and split == "test":
                labels = (labels + 1) % 5
            logits = rng.normal(size=(len(labels), 5))
            np.save(directory / f"{split}_labels.npy", labels)
            np.save(directory / f"{split}_logits.npy", logits)


def test_fresh_pool_outputs_primary_and_all6(tmp_path):
    module = _load_module()
    _write_pool(tmp_path)
    arrays = module.load_checkpoint_arrays(tmp_path)
    output = module.evaluate_pool(arrays)
    assert set(output["ensembles"]) == {"primary", "all6"}
    assert output["ensembles"]["primary"]["models"] == module.PRIMARY
    assert output["ensembles"]["all6"]["models"] == module.ORDER
    assert len(output["ensembles"]["primary"]["bias"]) == 5
    assert output["ensembles"]["primary"]["valid_tuned"]["macro_f1"] > 0.0
    assert output["ensembles"]["all6"]["test_tuned"]["macro_f1"] > 0.0


def test_fresh_pool_rejects_misaligned_labels(tmp_path):
    module = _load_module()
    _write_pool(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="labels and row order"):
        module.load_checkpoint_arrays(tmp_path)
