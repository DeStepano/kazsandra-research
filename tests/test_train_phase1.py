import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _load_train_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_phase1.py"
    spec = importlib.util.spec_from_file_location("train_phase1_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _Model(torch.nn.Module):
    def forward(self, input_ids=None, attention_mask=None):
        return _Output(torch.tensor(
            [[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.4, 0.3, 0.2, 0.1]],
            dtype=torch.float32,
        ))


def test_evaluate_accepts_tensor_dataset_tuple_batches():
    module = _load_train_module()
    loader = [
        (
            torch.zeros((2, 3), dtype=torch.long),
            torch.ones((2, 3), dtype=torch.long),
            torch.tensor([0, 4], dtype=torch.long),
        )
    ]

    logits, labels = module.evaluate(_Model(), loader, torch.device("cpu"))

    assert logits.shape == (2, 5)
    assert np.array_equal(labels, np.array([0, 4]))
