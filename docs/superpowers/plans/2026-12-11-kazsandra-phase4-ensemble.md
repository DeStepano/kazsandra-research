# Phase 4 Nested Exhaustive Ensemble Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a leakage-safe nested group-CV search over already trained KazSAnDRA ensembles, fix the bias-calibration bug, and evaluate one frozen candidate on the official test as an exploratory result.

**Architecture:** New Phase 4 code loads saved validation logits only, builds group-aware folds, exhaustively screens equal-weight subsets, selects a shortlist with inner OOF bias calibration, evaluates the selected procedure on outer holds, and writes a frozen selection artifact. A separate command evaluates the frozen selection on test. No model training is performed.

**Tech Stack:** Python 3.10+, NumPy, scikit-learn `StratifiedGroupKFold`, PyYAML, pytest. Existing `kazsandra` package and `results/logits` arrays.

## Global Constraints

- Official validation/test size: 17,516 rows; five classes; class IDs 0–4 map to ratings 1–5.
- Primary metric: macro-F1; test is descriptive/exploratory only.
- Test logits are never loaded in `nested-cv` or `final-valid-selection`.
- All selection, bias fitting, temperatures, and weights use validation data only.
- Group ID = factorized normalized review text; no group may cross a fold.
- Fixed reference: `all6` = `base, seed_123, seed_2024, mbert, no_weights, mdeberta_base_ce`, equal soft voting.
- `best-by-valid` is historical only and must not enter the Phase 4 pool.
- The old tuned all6 0.41630 is provisional until `tune_bias` is fixed and recalibrated; raw 0.40347 is unaffected.
- Published reference 0.39 is rounded; no confirmed SotA claim over it.
- No raw review text, model weights, or Kaggle credentials in artifacts.
- Deterministic seeds: folds 42/2026, bootstrap 42, 10,000 bootstrap replicates.
- Every task ends with a focused test run and a commit.

---

### Task 1: Fix `tune_bias` sequential coordinate descent

**Files:**
- Modify: `src/kazsandra/metrics.py:77-120`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `macro_f1(y_true, y_pred, num_classes)`.
- Produces: `tune_bias(y_true, logits, rounds=4, grid=np.arange(-2.0,2.01,0.1), num_classes=NUM_CLASSES) -> tuple[np.ndarray, float]` with the same signature; selected coordinate updates are applied immediately.

- [ ] **Step 1: Add a failing regression test**

Add to `tests/test_metrics.py`:

```python
def _sequential_reference(y_true, logits, rounds, grid, num_classes=5):
    bias = np.zeros(logits.shape[1], dtype=np.float64)
    best = macro_f1(y_true, logits.argmax(axis=1), num_classes)
    for _ in range(rounds):
        for c in range(num_classes):
            base = bias[c]
            local_best = best
            local_bias = bias.copy()
            for delta in grid:
                candidate = bias.copy()
                candidate[c] = base + float(delta)
                score = macro_f1(
                    y_true,
                    (logits + candidate).argmax(axis=1),
                    num_classes,
                )
                if score > local_best:
                    local_best = score
                    local_bias = candidate
            bias = local_bias
            best = local_best
    return bias, float(best)


def test_tune_bias_applies_multiple_coordinate_updates():
    rng = np.random.default_rng(17)
    y = np.repeat(np.arange(5), 60)
    logits = rng.normal(size=(len(y), 5)).astype(np.float64)
    logits[:, 0] += 1.2
    grid = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    expected_bias, expected_score = _sequential_reference(y, logits, 2, grid)
    bias, score = tune_bias(y, logits, rounds=2, grid=grid)

    np.testing.assert_allclose(bias, expected_bias, atol=1e-12, rtol=0)
    assert score == pytest.approx(expected_score, abs=1e-12)
    assert np.count_nonzero(expected_bias) >= 2
```

- [ ] **Step 2: Run the test and confirm it fails**

Run: `pytest tests/test_metrics.py::test_tune_bias_applies_multiple_coordinate_updates -v`

Expected: FAIL because the old implementation resets the coordinate before applying the next one.

- [ ] **Step 3: Implement sequential updates**

Replace the loop in `tune_bias` with:

```python
    for _ in range(rounds):
        for c in range(logits.shape[1]):
            base = bias[c]
            local_best = best
            local_bias = bias.copy()
            for delta in grid:
                candidate = bias.copy()
                candidate[c] = base + float(delta)
                score = macro_f1(
                    y_true, (logits + candidate).argmax(axis=1), num_classes
                )
                if score > local_best:
                    local_best = score
                    local_bias = candidate
            bias = local_bias
            best = local_best
```

Keep the existing validation, baseline initialization, and strict `>` tie-breaking.

- [ ] **Step 4: Run metrics tests**

Run: `pytest tests/test_metrics.py -v`

Expected: all tests pass; the new test passes.

- [ ] **Step 5: Commit**

```bash
git add src/kazsandra/metrics.py tests/test_metrics.py
git commit -m "fix: make tune_bias sequential coordinate descent"
```

---

### Task 2: Add paired group bootstrap

**Files:**
- Modify: `src/kazsandra/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `macro_f1`.
- Produces: `paired_group_bootstrap(y_true, pred_a, pred_b, groups, n=10000, seed=42) -> dict` with keys `delta, low, high, sd, n, seed`.

- [ ] **Step 1: Add failing tests**

Append to `tests/test_metrics.py`:

```python
def test_paired_group_bootstrap_is_reproducible_and_paired():
    y = np.repeat(np.arange(5), 20)
    good = y.copy()
    bad = np.full_like(y, 4)
    groups = np.repeat(np.arange(50), 2)
    first = paired_group_bootstrap(y, good, bad, groups, n=300, seed=42)
    second = paired_group_bootstrap(y, good, bad, groups, n=300, seed=42)
    assert first == second
    assert first["delta"] > 0.5
    assert first["low"] > 0.0


def test_paired_group_bootstrap_rejects_bad_lengths():
    with pytest.raises(ValueError, match="pred_a length"):
        paired_group_bootstrap([0, 1], [0], [0, 1], [0, 1], n=10)
    with pytest.raises(ValueError, match="pred_b length"):
        paired_group_bootstrap([0, 1], [0, 1], [0], [0, 1], n=10)
    with pytest.raises(ValueError, match="groups and labels"):
        paired_group_bootstrap([0, 1], [0, 1], [0, 1], [0], n=10)
```

Import `paired_group_bootstrap` in the test module.

- [ ] **Step 2: Run and confirm failure**

Run: `pytest tests/test_metrics.py::test_paired_group_bootstrap_is_reproducible_and_paired -v`

Expected: FAIL with `ImportError`/`NameError`.

- [ ] **Step 3: Implement**

Add after `group_bootstrap_ci`:

```python
def paired_group_bootstrap(
    y_true, pred_a, pred_b, groups, n: int = 10000, seed: int = 42
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    groups = np.asarray(groups)
    if len(pred_a) != len(y_true):
        raise ValueError(f"pred_a length {len(pred_a)} != y_true length {len(y_true)}")
    if len(pred_b) != len(y_true):
        raise ValueError(f"pred_b length {len(pred_b)} != y_true length {len(y_true)}")
    if len(groups) != len(y_true):
        raise ValueError("groups and labels must have equal length")
    unique = np.unique(groups)
    group_indices = [np.flatnonzero(groups == value) for value in unique]
    rng = np.random.default_rng(seed)
    deltas = np.empty(n, dtype=np.float64)
    for i in range(n):
        chosen = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([group_indices[j] for j in chosen])
        deltas[i] = macro_f1(y_true[idx], pred_a[idx]) - macro_f1(
            y_true[idx], pred_b[idx]
        )
    observed = macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
    return {
        "delta": float(observed),
        "low": float(np.percentile(deltas, 2.5)),
        "high": float(np.percentile(deltas, 97.5)),
        "sd": float(np.std(deltas)),
        "n": int(n),
        "seed": int(seed),
    }
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_metrics.py -v`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/kazsandra/metrics.py tests/test_metrics.py
git commit -m "feat: add paired group bootstrap"
```

---

### Task 3: Add subset, temperature, and probability helpers

**Files:**
- Modify: `src/kazsandra/ensemble.py`
- Test: `tests/test_ensemble.py`

**Interfaces:**
- Produces:
  - `enumerate_subsets(names: list[str]) -> list[tuple[str, ...]]`
  - `average_temperature_probabilities(logits_list, temperature: float) -> np.ndarray`
  - `validate_probabilities(probabilities) -> None`
- Consumes: existing `softmax`.

- [ ] **Step 1: Add failing tests**

Append to `tests/test_ensemble.py`:

```python
def test_enumerate_subsets_is_complete_and_deterministic():
    names = ["a", "b", "c"]
    subsets = enumerate_subsets(names)
    assert len(subsets) == 7
    assert subsets[0] == ("a",)
    assert subsets[-1] == ("a", "b", "c")
    assert enumerate_subsets(names) == subsets


def test_average_temperature_probabilities_applies_shared_temperature():
    left = np.array([[2.0, 0.0, 0.0, 0.0, 0.0]])
    right = np.array([[0.0, 2.0, 0.0, 0.0, 0.0]])
    result = average_temperature_probabilities([left, right], 2.0)
    expected = 0.5 * softmax(left / 2.0) + 0.5 * softmax(right / 2.0)
    np.testing.assert_allclose(result, expected)
    validate_probabilities(result)
```

Import the new helpers.

- [ ] **Step 2: Run and confirm failure**

Run: `pytest tests/test_ensemble.py::test_enumerate_subsets_is_complete_and_deterministic -v`

Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement**

Add:

```python
from itertools import combinations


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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_ensemble.py -v`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/kazsandra/ensemble.py tests/test_ensemble.py
git commit -m "feat: add Phase 4 ensemble helpers"
```

---

### Task 4: Add candidate manifest and validation-only loader

**Files:**
- Create: `configs/phase4_models.yaml`
- Create: `src/kazsandra/phase4_data.py`
- Test: `tests/test_phase4_data.py`

**Interfaces:**
- `load_manifest(path) -> dict` and `load_validation_arrays(manifest, logits_dir, base_labels) -> dict`.
- Raises on shape, label, finiteness, or class-column mismatch.

- [ ] **Step 1: Create config**

`configs/phase4_models.yaml`:

```yaml
models:
  base: {block: phase1, prefix: base, conversion: identity}
  seed_123: {block: phase1, prefix: seed_123, conversion: identity}
  seed_2024: {block: phase1, prefix: seed_2024, conversion: identity}
  mbert: {block: phase1, prefix: mbert, conversion: identity}
  no_weights: {block: phase1, prefix: no_weights, conversion: identity}
  mdeberta_base_ce: {block: phase1, prefix: mdeberta_base_ce, conversion: identity}
  xlmr_repro: {block: repro, prefix: xlmr_repro, conversion: identity}
  kaz_roberta: {block: kazakh, prefix: kaz_roberta, conversion: identity}
  kazbert: {block: kazakh, prefix: kazbert, conversion: identity}
  threshold_bce: {block: phase2, prefix: corn, conversion: threshold_bce}
  duplicate_soft: {block: extra, prefix: duplicate_soft, conversion: identity}
  hierarchical: {block: extra, prefix: hierarchical, conversion: identity}
  mdeberta_raw: {block: extra, prefix: mdeberta_raw, conversion: identity}
  mdeberta_raw_domain: {block: extra, prefix: mdeberta_raw_domain, conversion: identity}
  xlmr_mlm: {block: extra, prefix: xlmr_mlm, conversion: identity}
  xlmr_sqrt: {block: extra, prefix: xlmr_sqrt, conversion: identity}
```

- [ ] **Step 2: Write failing loader test**

`tests/test_phase4_data.py`:

```python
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
```

- [ ] **Step 3: Implement loader**

`src/kazsandra/phase4_data.py`:

```python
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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_phase4_data.py -v`

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add configs/phase4_models.yaml src/kazsandra/phase4_data.py tests/test_phase4_data.py
git commit -m "feat: add Phase 4 candidate manifest and loader"
```

---

### Task 5: Build validation folds and train-overlap sensitivity

**Files:**
- Create: `src/kazsandra/phase4_folds.py`
- Modify: `scripts/phase4_search.py` later; this task only helpers.
- Test: `tests/test_phase4_folds.py`

**Interfaces:**
- `make_group_folds(labels, groups, n_splits=5, seed=42) -> np.ndarray` where each row has a fold id.
- `train_overlap_mask(train_texts, valid_texts) -> np.ndarray` using `normalize_text`.

- [ ] **Step 1: Add failing tests**

```python
import numpy as np
from kazsandra.phase4_folds import make_group_folds, train_overlap_mask


def test_group_folds_do_not_split_a_group():
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    folds = make_group_folds(labels, groups, n_splits=2, seed=42)
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1


def test_train_overlap_mask_uses_normalized_text():
    train = ["Жақсы!", "Нашар"]
    valid = ["жақсы", "Басқа"]
    mask = train_overlap_mask(train, valid)
    assert mask.tolist() == [True, False]
```

- [ ] **Step 2: Run and confirm failure**

Run: `pytest tests/test_phase4_folds.py -v`

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from kazsandra.data import normalize_text


def make_group_folds(labels, groups, n_splits=5, seed=42) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    folds = np.full(len(labels), -1, dtype=np.int64)
    for fold, (_, holdout) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups)
    ):
        folds[holdout] = fold
    if (folds < 0).any():
        raise RuntimeError("some rows were not assigned to a fold")
    return folds


def train_overlap_mask(train_texts, valid_texts) -> np.ndarray:
    train_set = {normalize_text(text) for text in train_texts}
    return np.array([normalize_text(text) in train_set for text in valid_texts])
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_phase4_folds.py -v`

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/kazsandra/phase4_folds.py tests/test_phase4_folds.py
git commit -m "feat: add Phase 4 group folds and overlap audit"
```

---

### Task 6: Stage A exhaustive equal-weight screening

**Files:**
- Create: `src/kazsandra/phase4_search.py`
- Test: `tests/test_phase4_search.py`

**Interfaces:**
- `screen_subsets(arrays, model_names, labels, k, must_include=()) -> list[tuple[str,...]]`
- Returns at most `k` subsets, sorted by raw macro-F1 descending, with required candidates included.

- [ ] **Step 1: Add failing test**

```python
import numpy as np
from kazsandra.phase4_search import screen_subsets


def test_screen_subsets_enumerates_all_and_includes_reference():
    arrays = {}
    labels = np.array([0, 1, 0, 1, 0, 1])
    for i, name in enumerate(["a", "b", "c"]):
        logits = np.zeros((6, 5))
        logits[:, i] = 2.0
        arrays[name] = {"logits": logits, "labels": labels}
    shortlist = screen_subsets(arrays, ["a", "b", "c"], labels, k=2, must_include=["a"])
    assert len(shortlist) == 2
    assert ("a",) in shortlist
```

- [ ] **Step 2: Implement screening**

```python
from itertools import combinations
import numpy as np

from kazsandra.ensemble import average_probabilities
from kazsandra.metrics import macro_f1


def screen_subsets(arrays, model_names, labels, k, must_include=()):
    labels = np.asarray(labels, dtype=np.int64)
    scores = []
    for size in range(1, len(model_names) + 1):
        for subset in combinations(model_names, size):
            probs = average_probabilities(
                [arrays[name]["logits"] for name in subset]
            )
            scores.append((macro_f1(labels, probs.argmax(1)), subset))
    scores.sort(key=lambda item: item[0], reverse=True)
    selected = [subset for _, subset in scores[:k]]
    for required in must_include:
        required = tuple(required)
        if required not in selected:
            selected[-1] = required
    return selected
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/test_phase4_search.py -v`

Expected: test passes.

- [ ] **Step 4: Commit**

```bash
git add src/kazsandra/phase4_search.py tests/test_phase4_search.py
git commit -m "feat: add Phase 4 exhaustive subset screening"
```

---

### Task 7: Implement inner OOF bias selection and outer nested evaluation

**Files:**
- Modify: `src/kazsandra/phase4_search.py`
- Test: `tests/test_phase4_search.py`

**Interfaces:**
- `select_on_train(arrays, model_names, labels, groups, k_a=256, k_b=32, inner_seed=42) -> dict`
  returns `selected_subset`, `bias`, `inner_score`, `shortlist`.
- `nested_evaluate(arrays, model_names, labels, groups, outer_folds, k_a, k_b) -> dict`
  returns per-fold selections, outer predictions, pooled score.

- [ ] **Step 1: Add a synthetic nested test**

Use a tiny synthetic pool with 4 models and 40 rows; assert:
- every outer fold produces a selected subset and bias;
- no selected subset contains a name outside the pool;
- `nested["score"]` is finite.

- [ ] **Step 2: Implement selection and outer evaluation**

Add to `src/kazsandra/phase4_search.py`:

```python
from itertools import combinations

import numpy as np

from kazsandra.ensemble import average_probabilities, probabilities_to_logits
from kazsandra.metrics import macro_f1, tune_bias
from kazsandra.phase4_folds import make_group_folds

ALL6 = (
    "base",
    "seed_123",
    "seed_2024",
    "mbert",
    "no_weights",
    "mdeberta_base_ce",
)


def _subset_logits(arrays, subset):
    return probabilities_to_logits(
        average_probabilities([arrays[name]["logits"] for name in subset])
    )


def select_on_train(
    arrays,
    model_names,
    labels,
    groups,
    k_a=256,
    k_b=32,
    inner_seed=42,
    must_include=(),
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    inner_folds = make_group_folds(labels, groups, n_splits=5, seed=inner_seed)
    shortlist = screen_subsets(
        arrays, model_names, labels, k=k_a, must_include=must_include
    )
    candidates = []
    for subset in shortlist:
        oof = np.empty(len(labels), dtype=np.int64)
        for fold in np.unique(inner_folds):
            train = inner_folds != fold
            holdout = ~train
            train_logits = _subset_logits(arrays, subset)[train]
            train_bias, _ = tune_bias(labels[train], train_logits)
            holdout_logits = _subset_logits(arrays, subset)[holdout]
            oof[holdout] = (holdout_logits + train_bias).argmax(axis=1)
        score = macro_f1(labels, oof)
        candidates.append((score, subset))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_subset = candidates[0]
    full_bias, _ = tune_bias(labels, _subset_logits(arrays, best_subset))
    return {
        "selected_subset": list(best_subset),
        "bias": full_bias.tolist(),
        "inner_score": float(best_score),
        "shortlist": [list(item[1]) for item in candidates[:k_b]],
    }


def nested_evaluate(
    arrays,
    model_names,
    labels,
    groups,
    outer_folds,
    k_a=256,
    k_b=32,
):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    outer_folds = np.asarray(outer_folds)
    oof_pred = np.empty(len(labels), dtype=np.int64)
    selections = []
    for fold in np.unique(outer_folds):
        train = outer_folds != fold
        holdout = ~train
        selected = select_on_train(
            arrays,
            model_names,
            labels[train],
            groups[train],
            k_a=k_a,
            k_b=k_b,
            must_include=[ALL6],
        )
        subset = tuple(selected["selected_subset"])
        holdout_logits = _subset_logits(arrays, subset)[holdout]
        oof_pred[holdout] = (
            holdout_logits + np.asarray(selected["bias"])
        ).argmax(axis=1)
        selections.append(
            {
                "fold": int(fold),
                "selected_subset": selected["selected_subset"],
                "inner_score": selected["inner_score"],
                "shortlist": selected["shortlist"],
            }
        )
    return {
        "predictions": oof_pred.tolist(),
        "score": float(macro_f1(labels, oof_pred)),
        "selections": selections,
    }
```

- [ ] **Step 3: Add the nested test**

```python
def test_nested_evaluate_respects_pool_and_is_finite():
    rng = np.random.default_rng(3)
    labels = np.repeat(np.arange(5), 20)
    groups = np.repeat(np.arange(50), 2)
    arrays = {
        name: {
            "logits": rng.normal(size=(len(labels), 5)),
            "labels": labels,
        }
        for name in ["base", "seed_123", "seed_2024", "mbert", "no_weights",
                     "mdeberta_base_ce", "xlmr_repro"]
    }
    outer = make_group_folds(labels, groups, n_splits=5, seed=42)
    result = nested_evaluate(
        arrays,
        list(arrays),
        labels,
        groups,
        outer,
        k_a=8,
        k_b=3,
    )
    assert len(result["selections"]) == 5
    assert set(result["selections"][0]["selected_subset"]) <= set(arrays)
    assert np.isfinite(result["score"])
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_phase4_search.py -v`

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/kazsandra/phase4_search.py tests/test_phase4_search.py
git commit -m "feat: add nested Phase 4 ensemble selection"
```

---

### Task 8: CLI, frozen selection, and test-only evaluation

**Files:**
- Create: `scripts/phase4_search.py`
- Create: `configs/phase4_search.yaml`
- Create: `configs/phase4_test.yaml`
- Test: `tests/test_phase4_cli.py`

**Interfaces:**
- `--mode nested-cv`
- `--mode final-valid-selection`
- `--mode final-test-eval`
- `final-test-eval` requires a frozen selection JSON and a separate test config.

- [ ] **Step 1: Add config and CLI tests**

Test that:
- `nested-cv` refuses a config containing test paths;
- `final-test-eval` refuses to run without `results/selection/phase4_frozen_selection.json`;
- `final-valid-selection` writes the frozen artifact with a config hash.

- [ ] **Step 2: Implement CLI**

Use `argparse`, `yaml.safe_load`, and the functions from Tasks 4–7. Keep test paths out of the search config. The final test command loads `phase4_test.yaml`, validates the frozen artifact, and writes `results/metrics/phase4_final_test_exploratory.json`.

- [ ] **Step 3: Run CLI tests**

Run: `pytest tests/test_phase4_cli.py -v`

Expected: tests pass.

- [ ] **Step 4: Commit**

```bash
git add scripts/phase4_search.py configs/phase4_search.yaml configs/phase4_test.yaml tests/test_phase4_cli.py
git commit -m "feat: add Phase 4 nested-CV CLI and frozen test evaluation"
```

---

### Task 9: Documentation, results log, and final audit

**Files:**
- Create: `docs/PHASE4_PROTOCOL.md`
- Modify: `docs/RESULTS_LOG.md`, `README.md`, `docs/MODEL_CARD.md`,
  `docs/RESEARCH_SUMMARY.md`, `report/main.tex`
- Regenerate: `results/metrics/final_phase1.json`,
  `results/metrics/primary_vs_xlmr.json`, `results/metrics/ensemble_final.json`,
  `results/metrics/ensemble_results.json`, `results/metrics/audit_current.json`,
  `results/metrics/audit_label_dedup_domain.json`,
  `results/metrics/experiment_log.csv`, dedup base values, and individual
  model tuned values via the existing evaluation scripts
- Test: `tests/test_repo_hygiene.py`

- [ ] **Step 1: Document the protocol and results**

Add:
- exact commands;
- candidate manifest and excluded models;
- test-only boundary;
- acceptance criteria;
- interpretation: nested selection procedure, not unbiased fixed-subset estimate;
- no confirmed SotA over 0.39.

- [ ] **Step 2: Add hygiene checks**

Assert no raw text, weights, Kaggle tokens, or `test` paths in `phase4_search.yaml`; add a test that reads the config and rejects a `test_paths` key.

- [ ] **Step 3: Run full audit**

Run:

```bash
pytest -q
python scripts/audit_current.py
python scripts/evaluate_final.py
python scripts/evaluate_phase2.py
python scripts/error_analysis.py
```

Expected: tests pass and all frozen metrics reproduce with the corrected
`tune_bias`. Recompute and update every stale tuned artifact and every paired
comparison derived from base: base CI, primary−base, all6−base, individual
model tuned values, dedup base values, `primary_vs_xlmr.json`,
`ensemble_results.json`, `audit_label_dedup_domain.json`, and the report/docs.
The old all6 0.41630 remains valid; raw 0.40347 remains unaffected. Do not leave
any document claiming the old base 0.40191 or old paired deltas.

- [ ] **Step 4: Commit**

```bash
git add docs/PHASE4_PROTOCOL.md docs/RESULTS_LOG.md README.md \
  docs/MODEL_CARD.md docs/RESEARCH_SUMMARY.md report/main.tex \
  results/metrics tests/test_repo_hygiene.py
git commit -m "docs: document Phase 4 protocol and recalibrate historical metrics"
```

---

## Self-Review Checklist

- [ ] Every task has exact file paths.
- [ ] Every code step contains runnable code.
- [ ] Every task has a focused test and commit.
- [ ] Test paths never enter nested selection.
- [ ] `best-by-valid` is excluded from the Phase 4 pool.
- [ ] `all6` is fixed and included as a reference.
- [ ] `tune_bias` and all historical tuned values are recalculated before final claims.
- [ ] Raw 0.40347 remains unaffected.
- [ ] No raw text, weights, or secrets are written.
- [ ] Final test result is described as exploratory, not confirmed SotA.
