"""Pure-NumPy metrics used by both local audits and Kaggle experiments."""

from __future__ import annotations

import numpy as np

from kazsandra.constants import NUM_CLASSES


def confusion_matrix(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} != {y_pred.shape}")
    if y_true.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    for name, arr in (("y_true", y_true), ("y_pred", y_pred)):
        if arr.size and (arr.min() < 0 or arr.max() >= num_classes):
            raise ValueError(f"{name} labels must be in [0, {num_classes})")
    flat = y_true * num_classes + y_pred
    return np.bincount(flat, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def per_class_scores(confusion: np.ndarray) -> dict:
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0).astype(np.float64) - tp
    fn = confusion.sum(axis=1).astype(np.float64) - tp
    support = confusion.sum(axis=1).astype(np.int64)
    precision = np.divide(
        tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0
    )
    recall = np.divide(
        tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }


def report(y_true, y_pred, num_classes: int = NUM_CLASSES) -> dict:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    scores = per_class_scores(cm)
    total = float(cm.sum())
    accuracy = float(np.trace(cm) / total) if total else 0.0
    support_total = float(scores["support"].sum())
    weighted = (
        float(np.sum(scores["f1"] * scores["support"]) / support_total)
        if support_total
        else 0.0
    )
    return {
        "macro_f1": float(np.mean(scores["f1"])),
        "accuracy": accuracy,
        "weighted_f1": weighted,
        "per_class_f1": scores["f1"].tolist(),
        "precision": scores["precision"].tolist(),
        "recall": scores["recall"].tolist(),
        "support": scores["support"].tolist(),
        "confusion": cm.tolist(),
    }


def macro_f1(y_true, y_pred, num_classes: int = NUM_CLASSES) -> float:
    return float(report(y_true, y_pred, num_classes)["macro_f1"])


def tune_bias(
    y_true,
    logits,
    rounds: int = 4,
    grid=np.arange(-2.0, 2.01, 0.1),
    num_classes: int = NUM_CLASSES,
) -> tuple[np.ndarray, float]:
    """Tune per-class logit biases by coordinate search.

    Validation data only; never pass test data.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError("logits must be 2-D")
    if logits.shape[1] != num_classes:
        raise ValueError(
            f"logits must have {num_classes} columns, got {logits.shape[1]}"
        )
    bias = np.zeros(logits.shape[1], dtype=np.float64)
    best = macro_f1(y_true, logits.argmax(axis=1), num_classes)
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
    return bias, float(best)


def bootstrap_ci(y_true, y_pred, n: int = 1000, seed: int = 42) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_pred) != len(y_true):
        raise ValueError(
            f"y_pred length {len(y_pred)} != y_true length {len(y_true)}"
        )
    rng = np.random.default_rng(seed)
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores[i] = macro_f1(y_true[idx], y_pred[idx])
    return {
        "low": float(np.percentile(scores, 2.5)),
        "high": float(np.percentile(scores, 97.5)),
        "sd": float(np.std(scores)),
    }


def paired_bootstrap(y_true, pred_a, pred_b, n: int = 1000, seed: int = 42) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    if len(pred_a) != len(y_true):
        raise ValueError(
            f"pred_a length {len(pred_a)} != y_true length {len(y_true)}"
        )
    if len(pred_b) != len(y_true):
        raise ValueError(
            f"pred_b length {len(pred_b)} != y_true length {len(y_true)}"
        )
    rng = np.random.default_rng(seed)
    deltas = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        deltas[i] = macro_f1(y_true[idx], pred_a[idx]) - macro_f1(
            y_true[idx], pred_b[idx]
        )
    observed = macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
    return {
        "delta": float(observed),
        "low": float(np.percentile(deltas, 2.5)),
        "high": float(np.percentile(deltas, 97.5)),
        "sd": float(np.std(deltas)),
    }


def group_bootstrap_ci(
    y_true, y_pred, groups, n: int = 1000, seed: int = 42
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    groups = np.asarray(groups)
    if len(y_pred) != len(y_true):
        raise ValueError(
            f"y_pred length {len(y_pred)} != y_true length {len(y_true)}"
        )
    if len(groups) != len(y_true):
        raise ValueError("groups and labels must have equal length")
    unique = np.unique(groups)
    group_indices = [np.flatnonzero(groups == value) for value in unique]
    rng = np.random.default_rng(seed)
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        chosen = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([group_indices[j] for j in chosen])
        scores[i] = macro_f1(y_true[idx], y_pred[idx])
    return {
        "low": float(np.percentile(scores, 2.5)),
        "high": float(np.percentile(scores, 97.5)),
        "sd": float(np.std(scores)),
    }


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


def repeated_paired_group_bootstrap(
    y_true, preds_a, preds_b, groups, n: int = 10000, seed: int = 42
) -> dict:
    """Paired group bootstrap over repeated prediction sets.

    Each replicate uses one group draw shared by all repeats and both models.
    The repeat-level deltas are averaged within the replicate; the reported
    point estimate is the mean of the observed repeat-level deltas.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    preds_a = [np.asarray(pred, dtype=np.int64) for pred in preds_a]
    preds_b = [np.asarray(pred, dtype=np.int64) for pred in preds_b]
    groups = np.asarray(groups)
    if len(preds_a) != len(preds_b):
        raise ValueError("preds_a and preds_b must have the same number of repeats")
    if not preds_a:
        raise ValueError("at least one repeat is required")
    for pred in [*preds_a, *preds_b]:
        if len(pred) != len(y_true):
            raise ValueError(
                f"repeat prediction length {len(pred)} != y_true length {len(y_true)}"
            )
    if len(groups) != len(y_true):
        raise ValueError("groups and labels must have equal length")

    repeat_deltas = [
        macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
        for pred_a, pred_b in zip(preds_a, preds_b)
    ]
    unique = np.unique(groups)
    group_indices = [np.flatnonzero(groups == value) for value in unique]
    rng = np.random.default_rng(seed)
    deltas = np.empty(n, dtype=np.float64)
    for i in range(n):
        chosen = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([group_indices[j] for j in chosen])
        replicate = [
            macro_f1(y_true[idx], pred_a[idx]) - macro_f1(y_true[idx], pred_b[idx])
            for pred_a, pred_b in zip(preds_a, preds_b)
        ]
        deltas[i] = np.mean(replicate)
    return {
        "delta": float(np.mean(repeat_deltas)),
        "low": float(np.percentile(deltas, 2.5)),
        "high": float(np.percentile(deltas, 97.5)),
        "sd": float(np.std(deltas)),
        "repeat_deltas": [float(value) for value in repeat_deltas],
        "n": int(n),
        "seed": int(seed),
    }
