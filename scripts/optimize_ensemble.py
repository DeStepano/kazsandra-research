#!/usr/bin/env python3
"""Optimize softmax/logit ensemble weights on validation and group folds.

The six base models were trained on the training split, so their validation
logits are out-of-sample for those models.  We use grouped folds inside
validation only for a stability check; the final weights are selected on the
full validation split, and the official test is evaluated once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from sklearn.model_selection import StratifiedGroupKFold

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import MODELS, load_model_arrays, softmax
from kazsandra.metrics import bootstrap_ci, macro_f1, paired_bootstrap, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"
MODEL_NAMES = list(MODELS)
N = len(MODEL_NAMES)
BOOTSTRAP_N = 10000
SEED = 42


def stack_arrays(split: str):
    logits = np.stack([load_model_arrays(LOGITS, name, split)["logits"] for name in MODEL_NAMES], axis=1)
    labels = load_model_arrays(LOGITS, MODEL_NAMES[0], split)["labels"]
    return logits, labels


def normalize(w):
    w = np.asarray(w, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def probability_logits(logits, w):
    w = normalize(w)
    flat = softmax(logits.reshape(-1, logits.shape[-1])).reshape(logits.shape)
    probs = np.sum(w[None, :, None] * flat, axis=1)
    return np.log(np.clip(probs, 1e-12, 1.0))


def logit_logits(logits, w):
    w = normalize(w)
    return softmax(np.tensordot(w, logits, axes=(0, 1)))


def optimize(logits, labels, mode: str):
    def objective(w):
        z = probability_logits(logits, w) if mode == "probability" else logit_logits(logits, w)
        return -macro_f1(labels, z.argmax(axis=1))

    result = differential_evolution(
        objective,
        bounds=[(0.0, 1.0)] * logits.shape[1],
        seed=SEED,
        maxiter=35,
        popsize=10,
        tol=1e-4,
        polish=False,
        workers=1,
    )
    return normalize(result.x), float(-result.fun)


def evaluate(logits, labels, w, mode: str):
    z = probability_logits(logits, w) if mode == "probability" else logit_logits(logits, w)
    bias, valid_tuned = tune_bias(labels, z)
    pred = (z + bias).argmax(axis=1)
    return {
        "raw": report(labels, z.argmax(axis=1)),
        "tuned": report(labels, pred),
        "valid_macro_f1_tuned": float(valid_tuned),
        "bias": bias.tolist(),
    }


def main() -> None:
    valid_logits, valid_labels = stack_arrays("valid")
    test_logits, test_labels = stack_arrays("test")
    splits = {name: add_normalized(frame) for name, frame in load_splits(DATA).items()}
    valid_text = splits["valid"]["text_cleaned"].fillna(splits["valid"]["text"]).astype(str).to_numpy()
    # Group labels are normalized texts; folds never split identical review text.
    groups = valid_text
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(valid_labels)), valid_labels, groups))

    output = {
        "protocol": {
            "base_models": MODEL_NAMES,
            "selection": "weights optimized on validation only; test once",
            "cv": "5-fold stratified group folds inside validation",
            "bootstrap_n": BOOTSTRAP_N,
            "seed": SEED,
        },
        "uniform": {},
        "optimized": {},
        "cv": {},
        "test_comparison": {},
    }

    uniform = np.ones(N) / N
    for mode in ("probability", "logit"):
        output["uniform"][mode] = evaluate(test_logits, test_labels, uniform, mode)
        output["uniform"][mode]["weights"] = uniform.tolist()
        weights, valid_score = optimize(valid_logits, valid_labels, mode)
        output["optimized"][mode] = evaluate(valid_logits, valid_labels, weights, mode)
        output["optimized"][mode]["weights"] = weights.tolist()
        output["optimized"][mode]["valid_score_no_bias"] = valid_score
        test = evaluate(test_logits, test_labels, weights, mode)
        output["optimized"][mode]["test"] = test
        test_z = probability_logits(test_logits, weights) if mode == "probability" else logit_logits(test_logits, weights)
        test_pred = (test_z + np.array(test["bias"])).argmax(axis=1)
        output["optimized"][mode]["test_ci"] = {
            **bootstrap_ci(test_labels, test_pred, n=BOOTSTRAP_N, seed=SEED),
            "n": BOOTSTRAP_N,
            "seed": SEED,
        }
        print(mode, "weights", weights.tolist(), "valid", output["optimized"][mode]["valid_macro_f1_tuned"],
              "test", test["tuned"]["macro_f1"], flush=True)

        # Group-CV estimate of the same optimization procedure.
        scores = []
        for fold, (train_idx, held_idx) in enumerate(folds):
            fold_weights, _ = optimize(valid_logits[train_idx], valid_labels[train_idx], mode)
            z = probability_logits(valid_logits[held_idx], fold_weights) if mode == "probability" else logit_logits(valid_logits[held_idx], fold_weights)
            scores.append(float(macro_f1(valid_labels[held_idx], z.argmax(axis=1))))
            print(mode, "fold", fold, "heldout", scores[-1], flush=True)
        output["cv"][mode] = {
            "fold_macro_f1": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }

    # Compare the best optimized candidate with the uniform all6 predictor.
    base_probs = np.mean([softmax(load_model_arrays(LOGITS, name, "test")["logits"]) for name in MODEL_NAMES], axis=0)
    base_bias, _ = tune_bias(valid_labels, np.log(np.clip(
        np.mean([softmax(load_model_arrays(LOGITS, name, "valid")["logits"]) for name in MODEL_NAMES], axis=0), 1e-12, 1.0)))
    base_pred = (np.log(np.clip(base_probs, 1e-12, 1.0)) + base_bias).argmax(axis=1)
    base_score = float(macro_f1(test_labels, base_pred))
    output["test_comparison"]["uniform_all6"] = {"macro_f1": base_score}
    for mode in ("probability", "logit"):
        z = probability_logits(test_logits, output["optimized"][mode]["weights"]) if mode == "probability" else logit_logits(test_logits, output["optimized"][mode]["weights"])
        bias = np.array(output["optimized"][mode]["test"]["bias"])
        pred = (z + bias).argmax(axis=1)
        output["test_comparison"][mode] = {
            "macro_f1": float(macro_f1(test_labels, pred)),
            "paired_vs_uniform_all6": {
                **paired_bootstrap(test_labels, pred, base_pred, n=BOOTSTRAP_N, seed=SEED),
                "n": BOOTSTRAP_N,
                "seed": SEED,
            },
        }

    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "ensemble_optimization.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("saved", METRICS / "ensemble_optimization.json")


if __name__ == "__main__":
    main()
