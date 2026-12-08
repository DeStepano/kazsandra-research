#!/usr/bin/env python3
"""Character TF-IDF + linear model and validation-selected all6 ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import MODELS, load_model_arrays, softmax
from kazsandra.metrics import macro_f1, report, tune_bias

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METRICS = ROOT / "results" / "metrics"
LOGITS = ROOT / "results" / "logits"


def model_metrics(labels, probs):
    pred = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "weighted_f1": float(f1_score(labels, pred, average="weighted")),
        "per_class_f1": [float(x) for x in f1_score(labels, pred, average=None, labels=range(5))],
    }


def main() -> None:
    splits = load_splits(DATA)
    splits = {name: add_normalized(frame) for name, frame in splits.items()}
    train = splits["train"]
    valid = splits["valid"]
    test = splits["test"]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=3,
        max_features=300_000,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train["text_cleaned"].fillna(train["text"]).astype(str))
    x_valid = vectorizer.transform(valid["text_cleaned"].fillna(valid["text"]).astype(str))
    x_test = vectorizer.transform(test["text_cleaned"].fillna(test["text"]).astype(str))
    clf = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
    )
    clf.fit(x_train, train["label"].to_numpy())
    train_probs = clf.predict_proba(x_train)
    valid_probs = clf.predict_proba(x_valid)
    test_probs = clf.predict_proba(x_test)

    train_labels = train["label"].to_numpy()
    valid_labels = valid["label"].to_numpy()
    test_labels = test["label"].to_numpy()
    base_valid = np.load(LOGITS / "base_valid_logits.npy")
    base_test = np.load(LOGITS / "base_test_logits.npy")
    if not np.array_equal(np.load(LOGITS / "base_valid_labels.npy"), valid_labels):
        raise ValueError("valid labels do not match saved logits")
    if not np.array_equal(np.load(LOGITS / "base_test_labels.npy"), test_labels):
        raise ValueError("test labels do not match saved logits")
    # all6 proxy: equal probability average of the six saved Phase 1 models.
    all6_valid = np.mean(
        [softmax(load_model_arrays(LOGITS, name, "valid")["logits"]) for name in MODELS],
        axis=0,
    )
    all6_test = np.mean(
        [softmax(load_model_arrays(LOGITS, name, "test")["logits"]) for name in MODELS],
        axis=0,
    )

    rows = []
    for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pv = (1 - lam) * all6_valid + lam * valid_probs
        pt = (1 - lam) * all6_test + lam * test_probs
        bias, _ = tune_bias(valid_labels, np.log(np.clip(pv, 1e-12, 1.0)))
        pv_t = (np.log(np.clip(pv, 1e-12, 1.0)) + bias).argmax(1)
        pt_t = (np.log(np.clip(pt, 1e-12, 1.0)) + bias).argmax(1)
        rows.append(
            {
                "lambda": lam,
                "valid_macro_f1": float(macro_f1(valid_labels, pv_t)),
                "test_macro_f1": float(macro_f1(test_labels, pt_t)),
                "test_tuned": report(test_labels, pt_t),
            }
        )
    rows.sort(key=lambda item: item["valid_macro_f1"], reverse=True)
    best = rows[0]
    output = {
        "char_model": {
            "train": model_metrics(train_labels, train_probs),
            "valid": model_metrics(valid_labels, valid_probs),
            "test": model_metrics(test_labels, test_probs),
            "vectorizer": "char 2-5, min_df=3, max_features=300000",
            "classifier": "LogisticRegression C=1.0 class_weight=balanced",
        },
        "ensemble": rows,
        "selected": best,
        "note": "lambda and bias selected on validation only; test is evaluation only",
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "char_ensemble.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("char test", output["char_model"]["test"]["macro_f1"])
    print("selected", best["lambda"], best["valid_macro_f1"], best["test_macro_f1"])
    print("saved", target)


if __name__ == "__main__":
    main()
