"""Classical TF-IDF baselines for the five-class benchmark."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from kazsandra.metrics import report


def make_pipeline(kind: str = "word", classifier: str = "svm") -> Pipeline:
    if kind == "word":
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=200_000,
            sublinear_tf=True,
        )
    elif kind == "char":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            max_features=300_000,
            sublinear_tf=True,
        )
    else:
        raise ValueError(f"unknown vectorizer kind: {kind}")

    if classifier == "svm":
        model = LinearSVC(class_weight="balanced", random_state=42)
    elif classifier == "logreg":
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
    else:
        raise ValueError(f"unknown classifier: {classifier}")
    return Pipeline([("tfidf", vectorizer), ("model", model)])


def evaluate_baseline(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    kind: str = "word",
    classifier: str = "svm",
) -> dict:
    pipeline = make_pipeline(kind=kind, classifier=classifier)
    pipeline.fit(train["text"], train["label"])
    output = {
        "kind": kind,
        "classifier": classifier,
        "train_rows": int(len(train)),
    }
    for split, frame in (("valid", valid), ("test", test)):
        pred = pipeline.predict(frame["text"])
        output[split] = report(frame["label"].to_numpy(), pred)
    return output
