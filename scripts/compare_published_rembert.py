#!/usr/bin/env python3
"""Reconstruct descriptive F1 differences from the published SC confusion matrix."""

import json
from pathlib import Path

import numpy as np

from kazsandra.metrics import per_class_scores

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
# Yeshpanov & Varol (2024), Table 13. True ratings in rows, predictions in columns.
REMBERT = np.array([
    [1379, 145, 132, 64, 784],
    [182, 55, 56, 25, 172],
    [173, 54, 118, 65, 310],
    [110, 39, 90, 169, 731],
    [564, 59, 165, 297, 11578],
])


def compare(primary):
    published = per_class_scores(REMBERT)
    reference = published["f1"]
    result = {
        "source": "https://aclanthology.org/2024.lrec-main.844.pdf#page=7",
        "table": 13,
        "scope": "Descriptive only. The matrix does not identify paired predictions.",
        "support": published["support"].tolist(),
        "rembert_per_rating_f1": reference.tolist(),
        "rembert_macro_f1": float(reference.mean()),
    }
    for mode in ("test_raw", "test_tuned"):
        scores = per_class_scores(np.array(primary[mode]["confusion"]))
        if not np.array_equal(scores["support"], published["support"]):
            raise ValueError("Rating supports differ from the published SC test split")
        delta = scores["f1"] - reference
        result[mode] = {
            "primary_per_rating_f1": scores["f1"].tolist(),
            "primary_macro_f1": float(scores["f1"].mean()),
            "per_rating_delta": delta.tolist(),
            "macro_f1_delta": float(delta.mean()),
        }
    return result


if __name__ == "__main__":
    primary = json.loads((METRICS / "primary_vs_xlmr.json").read_text())["primary"]
    output = METRICS / "published_rembert.json"
    output.write_text(json.dumps(compare(primary), indent=2) + "\n", encoding="utf-8")
    print("saved", output)
