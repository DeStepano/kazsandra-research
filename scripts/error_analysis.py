#!/usr/bin/env python3
"""Aggregate error analysis for the primary best-by-valid ensemble.

The script writes only counts, rates, and confusion pairs.  It never writes
review text, so the artifact can be committed safely.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS
from kazsandra.data import add_normalized, cross_split_mask, load_splits
from kazsandra.ensemble import ensemble_logits, load_model_arrays
from kazsandra.metrics import confusion_matrix, macro_f1, per_class_scores, tune_bias

PRIMARY_MODELS = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"

CYRILLIC = re.compile(r"[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі]")
LATIN = re.compile(r"[A-Za-z]")
RATING_HINT = re.compile(
    r"(?:\b[1-5]\s*(?:/|из|звезд|звёзд|жұлдыз|stars?)\b|[⭐★])",
    re.IGNORECASE,
)


def summarize(name: str, mask: np.ndarray, labels: np.ndarray, pred: np.ndarray) -> dict:
    selected = labels[mask]
    predicted = pred[mask]
    errors = selected != predicted
    return {
        "name": name,
        "rows": int(mask.sum()),
        "errors": int(errors.sum()),
        "error_rate": float(errors.mean()) if len(errors) else 0.0,
        "accuracy": float((~errors).mean()) if len(errors) else 0.0,
        "macro_f1": float(macro_f1(selected, predicted)) if len(selected) else 0.0,
    }


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in PRIMARY_MODELS
    }
    splits = load_splits(DATA)
    valid_labels = splits["valid"]["label"].to_numpy()
    test_labels = splits["test"]["label"].to_numpy()
    for name, model in arrays.items():
        for split, labels in (("valid", valid_labels), ("test", test_labels)):
            if not np.array_equal(model[split]["labels"], labels):
                raise ValueError(f"{name}: {split} CSV and saved labels differ")
    valid_logits = ensemble_logits(arrays, PRIMARY_MODELS, "valid")
    test_logits = ensemble_logits(arrays, PRIMARY_MODELS, "test")
    bias, _ = tune_bias(valid_labels, valid_logits)
    pred = (test_logits + bias).argmax(axis=1)

    if len(test_labels) != OFFICIAL_ROWS["test"]:
        raise ValueError("unexpected test size")

    test = add_normalized(splits["test"])

    output: dict = {
        "protocol": {
            "ensemble": "best_by_valid",
            "bias": bias.tolist(),
            "test_rows": len(test_labels),
            "primary_metric": "macro_f1",
        },
        "overall": summarize("overall", np.ones(len(test_labels), dtype=bool), test_labels, pred),
        "domains": {},
        "length_bins": {},
        "signals": {},
        "cross_split_duplicates": {},
        "confusion_pairs": [],
    }

    domain = test["domain"].astype(str).to_numpy()
    for value in sorted(np.unique(domain)):
        output["domains"][value] = summarize(
            value, domain == value, test_labels, pred
        )

    word_count = test["text_cleaned"].fillna(test["text"]).astype(str).str.split().str.len()
    bins = [
        ("0-5", word_count <= 5),
        ("6-10", (word_count > 5) & (word_count <= 10)),
        ("11-20", (word_count > 10) & (word_count <= 20)),
        ("21-50", (word_count > 20) & (word_count <= 50)),
        ("51+", word_count > 50),
    ]
    for name, mask in bins:
        output["length_bins"][name] = summarize(
            name, mask.to_numpy(), test_labels, pred
        )

    texts = test["text_cleaned"].fillna(test["text"]).astype(str)
    cyrillic = texts.str.contains(CYRILLIC, regex=True)
    latin = texts.str.contains(LATIN, regex=True)
    hints = texts.str.contains(RATING_HINT, regex=True)
    output["signals"] = {
        "cyrillic_only": summarize(
            "cyrillic_only", (cyrillic & ~latin).to_numpy(), test_labels, pred
        ),
        "code_switching": summarize(
            "code_switching", (cyrillic & latin).to_numpy(), test_labels, pred
        ),
        "latin_only": summarize(
            "latin_only", (~cyrillic & latin).to_numpy(), test_labels, pred
        ),
        "rating_hint": summarize("rating_hint", hints.to_numpy(), test_labels, pred),
        "no_rating_hint": summarize(
            "no_rating_hint", (~hints).to_numpy(), test_labels, pred
        ),
    }

    cross = cross_split_mask(splits["train"], splits["valid"], test)
    output["cross_split_duplicates"] = {
        "kept_16854": summarize("kept_16854", cross, test_labels, pred),
        "cross_split_duplicates_662": summarize(
            "cross_split_duplicates_662", ~cross, test_labels, pred
        ),
    }

    matrix = confusion_matrix(test_labels, pred, NUM_CLASSES)
    scores = per_class_scores(matrix)
    output["rating_order"] = list(range(1, NUM_CLASSES + 1))
    output["confusion"] = matrix.tolist()
    output["per_rating"] = [
        {
            "rating": i + 1,
            "support": int(scores["support"][i]),
            "errors": int(scores["support"][i] - matrix[i, i]),
            "precision": float(scores["precision"][i]),
            "recall": float(scores["recall"][i]),
            "f1": float(scores["f1"][i]),
        }
        for i in range(NUM_CLASSES)
    ]
    pairs = []
    for true_class in range(NUM_CLASSES):
        for predicted_class in range(NUM_CLASSES):
            if true_class != predicted_class and matrix[true_class, predicted_class]:
                pairs.append(
                    {
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "count": int(matrix[true_class, predicted_class]),
                    }
                )
    output["confusion_pairs"] = sorted(
        pairs, key=lambda item: item["count"], reverse=True
    )[:15]

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "error_analysis_primary.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)
    print("overall error rate", round(output["overall"]["error_rate"], 5))


if __name__ == "__main__":
    main()
