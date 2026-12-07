#!/usr/bin/env python3
"""Per-class and subgroup error analysis for a frozen Phase 1 ensemble.

The script writes only counts, rates, and confusion pairs.  It never writes
review text, so the artifact can be committed safely.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS
from kazsandra.data import add_normalized, cross_split_mask, load_splits
from kazsandra.ensemble import MODELS, ensemble_logits, load_model_arrays
from kazsandra.metrics import report
from kazsandra.metrics import confusion_matrix, macro_f1, tune_bias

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
    parser = argparse.ArgumentParser(description="Error analysis for a frozen ensemble.")
    parser.add_argument(
        "--ensemble", choices=("best_by_valid", "all6"), default="best_by_valid",
        help="Which frozen Phase 1 ensemble to analyse (default: best_by_valid).",
    )
    args = parser.parse_args()
    model_names = (
        ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
        if args.ensemble == "best_by_valid" else list(MODELS)
    )
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    valid_logits = ensemble_logits(arrays, model_names, "valid")
    test_logits = ensemble_logits(arrays, model_names, "test")
    bias, _ = tune_bias(valid_labels, valid_logits)
    pred = (test_logits + bias).argmax(axis=1)

    if len(test_labels) != OFFICIAL_ROWS["test"]:
        raise ValueError("unexpected test size")

    splits = load_splits(DATA)
    splits = {split: add_normalized(frame) for split, frame in splits.items()}
    test = splits["test"]
    if len(test) != len(test_labels):
        raise ValueError("test CSV and saved labels are not aligned")
    if not np.array_equal(test["label"].to_numpy(), test_labels):
        raise ValueError("test CSV labels and saved labels are not aligned")

    output: dict = {
        "protocol": {
            "ensemble": args.ensemble,
            "models": model_names,
            "bias": bias.tolist(),
            "test_rows": int(len(test_labels)),
            "primary_metric": "macro_f1",
        },
        "overall": summarize("overall", np.ones(len(test_labels), dtype=bool), test_labels, pred),
        "classification": report(test_labels, pred),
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
    pairs = []
    for true_class in range(NUM_CLASSES):
        for predicted_class in range(NUM_CLASSES):
            if true_class != predicted_class and matrix[true_class, predicted_class]:
                pairs.append(
                    {
                        "true_rating": true_class + 1,
                        "predicted_rating": predicted_class + 1,
                        "count": int(matrix[true_class, predicted_class]),
                    }
                )
    output["confusion_pairs"] = sorted(
        pairs, key=lambda item: item["count"], reverse=True
    )[:15]

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / f"error_analysis_{args.ensemble}.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)
    print("ensemble", args.ensemble)
    print("macro_f1", round(output["classification"]["macro_f1"], 5))
    print("overall error rate", round(output["overall"]["error_rate"], 5))


if __name__ == "__main__":
    main()
