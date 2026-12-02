#!/usr/bin/env python3
"""Train word/char TF-IDF baselines on the official splits."""

from __future__ import annotations

import json
from pathlib import Path

from kazsandra.baselines import evaluate_baseline
from kazsandra.data import load_splits, validate_official_splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "metrics" / "baselines.json"


def main() -> None:
    splits = load_splits(DATA)
    validate_official_splits(splits)
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    results = {}
    for kind, classifier, name in [
        ("word", "logreg", "word_logreg"),
        ("word", "svm", "word_svm"),
        ("char", "svm", "char_svm"),
    ]:
        print(f"running {name}")
        results[name] = evaluate_baseline(train, valid, test, kind, classifier)
        print(
            name,
            "valid_macro_f1", round(results[name]["valid"]["macro_f1"], 5),
            "test_macro_f1", round(results[name]["test"]["macro_f1"], 5),
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
