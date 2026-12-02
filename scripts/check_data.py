#!/usr/bin/env python3
"""Validate official splits and write the label/domain/weight audit."""

from __future__ import annotations

import json
from pathlib import Path

from kazsandra.constants import RATING_BY_CLASS
from kazsandra.data import (
    class_counts,
    class_weights,
    load_splits,
    validate_official_splits,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "metrics"


def main() -> None:
    splits = load_splits(DATA)
    validate_official_splits(splits)
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {
        "label_mapping": {str(k): v for k, v in RATING_BY_CLASS.items()},
        "splits": {},
    }
    for split, frame in splits.items():
        counts = class_counts(frame)
        audit["splits"][split] = {
            "rows": int(len(frame)),
            "class_counts": counts,
            "class_pct": {
                int(k): round(100.0 * v / len(frame), 2) for k, v in counts.items()
            },
            "inverse_weights": class_weights(frame, mode="inverse"),
            "sqrt_weights": class_weights(frame, mode="sqrt"),
            "domains": {
                str(k): int(v)
                for k, v in frame.get("domain", {}).value_counts().items()
            }
            if "domain" in frame.columns
            else {},
        }
    target = OUT / "data_integrity.json"
    target.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit["splits"]["test"], indent=2, ensure_ascii=False))
    print(f"saved {target}")


if __name__ == "__main__":
    main()
