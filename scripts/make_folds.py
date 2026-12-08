#!/usr/bin/env python3
"""Create deterministic group-aware and random cross-validation folds.

Only row indices, fold ids, and hashed group ids are written; raw review text
is not stored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from kazsandra.data import add_normalized, load_splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "folds"
N_SPLITS = 5
SEED = 42


def main() -> None:
    train = add_normalized(load_splits(DATA)["train"])
    labels = train["label"].to_numpy()
    groups = pd.factorize(train["norm"], sort=True)[0]
    OUT.mkdir(parents=True, exist_ok=True)

    group_fold = np.full(len(train), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, valid_idx) in enumerate(splitter.split(train, labels, groups)):
        group_fold[valid_idx] = fold
    if (group_fold < 0).any():
        raise RuntimeError("group folds did not cover all rows")

    random_fold = np.full(len(train), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, valid_idx) in enumerate(splitter.split(train, labels)):
        random_fold[valid_idx] = fold
    if (random_fold < 0).any():
        raise RuntimeError("random folds did not cover all rows")

    pd.DataFrame(
        {"row_id": np.arange(len(train)), "fold": group_fold, "group_id": groups}
    ).to_csv(OUT / "group_folds.csv", index=False)
    pd.DataFrame({"row_id": np.arange(len(train)), "fold": random_fold}).to_csv(
        OUT / "random_folds.csv", index=False
    )

    summary = {
        "rows": int(len(train)),
        "splits": N_SPLITS,
        "seed": SEED,
        "groups": int(len(np.unique(groups))),
        "group_fold_counts": {
            str(fold): int((group_fold == fold).sum()) for fold in range(N_SPLITS)
        },
        "random_fold_counts": {
            str(fold): int((random_fold == fold).sum()) for fold in range(N_SPLITS)
        },
        "group_label_counts": {
            str(fold): {
                str(label): int(((group_fold == fold) & (labels == label)).sum())
                for label in range(5)
            }
            for fold in range(N_SPLITS)
        },
    }
    (OUT / "fold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("saved", OUT / "group_folds.csv", OUT / "random_folds.csv")
    print("group fold counts", summary["group_fold_counts"])


if __name__ == "__main__":
    main()
