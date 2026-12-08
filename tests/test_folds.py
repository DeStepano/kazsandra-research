from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ROOT / "results" / "folds"


def test_group_folds_cover_rows_and_keep_groups_together():
    frame = pd.read_csv(FOLDS / "group_folds.csv")
    assert len(frame) == 140126
    assert sorted(frame["fold"].unique()) == [0, 1, 2, 3, 4]
    per_group = frame.groupby("group_id")["fold"].nunique()
    assert (per_group == 1).all()


def test_random_folds_cover_rows():
    frame = pd.read_csv(FOLDS / "random_folds.csv")
    assert len(frame) == 140126
    assert sorted(frame["fold"].unique()) == [0, 1, 2, 3, 4]
