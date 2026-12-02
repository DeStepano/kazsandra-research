"""Frozen benchmark constants for KazSAnDRA score classification."""

NUM_CLASSES = 5
CLASS_IDS = (0, 1, 2, 3, 4)
RATING_BY_CLASS = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}

SPLIT_FILES = {
    "train": "06_sc_train_ib.csv",
    "valid": "09_sc_valid.csv",
    "test": "10_sc_test.csv",
}

OFFICIAL_ROWS = {"train": 140126, "valid": 17516, "test": 17516}
PRIMARY_METRIC = "macro_f1"
PUBLISHED_FIVE_CLASS_MACRO_F1 = 0.39
