from kazsandra.constants import (
    NUM_CLASSES,
    CLASS_IDS,
    RATING_BY_CLASS,
    SPLIT_FILES,
    OFFICIAL_ROWS,
    PRIMARY_METRIC,
)


def test_class_mapping_is_zero_based_to_one_based_rating():
    assert NUM_CLASSES == 5
    assert CLASS_IDS == (0, 1, 2, 3, 4)
    assert RATING_BY_CLASS == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}


def test_official_split_rows_are_frozen():
    assert SPLIT_FILES == {
        "train": "06_sc_train_ib.csv",
        "valid": "09_sc_valid.csv",
        "test": "10_sc_test.csv",
    }
    assert OFFICIAL_ROWS == {"train": 140126, "valid": 17516, "test": 17516}
    assert sum(OFFICIAL_ROWS.values()) == 175158
    assert PRIMARY_METRIC == "macro_f1"
