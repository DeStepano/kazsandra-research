import numpy as np
import pandas as pd

from kazsandra.data import (
    class_counts,
    class_weights,
    dedup_test_mask,
    load_split,
    mask_rating_hints,
    normalize_text,
    validate_official_splits,
)


def test_load_split_uses_cleaned_text_and_integer_labels(tmp_path, splits):
    path = tmp_path / "train.csv"
    splits["train"].to_csv(path, index=False)
    loaded = load_split(path)
    assert loaded["label"].dtype.kind == "i"
    assert loaded["text"].tolist() == ["a", "b", "c", "d", "e", "h"]


def test_validate_official_splits_rejects_wrong_rows(splits):
    try:
        validate_official_splits(splits)
    except ValueError as exc:
        assert "expected" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_class_counts_are_zero_based(splits):
    assert class_counts(splits["train"]) == {0: 1, 1: 1, 2: 1, 3: 1, 4: 2}


def test_inverse_weights_give_rare_classes_more_weight(splits):
    weights = class_weights(splits["train"], mode="inverse")
    assert weights[1] > weights[4]
    assert abs(sum(weights.values()) / 5.0 - 1.0) < 1e-12


def test_sqrt_weights_are_less_extreme_than_inverse(splits):
    inverse = class_weights(splits["train"], mode="inverse")
    sqrt = class_weights(splits["train"], mode="sqrt")
    assert sqrt[1] < inverse[1]


def test_normalize_text_removes_punctuation_and_case():
    assert normalize_text("  ПРИВЕТ!!! 5★ ") == "привет 5"


def test_dedup_test_mask_removes_cross_split_exact_text(splits):
    for frame in splits.values():
        frame["norm"] = frame["text"].map(normalize_text)
    mask = dedup_test_mask(splits["train"], splits["valid"], splits["test"])
    assert mask.tolist() == [False, True, True, False]


def test_mask_rating_hints_keeps_version_numbers():
    text = "ставлю 5 звезд, версия 2.0"
    masked = mask_rating_hints(text)
    assert "ставлю 5" not in masked
    assert "2.0" in masked
