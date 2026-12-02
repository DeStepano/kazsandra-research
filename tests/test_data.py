import numpy as np
import pandas as pd
import pytest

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


def test_load_split_prefers_cleaned_text_over_raw(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame(
        {"text": ["raw"], "text_cleaned": ["cleaned"], "label": [1]}
    ).to_csv(path, index=False)
    loaded = load_split(path)
    assert loaded["text"].tolist() == ["cleaned"]


def test_load_split_fills_missing_cleaned_from_raw(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame(
        {"text": ["raw"], "text_cleaned": [np.nan], "label": [1]}
    ).to_csv(path, index=False)
    loaded = load_split(path)
    assert loaded["text"].tolist() == ["raw"]


def test_load_split_supports_cleaned_only_csv(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"text_cleaned": ["cleaned"], "label": [1]}).to_csv(
        path, index=False
    )
    loaded = load_split(path)
    assert loaded["text"].tolist() == ["cleaned"]


def test_load_split_requires_a_text_column(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"label": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="neither"):
        load_split(path)


def test_validate_official_splits_rejects_wrong_rows(splits):
    try:
        validate_official_splits(splits)
    except ValueError as exc:
        assert "expected" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_official_splits_rejects_missing_split(splits):
    del splits["valid"]
    with pytest.raises(ValueError, match="missing split: valid"):
        validate_official_splits(splits)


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


def test_none_weights_allow_missing_classes():
    df = pd.DataFrame({"label": [0, 1, 2, 4]})
    expected = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    assert class_weights(df, mode="none") == expected


def test_effective_weights_require_all_classes():
    df = pd.DataFrame({"label": [0, 1, 2, 4]})
    with pytest.raises(ValueError, match="all classes must be present"):
        class_weights(df, mode="effective")


def test_normalize_text_removes_punctuation_and_case():
    assert normalize_text("  ПРИВЕТ!!! 5★ ") == "привет 5"


def test_dedup_test_mask_removes_cross_split_exact_text(splits):
    mask = dedup_test_mask(splits["train"], splits["valid"], splits["test"])
    assert mask.tolist() == [False, True, True, False]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("оценка приложения версия 2.0", "оценка приложения версия 2.0"),
        ("оценка 5 000 рублей", "оценка 5 000 рублей"),
        ("4.5 звезды", "4.5 звезды"),
        ("1-5 звезд", "1-5 звезд"),
        ("5 звёзд", "___"),
        ("⭐⭐⭐⭐⭐", "___"),
        ("ставлю 5 звезд", "ставлю ___"),
        ("5 звёзд, версия 2.0", "___, версия 2.0"),
        ("5/5", "___"),
        ("4 из 5", "___"),
    ],
)
def test_mask_rating_hints_contract(text, expected):
    assert mask_rating_hints(text) == expected
