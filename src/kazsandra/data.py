"""Data loading, label mapping, dedup, and text variants for KazSAnDRA."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS, SPLIT_FILES


def load_split(path: str | Path, text_col: str = "text_cleaned") -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"{path} has no label column")
    df["label"] = df["label"].astype(int)
    cleaned = text_col if text_col in df.columns else None
    raw = "text" if "text" in df.columns else None
    if cleaned is None and raw is None:
        raise ValueError(f"{path} has neither {text_col!r} nor 'text' column")
    if cleaned is None:
        values = df[raw]
    elif raw is None:
        values = df[cleaned]
    else:
        values = df[cleaned].astype(object).fillna(df[raw])
    df["text"] = values.astype(str)
    return df


def load_splits(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(data_dir)
    return {split: load_split(root / name) for split, name in SPLIT_FILES.items()}


def validate_official_splits(splits: dict[str, pd.DataFrame]) -> None:
    for split in OFFICIAL_ROWS:
        if split not in splits:
            raise ValueError(f"missing split: {split}")
    for split, expected in OFFICIAL_ROWS.items():
        actual = len(splits[split])
        if actual != expected:
            raise ValueError(f"{split}: expected {expected} rows, got {actual}")
    for split, frame in splits.items():
        unknown = sorted(set(frame["label"].unique()) - set(range(NUM_CLASSES)))
        if unknown:
            raise ValueError(f"{split}: unknown labels {unknown}")


def class_counts(df: pd.DataFrame) -> dict[int, int]:
    counts = df["label"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    return {int(k): int(v) for k, v in counts.items()}


def class_weights(df: pd.DataFrame, mode: str = "inverse") -> dict[int, float]:
    if mode not in {"none", "inverse", "sqrt", "effective"}:
        raise ValueError(f"unknown class-weight mode: {mode}")
    counts = df["label"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    if mode == "none":
        return {i: 1.0 for i in range(NUM_CLASSES)}
    if (counts <= 0).any():
        raise ValueError(f"all classes must be present: {counts.to_dict()}")
    counts = counts.astype(float)
    total = counts.sum()
    if mode == "inverse":
        weights = 1.0 / counts.to_numpy()
    elif mode == "sqrt":
        weights = 1.0 / np.sqrt(counts.to_numpy())
    else:
        beta = (total - 1.0) / total
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts.to_numpy()))
    weights = weights / weights.mean()
    return {i: float(weights[i]) for i in range(NUM_CLASSES)}


def normalize_text(text: object) -> str:
    value = str(text).lower()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def add_normalized(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["norm"] = out["text"].map(normalize_text)
    return out


CROSS_SPLIT_DEFINITION = "test rows absent from train+valid normalized text"
STRICT_DEDUP_DEFINITION = (
    "cross-split exclusion plus within-test first-occurrence dedup"
)


def cross_split_mask(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    """Keep test rows whose normalized text is absent from train and valid."""
    train_norm = set(train["text"].map(normalize_text))
    valid_norm = set(valid["text"].map(normalize_text))
    test_norm = test["text"].map(normalize_text)
    return (~test_norm.isin(train_norm | valid_norm)).to_numpy()


def dedup_test_mask(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    test_norm = test["text"].map(normalize_text)
    within = test_norm.duplicated(keep="first")
    return (cross_split_mask(train, valid, test) & ~within.to_numpy())


RATING_PATTERNS = [
    re.compile(r"(?<![\d.,-])[1-5]\s*(?:/\s*5|из\s*5)(?![\d])", re.IGNORECASE),
    re.compile(
        r"(?<![\d.,-])[1-5](?![\d.,])\s*"
        r"(?:★|⭐|звезд\w*|звёзд\w*|жұлдыз\w*)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:★|⭐){1,5}"),
    re.compile(
        r"\b(?:ставлю|оценка|рейтинг|баға|бағам)\b[^.!?\n]{0,16}?"
        r"(?<![\d.,-])[1-5](?![\d.,])(?!\s*\d{3})",
        re.IGNORECASE,
    ),
]


def mask_rating_hints(text: object) -> str:
    masked = str(text)
    for pattern in RATING_PATTERNS:
        masked = pattern.sub("___", masked)
    return masked
