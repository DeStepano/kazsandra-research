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
    if "text" not in df.columns:
        raise ValueError(f"{path} has no text column")
    source_col = text_col if text_col in df.columns else "text"
    df["text"] = df[source_col].fillna(df["text"]).astype(str)
    return df


def load_splits(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(data_dir)
    return {split: load_split(root / name) for split, name in SPLIT_FILES.items()}


def validate_official_splits(splits: dict[str, pd.DataFrame]) -> None:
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
    counts = df["label"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    if (counts <= 0).any():
        raise ValueError(f"all classes must be present: {counts.to_dict()}")
    counts = counts.astype(float)
    total = counts.sum()
    if mode == "none":
        weights = np.ones(NUM_CLASSES, dtype=np.float64)
    elif mode == "inverse":
        weights = 1.0 / counts.to_numpy()
    elif mode == "sqrt":
        weights = 1.0 / np.sqrt(counts.to_numpy())
    elif mode == "effective":
        beta = (total - 1.0) / total
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts.to_numpy()))
    else:
        raise ValueError(f"unknown class-weight mode: {mode}")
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


def dedup_test_mask(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    train_norm = set(train["text"].map(normalize_text))
    valid_norm = set(valid["text"].map(normalize_text))
    test_norm = test["text"].map(normalize_text)
    cross = test_norm.isin(train_norm | valid_norm)
    within = test_norm.duplicated(keep="first")
    return (~cross & ~within).to_numpy()


RATING_HINT = re.compile(
    r"(?<!\d)[1-5](?!\d)\s*(?:/\s*5|из\s*5|★|⭐|звезд\w*|жұлдыз\w*)"
    r"|\b(?:ставлю|оценка|рейтинг|баға|бағам|пять|бес|төрт|үш|екі|бір)\b"
    r"[^.!?]{0,24}?(?<!\d)[1-5](?!\d)",
    re.IGNORECASE,
)


def mask_rating_hints(text: object) -> str:
    return RATING_HINT.sub("___", str(text))
