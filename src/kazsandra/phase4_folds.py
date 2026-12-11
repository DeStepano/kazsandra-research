import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from kazsandra.data import normalize_text


def make_group_folds(labels, groups, n_splits=5, seed=42) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    folds = np.full(len(labels), -1, dtype=np.int64)
    for fold, (_, holdout) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups)
    ):
        folds[holdout] = fold
    if (folds < 0).any():
        raise RuntimeError("some rows were not assigned to a fold")
    return folds


def train_overlap_mask(train_texts, valid_texts) -> np.ndarray:
    train_set = {normalize_text(text) for text in train_texts}
    return np.array([normalize_text(text) in train_set for text in valid_texts])
