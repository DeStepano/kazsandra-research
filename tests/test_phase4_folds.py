import numpy as np

from kazsandra.phase4_folds import make_group_folds, train_overlap_mask


def test_group_folds_do_not_split_a_group():
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    folds = make_group_folds(labels, groups, n_splits=2, seed=42)
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1


def test_train_overlap_mask_uses_normalized_text():
    train = ["Жақсы!", "Нашар"]
    valid = ["жақсы", "Басқа"]
    mask = train_overlap_mask(train, valid)
    assert mask.tolist() == [True, False]
