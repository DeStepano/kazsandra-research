import pandas as pd

from kazsandra.baselines import evaluate_baseline


def test_word_svm_learns_separable_synthetic_data():
    rows = []
    for label, word in [(0, "ужасно"), (1, "плохо"), (2, "средне"), (3, "хорошо"), (4, "отлично")]:
        for _ in range(20):
            rows.append({"text": f"{word} отзыв {label}", "label": label})
    frame = pd.DataFrame(rows)
    train = frame.sample(frac=0.7, random_state=42)
    rest = frame.drop(train.index).sample(frac=1.0, random_state=42)
    valid = rest.iloc[: len(rest) // 2]
    test = rest.iloc[len(rest) // 2 :]
    result = evaluate_baseline(train, valid, test, kind="word", classifier="svm")
    assert result["test"]["macro_f1"] > 0.8
