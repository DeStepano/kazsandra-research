import pandas as pd
import pytest


@pytest.fixture
def splits():
    train = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d", "e", "h"],
            "text_cleaned": ["a", "b", "c", "d", "e", "h"],
            "label": [0, 1, 2, 3, 4, 4],
            "domain": ["appstore", "appstore", "market", "bookstore", "market", "market"],
        }
    )
    valid = pd.DataFrame(
        {
            "text": ["a", "e"],
            "text_cleaned": ["a", "e"],
            "label": [0, 3],
            "domain": ["appstore", "mapping"],
        }
    )
    test = pd.DataFrame(
        {
            "text": ["b", "f", "g", "g"],
            "text_cleaned": ["b", "f", "g", "g"],
            "label": [1, 4, 2, 3],
            "domain": ["appstore", "market", "market", "market"],
        }
    )
    return {"train": train, "valid": valid, "test": test}
