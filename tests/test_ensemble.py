import numpy as np

from kazsandra.ensemble import (
    average_probabilities,
    softmax,
    temperature_scale,
    weighted_probabilities,
)


def test_softmax_rows_sum_to_one():
    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    probabilities = softmax(logits)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_average_of_identical_logits_is_same_distribution():
    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    average = average_probabilities([logits, logits])
    assert np.allclose(average, softmax(logits))


def test_weighted_probabilities_respect_weights():
    left = np.array([[10.0, 0.0, 0.0]])
    right = np.array([[0.0, 10.0, 0.0]])
    result = weighted_probabilities([left, right], [0.9, 0.1])
    assert result[0, 0] > result[0, 1] > result[0, 2]


def test_temperature_scaling_preserves_argmax():
    logits = np.array([[0.1, 0.2, 5.0], [3.0, 0.0, -1.0]])
    scaled = temperature_scale(logits, 2.0)
    assert np.array_equal(scaled.argmax(axis=1), logits.argmax(axis=1))
