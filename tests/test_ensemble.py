import numpy as np
import pytest

from kazsandra.ensemble import (
    average_probabilities,
    average_temperature_probabilities,
    corn_logits_to_class_logits,
    ensemble_logits,
    enumerate_subsets,
    load_model_arrays,
    probabilities_to_logits,
    softmax,
    temperature_scale,
    validate_probabilities,
    weighted_probabilities,
)


def _save_model(tmp_path, prefix, split, logits, labels):
    np.save(tmp_path / f"{prefix}_{split}_logits.npy", logits)
    np.save(tmp_path / f"{prefix}_{split}_labels.npy", labels)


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


@pytest.mark.parametrize(
    "weights",
    [[-0.5, 1.5], [np.nan, 1.0], [np.inf, 1.0]],
)
def test_weighted_probabilities_rejects_invalid_weights(weights):
    logits = np.zeros((1, 5))
    with pytest.raises(ValueError):
        weighted_probabilities([logits, logits], weights)


def test_temperature_scaling_preserves_argmax():
    logits = np.array([[0.1, 0.2, 5.0], [3.0, 0.0, -1.0]])
    scaled = temperature_scale(logits, 2.0)
    assert np.array_equal(scaled.argmax(axis=1), logits.argmax(axis=1))


def test_load_model_arrays_resolves_mdeberta_alias(tmp_path):
    for split in ("valid", "test"):
        logits = np.arange(10, dtype=np.float64).reshape(2, 5) / 10
        labels = np.array([0, 4], dtype=np.int64)
        _save_model(tmp_path, "mdeberta_base_ce", split, logits, labels)

    arrays = load_model_arrays(tmp_path, "mdeberta", "valid")

    assert np.array_equal(arrays["logits"], logits)
    assert np.array_equal(arrays["labels"], labels)


def test_load_model_arrays_rejects_wrong_class_count(tmp_path):
    _save_model(
        tmp_path,
        "mdeberta_base_ce",
        "valid",
        np.zeros((2, 4)),
        np.array([0, 1]),
    )
    with pytest.raises(ValueError, match="5-class"):
        load_model_arrays(tmp_path, "mdeberta", "valid")


def test_load_model_arrays_rejects_label_length_mismatch(tmp_path):
    _save_model(
        tmp_path,
        "mdeberta_base_ce",
        "valid",
        np.zeros((2, 5)),
        np.array([0]),
    )
    with pytest.raises(ValueError, match="length mismatch"):
        load_model_arrays(tmp_path, "mdeberta", "valid")


def test_ensemble_logits_matches_probability_average_for_one_model():
    logits = np.array(
        [[1.0, 2.0, 3.0, 0.0, -1.0], [-2.0, 0.0, 1.0, 2.0, 0.5]]
    )
    arrays = {"mdeberta": {"valid": {"logits": logits}}}

    result = ensemble_logits(arrays, ["mdeberta"], "valid")
    expected = probabilities_to_logits(average_probabilities([logits]))

    assert np.allclose(result, expected)


def test_ensemble_logits_matches_probability_average_for_two_models():
    left = np.array([[1.0, 2.0, 3.0, 0.0, -1.0], [-2.0, 0.0, 1.0, 2.0, 0.5]])
    right = np.array([[0.5, -1.0, 2.0, 1.0, 0.0], [3.0, 1.0, -2.0, 0.0, 0.5]])
    arrays = {
        "base": {"test": {"logits": left}},
        "seed_123": {"test": {"logits": right}},
    }

    result = ensemble_logits(arrays, ["base", "seed_123"], "test")
    expected = probabilities_to_logits(average_probabilities([left, right]))

    assert np.allclose(result, expected)


def test_corn_logits_convert_to_five_class_probabilities():
    logits = np.array([[10.0, 10.0, 10.0, 10.0], [-10.0, 10.0, 10.0, 10.0]])
    result = corn_logits_to_class_logits(logits)
    probabilities = np.exp(result)

    assert result.shape == (2, 5)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities.argmax(axis=1).tolist() == [4, 0]


def test_corn_logits_reject_wrong_shape():
    with pytest.raises(ValueError, match="CORN"):
        corn_logits_to_class_logits(np.zeros((2, 5)))


def test_enumerate_subsets_is_complete_and_deterministic():
    names = ["a", "b", "c"]
    subsets = enumerate_subsets(names)
    assert len(subsets) == 7
    assert subsets[0] == ("a",)
    assert subsets[-1] == ("a", "b", "c")
    assert enumerate_subsets(names) == subsets


def test_average_temperature_probabilities_applies_shared_temperature():
    left = np.array([[2.0, 0.0, 0.0, 0.0, 0.0]])
    right = np.array([[0.0, 2.0, 0.0, 0.0, 0.0]])
    result = average_temperature_probabilities([left, right], 2.0)
    expected = 0.5 * softmax(left / 2.0) + 0.5 * softmax(right / 2.0)
    np.testing.assert_allclose(result, expected)
    validate_probabilities(result)
