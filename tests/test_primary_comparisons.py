import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
compare = runpy.run_path(str(ROOT / "scripts/compare_published_rembert.py"))["compare"]


def read(name):
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def test_rembert_matrix_and_primary_scores_agree_with_report():
    primary = read("primary_vs_xlmr.json")["primary"]
    result = compare(primary)
    assert result["rembert_macro_f1"] == pytest.approx(0.39020917927321375)
    saved = read("published_rembert.json")
    assert result["rembert_ordinal_errors"] == saved["rembert_ordinal_errors"]
    assert result["rembert_ordinal_errors"]["macro_mae"] == pytest.approx(1.192168, abs=1e-6)
    for mode in ("test_raw", "test_tuned"):
        assert result[mode]["primary_ordinal_errors"] == saved[mode]["primary_ordinal_errors"]
        assert result[mode]["primary_macro_f1"] == pytest.approx(primary[mode]["macro_f1"])
        assert result[mode]["per_rating_delta"] == pytest.approx(saved[mode]["per_rating_delta"])
        assert result[mode]["macro_f1_delta"] == pytest.approx(saved[mode]["macro_f1_delta"])
    uncertainty = result["uncertainty"]
    assert uncertainty["simulations"] == 100000
    assert uncertainty["worst_case_dependence_95ci"][0] > 0
    assert uncertainty["zero_covariance_95ci"][0] > 0
    assert uncertainty["raw_worst_case_dependence_95ci"][0] < 0
    assert uncertainty["primary_sampling_sd"] == pytest.approx(
        saved["uncertainty"]["primary_sampling_sd"], abs=1e-5
    )
    assert uncertainty["rembert_sampling_sd"] == pytest.approx(
        saved["uncertainty"]["rembert_sampling_sd"], abs=1e-5
    )


def test_rembert_rejects_changed_test_support():
    primary = read("primary_vs_xlmr.json")["primary"]
    primary["test_tuned"]["confusion"][0][0] -= 1
    with pytest.raises(ValueError, match="supports differ"):
        compare(primary)


@pytest.mark.parametrize("key, mode", [("paired", "test_tuned"), ("paired_raw", "test_raw")])
def test_primary_and_xlmr_comparisons_use_matching_modes(key, mode):
    data = read("primary_vs_xlmr.json")
    for name, baseline in data["baselines"].items():
        pair = data[key][f"primary_minus_{name}"]
        assert pair["method"] == "paired_group_bootstrap"
        assert (pair["n"], pair["seed"]) == (10000, 42)
        assert pair["delta"] == pytest.approx(
            data["primary"][mode]["macro_f1"] - baseline[mode]["macro_f1"]
        )
        assert pair["low"] < pair["delta"] < pair["high"]


def test_primary_errors_cover_each_rating_and_match_the_paired_run():
    errors = read("error_analysis_primary.json")
    primary = read("primary_vs_xlmr.json")["primary"]["test_tuned"]
    assert errors["confusion"] == primary["confusion"]
    assert errors["rating_order"] == [1, 2, 3, 4, 5]
    assert len(errors["per_rating"]) == 5
    for index, row in enumerate(errors["per_rating"]):
        assert row["rating"] == index + 1
        assert row["support"] == primary["support"][index]
        assert row["errors"] == row["support"] - primary["confusion"][index][index]
        assert row["f1"] == pytest.approx(primary["per_class_f1"][index])
    assert sum(row["errors"] for row in errors["per_rating"]) == errors["overall"]["errors"]


def test_raw_interval_uses_raw_matrix_even_when_calibrated_predictions_change():
    primary = read("primary_vs_xlmr.json")["primary"]
    before = compare(primary, simulations=200)["uncertainty"]
    primary["test_tuned"]["confusion"] = [
        [sum(row) if i == j else 0 for j in range(5)]
        for i, row in enumerate(primary["test_raw"]["confusion"])
    ]
    after = compare(primary, simulations=200)["uncertainty"]
    assert after["primary_sampling_sd"] == 0
    assert after["primary_raw_sampling_sd"] > 0
    key = "raw_worst_case_dependence_95ci"
    assert after[key] == before[key]


def test_ordinal_error_weights_each_true_rating_equally():
    errors = runpy.run_path(str(ROOT / "scripts/compare_published_rembert.py"))["ordinal_errors"]
    # One 1-star review predicted as 5, all other reviews correctly classified.
    matrix = [[0, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0],
              [0, 0, 0, 1, 0], [0, 0, 0, 0, 16]]
    assert errors(matrix) == {"mae": 4 / 20, "macro_mae": 4 / 5}
