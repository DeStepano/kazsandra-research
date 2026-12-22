#!/usr/bin/env python3
"""Reconstruct RemBERT F1 and dependence-sensitivity bounds from the published SC confusion matrix."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from kazsandra.metrics import per_class_scores

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
# Yeshpanov & Varol (2024), Table 13. True ratings in rows, predictions in columns.
REMBERT = np.array([
    [1379, 145, 132, 64, 784],
    [182, 55, 56, 25, 172],
    [173, 54, 118, 65, 310],
    [110, 39, 90, 169, 731],
    [564, 59, 165, 297, 11578],
])


def ordinal_errors(confusion):
    """Mean absolute star error per review and with equal weight per true rating."""
    matrix = np.asarray(confusion)
    support = matrix.sum(axis=1)
    if np.any(support == 0):
        raise ValueError("Macro-MAE requires observations for every rating")
    distance = np.abs(np.subtract.outer(np.arange(len(matrix)), np.arange(len(matrix))))
    total = (matrix * distance).sum(axis=1)
    return {"mae": float(total.sum() / support.sum()), "macro_mae": float((total / support).mean())}


def macro_f1_from_confusion(matrix) -> float:
    matrix = np.asarray(matrix, dtype=np.int64)
    tp = np.diag(matrix)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros(matrix.shape[0], dtype=np.float64),
        where=denominator > 0,
    )
    return float(f1.mean())


def simulate_macro_f1(confusion, simulations: int = 100_000, seed: int = 42):
    """Class-conditional multinomial simulation with fixed test supports."""
    matrix = np.asarray(confusion, dtype=np.int64)
    supports = matrix.sum(axis=1)
    probabilities = matrix / supports[:, None]
    rng = np.random.default_rng(seed)
    values = np.empty(simulations, dtype=np.float64)
    for index in range(simulations):
        draw = np.array(
            [rng.multinomial(supports[row], probabilities[row]) for row in range(5)]
        )
        values[index] = macro_f1_from_confusion(draw)
    return values


def compare(primary, simulations: int = 100_000, seed: int = 42):
    published = per_class_scores(REMBERT)
    reference = published["f1"]
    result = {
        "source": "https://aclanthology.org/2024.lrec-main.844.pdf#page=7",
        "table": 13,
        "scope": "Descriptive only. The matrix does not identify paired predictions.",
        "support": published["support"].tolist(),
        "rembert_per_rating_f1": reference.tolist(),
        "rembert_macro_f1": float(reference.mean()),
        "rembert_ordinal_errors": ordinal_errors(REMBERT),
    }
    for mode in ("test_raw", "test_tuned"):
        scores = per_class_scores(np.array(primary[mode]["confusion"]))
        if not np.array_equal(scores["support"], published["support"]):
            raise ValueError("Rating supports differ from the published SC test split")
        delta = scores["f1"] - reference
        result[mode] = {
            "primary_per_rating_f1": scores["f1"].tolist(),
            "primary_macro_f1": float(scores["f1"].mean()),
            "primary_ordinal_errors": ordinal_errors(primary[mode]["confusion"]),
            "per_rating_delta": delta.tolist(),
            "macro_f1_delta": float(delta.mean()),
        }

    primary_matrix = np.asarray(primary["test_tuned"]["confusion"], dtype=np.int64)
    primary_values = simulate_macro_f1(primary_matrix, simulations=simulations, seed=seed)
    rembert_values = simulate_macro_f1(REMBERT, simulations=simulations, seed=seed + 1)
    raw_values = simulate_macro_f1(
        primary["test_raw"]["confusion"], simulations=simulations, seed=seed + 2
    )
    raw_sd = float(raw_values.std(ddof=1))
    primary_sd = float(primary_values.std(ddof=1))
    rembert_sd = float(rembert_values.std(ddof=1))
    delta = float(result["test_tuned"]["macro_f1_delta"])
    raw_delta = float(result["test_raw"]["macro_f1_delta"])
    z = float(norm.ppf(0.975))
    raw_half = float(z * (raw_sd + rembert_sd))
    worst_half = float(z * (primary_sd + rembert_sd))
    zero_cov_half = float(z * np.sqrt(primary_sd**2 + rembert_sd**2))
    best_half = float(z * abs(primary_sd - rembert_sd))
    result["uncertainty"] = {
        "method": (
            "class-conditional multinomial simulation with fixed official test "
            "supports; normal-approximation Cauchy-Schwarz bounds for unknown "
            "dependence between systems"
        ),
        "simulations": simulations,
        "seed": seed,
        "seeds": {"primary": seed, "rembert": seed + 1, "primary_raw": seed + 2},
        "primary_raw_sampling_sd": raw_sd,
        "primary_sampling_sd": primary_sd,
        "rembert_sampling_sd": rembert_sd,
        "observed_calibrated_delta": delta,
        "zero_covariance_95ci": [delta - zero_cov_half, delta + zero_cov_half],
        "worst_case_dependence_95ci": [delta - worst_half, delta + worst_half],
        "best_case_dependence_95ci": [delta - best_half, delta + best_half],
        "worst_case_z": float(delta / (primary_sd + rembert_sd)),
        "worst_case_two_sided_normal_p": float(
            2 * norm.sf(delta / (primary_sd + rembert_sd))
        ),
        "separate_95ci": {
            "primary": np.percentile(primary_values, [2.5, 97.5]).tolist(),
            "rembert": np.percentile(rembert_values, [2.5, 97.5]).tolist(),
        },
        "observed_raw_delta": raw_delta,
        "raw_worst_case_dependence_95ci": [raw_delta - raw_half, raw_delta + raw_half],
        "note": (
            "Sensitivity analysis, not a paired test. The published matrix has no "
            "row identifiers. The SD bound alone does not guarantee 95% coverage. "
            "Intervals assume approximate normality of the difference and independent reviews within classes."
        ),
    }
    return result


if __name__ == "__main__":
    primary = json.loads((METRICS / "primary_vs_xlmr.json").read_text())["primary"]
    output = METRICS / "published_rembert.json"
    output.write_text(json.dumps(compare(primary), indent=2) + "\n", encoding="utf-8")
    print("saved", output)
