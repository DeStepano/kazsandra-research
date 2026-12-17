#!/usr/bin/env python3
"""Compare raw and calibrated Phase 2/Phase 4 ensembles with all6.

Both modes use the same official test rows. The raw comparison applies
argmax directly; the calibrated comparison applies validation-only class
biases. Group-bootstrap intervals resample normalized-text groups.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.data import add_normalized, load_splits
from kazsandra.ensemble import MODELS, ensemble_logits, load_model_arrays
from kazsandra.metrics import paired_group_bootstrap, report

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"
PHASE4 = ["xlmr_repro", "kazbert", "hierarchical", "mdeberta_raw_domain", "xlmr_sqrt"]
PHASE2 = list(MODELS) + ["xlmr_sqrt", "xlmr_mlm", "xlmr_repro"]
PRIMARY = ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"]
N_BOOTSTRAP = 10_000
SEED = 42


def load_arrays(names: list[str]) -> dict:
    arrays = {}
    for name in names:
        arrays[name] = {
            split: load_model_arrays(LOGITS, name, split)
            for split in ("valid", "test")
        }
    return arrays


def main() -> None:
    names = sorted(set(list(MODELS) + PHASE2 + PHASE4))
    arrays = load_arrays(names)
    labels = arrays["base"]["test"]["labels"]
    splits = load_splits(DATA)
    test = add_normalized(splits["test"])
    if len(test) != len(labels):
        raise ValueError("test CSV and saved labels are not aligned")
    if not np.array_equal(test["label"].to_numpy(), labels):
        raise ValueError("test CSV labels and saved labels are not aligned")
    groups = test["norm"].to_numpy()

    all6_raw_logits = ensemble_logits(arrays, list(MODELS), "test")
    phase2_raw_logits = ensemble_logits(arrays, PHASE2, "test")
    phase4_raw_logits = ensemble_logits(arrays, PHASE4, "test")

    final = json.loads((METRICS / "final_phase1.json").read_text(encoding="utf-8"))
    primary_vs_xlmr = json.loads(
        (METRICS / "primary_vs_xlmr.json").read_text(encoding="utf-8")
    )
    phase2_metrics = json.loads(
        (METRICS / "new_models_ensemble.json").read_text(encoding="utf-8")
    )
    phase4_metrics = json.loads(
        (METRICS / "phase4_final_test_exploratory.json").read_text(encoding="utf-8")
    )
    all6_bias = np.array(final["official"]["all6"]["bias"], dtype=np.float64)
    primary_bias = np.array(primary_vs_xlmr["primary"]["bias"], dtype=np.float64)
    phase2_bias = np.array(
        phase2_metrics["ensembles"]["all6_plus_sqrt_mlm_repro"]["bias"],
        dtype=np.float64,
    )
    phase4_bias = np.array(phase4_metrics["bias"], dtype=np.float64)

    all6_raw = all6_raw_logits.argmax(axis=1)
    phase2_raw = phase2_raw_logits.argmax(axis=1)
    phase4_raw = phase4_raw_logits.argmax(axis=1)
    primary_cal = (
        ensemble_logits(arrays, PRIMARY, "test") + primary_bias
    ).argmax(axis=1)
    all6_cal = (all6_raw_logits + all6_bias).argmax(axis=1)
    phase2_cal = (phase2_raw_logits + phase2_bias).argmax(axis=1)
    phase4_cal = (phase4_raw_logits + phase4_bias).argmax(axis=1)

    comparisons = {
        "phase4_raw_minus_all6_raw": {
            **paired_group_bootstrap(
                labels, phase4_raw, all6_raw, groups,
                n=N_BOOTSTRAP, seed=SEED,
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "mode": "raw",
        },
        "phase2_raw_minus_all6_raw": {
            **paired_group_bootstrap(
                labels, phase2_raw, all6_raw, groups,
                n=N_BOOTSTRAP, seed=SEED,
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "mode": "raw",
        },
        "phase4_raw_minus_official_xlmr_raw": {
            **paired_group_bootstrap(
                labels, phase4_raw, arrays["xlmr_repro"]["test"]["logits"].argmax(axis=1), groups,
                n=N_BOOTSTRAP, seed=SEED,
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "mode": "raw",
        },
        "phase4_calibrated_minus_all6_calibrated": {
            **paired_group_bootstrap(
                labels, phase4_cal, all6_cal, groups,
                n=N_BOOTSTRAP, seed=SEED,
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "mode": "calibrated",
        },
        "phase2_calibrated_minus_primary_calibrated": {
            **paired_group_bootstrap(
                labels, phase2_cal, primary_cal, groups,
                n=N_BOOTSTRAP, seed=SEED,
            ),
            "n": N_BOOTSTRAP,
            "seed": SEED,
            "mode": "calibrated",
        },
    }

    output = {
        "rows": int(len(labels)),
        "bootstrap": {"n": N_BOOTSTRAP, "seed": SEED},
        "models": {
            "all6": list(MODELS),
            "phase2": PHASE2,
            "phase4": PHASE4,
            "primary": PRIMARY,
        },
        "scores": {
            "all6_raw": report(labels, all6_raw),
            "phase2_raw": report(labels, phase2_raw),
            "phase4_raw": report(labels, phase4_raw),
            "primary_calibrated": report(labels, primary_cal),
            "all6_calibrated": report(labels, all6_cal),
            "phase2_calibrated": report(labels, phase2_cal),
            "phase4_calibrated": report(labels, phase4_cal),
        },
        "biases": {
            "all6": all6_bias.tolist(),
            "primary": primary_bias.tolist(),
            "phase2": phase2_bias.tolist(),
            "phase4": phase4_bias.tolist(),
        },
        "comparisons": comparisons,
    }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "test_mode_comparisons.json"
    target.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("saved", target)
    for name, value in comparisons.items():
        print(
            name,
            "delta", round(value["delta"], 8),
            "95% CI", [round(value["low"], 8), round(value["high"], 8)],
        )


if __name__ == "__main__":
    main()
