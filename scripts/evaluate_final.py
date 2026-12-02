#!/usr/bin/env python3
"""Phase 1 final evaluation: official test, dedup, domain, paired bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kazsandra.data import add_normalized, dedup_test_mask, load_splits
from kazsandra.ensemble import ensemble_logits, load_model_arrays
from kazsandra.metrics import (
    bootstrap_ci,
    group_bootstrap_ci,
    paired_bootstrap,
    report,
    tune_bias,
)

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results" / "logits"
METRICS = ROOT / "results" / "metrics"
DATA = ROOT / "data"
MODELS = ["base", "seed_123", "seed_2024", "mbert", "no_weights", "mdeberta"]
COMBOS = {
    "base": ["base"],
    "all6": MODELS,
    "best_by_valid": ["base", "seed_123", "seed_2024", "no_weights", "mdeberta"],
}


def cross_split_mask(train, valid, test) -> np.ndarray:
    """Historical dedup: drop test rows whose normalized text appears in train or valid."""
    seen = set(train["norm"]) | set(valid["norm"])
    return (~test["norm"].isin(seen)).to_numpy()


def main() -> None:
    arrays = {
        model: {
            split: load_model_arrays(LOGITS, model, split)
            for split in ("valid", "test")
        }
        for model in MODELS
    }
    valid_labels = arrays["base"]["valid"]["labels"]
    test_labels = arrays["base"]["test"]["labels"]
    output: dict = {
        "official": {},
        "dedup": {},
        "dedup_strict": {},
        "domain": {},
        "bootstrap": {},
    }

    for name, names in COMBOS.items():
        valid_logits = ensemble_logits(arrays, names, "valid")
        test_logits = ensemble_logits(arrays, names, "test")
        bias, valid_tuned = tune_bias(valid_labels, valid_logits)
        test_pred = (test_logits + bias).argmax(axis=1)
        output["official"][name] = {
            "models": names,
            "rows": len(test_labels),
            "valid_macro_f1_tuned": float(valid_tuned),
            "bias": np.round(bias, 3).tolist(),
            "test_raw": report(test_labels, test_logits.argmax(axis=1)),
            "test_tuned": report(test_labels, test_pred),
        }
        print(
            name,
            "valid", round(valid_tuned, 5),
            "test", round(output["official"][name]["test_tuned"]["macro_f1"], 5),
        )

    splits = load_splits(DATA)
    splits = {split: add_normalized(frame) for split, frame in splits.items()}
    test = splits["test"]
    if len(test) != len(test_labels):
        raise ValueError("test CSV and saved logits are not aligned")
    cross = cross_split_mask(splits["train"], splits["valid"], test)
    strict = dedup_test_mask(splits["train"], splits["valid"], test)
    output["dedup"]["definition"] = "test rows absent from train+valid normalized text"
    output["dedup_strict"]["definition"] = (
        "cross-split exclusion plus within-test first-occurrence dedup"
    )
    for name, names in COMBOS.items():
        bias = np.array(output["official"][name]["bias"])
        pred = (ensemble_logits(arrays, names, "test") + bias).argmax(axis=1)
        output["dedup"][name] = {
            "rows": int(cross.sum()),
            "test_tuned": report(test_labels[cross], pred[cross]),
        }
        output["dedup_strict"][name] = {
            "rows": int(strict.sum()),
            "test_tuned": report(test_labels[strict], pred[strict]),
        }
        print(
            name,
            "dedup", round(output["dedup"][name]["test_tuned"]["macro_f1"], 5),
            output["dedup"][name]["rows"],
            "strict", round(output["dedup_strict"][name]["test_tuned"]["macro_f1"], 5),
            output["dedup_strict"][name]["rows"],
        )

    for domain in sorted(test["domain"].astype(str).unique()):
        domain_mask = test["domain"].astype(str).to_numpy() == domain
        output["domain"][domain] = {
            "rows": int(domain_mask.sum()),
            "base": report(
                test_labels[domain_mask],
                (ensemble_logits(arrays, ["base"], "test")
                 + np.array(output["official"]["base"]["bias"])).argmax(axis=1)[domain_mask],
            ),
            "all6": report(
                test_labels[domain_mask],
                (ensemble_logits(arrays, MODELS, "test")
                 + np.array(output["official"]["all6"]["bias"])).argmax(axis=1)[domain_mask],
            ),
        }

    base_pred = (
        ensemble_logits(arrays, ["base"], "test")
        + np.array(output["official"]["base"]["bias"])
    ).argmax(axis=1)
    all6_pred = (
        ensemble_logits(arrays, MODELS, "test")
        + np.array(output["official"]["all6"]["bias"])
    ).argmax(axis=1)
    output["bootstrap"] = {
        "base_ci": bootstrap_ci(test_labels, base_pred, n=10000, seed=42),
        "all6_ci": bootstrap_ci(test_labels, all6_pred, n=10000, seed=42),
        "paired_all6_minus_base": paired_bootstrap(
            test_labels, all6_pred, base_pred, n=10000, seed=42
        ),
        "group_all6": group_bootstrap_ci(
            test_labels, all6_pred, test["norm"].to_numpy(), n=10000, seed=42
        ),
        "group_base": group_bootstrap_ci(
            test_labels, base_pred, test["norm"].to_numpy(), n=10000, seed=42
        ),
    }

    METRICS.mkdir(parents=True, exist_ok=True)
    target = METRICS / "final_phase1.json"
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", target)


if __name__ == "__main__":
    main()
