#!/usr/bin/env python3
"""Phase 4 CLI: nested validation selection and frozen exploratory test evaluation.

Modes:

- ``nested-cv``: validation-only repeated nested group CV; writes OOF
  probabilities/predictions, nested metrics, shortlists, fold metadata, and a
  run log.
- ``final-valid-selection``: run the same selection procedure once on the full
  official validation set, freeze the selected models plus bias and provenance,
  and write the train-overlap sensitivity analysis.
- ``final-test-eval``: load only the frozen models' test arrays, apply the
  frozen bias without refitting, and write exploratory test metrics.

The search config must never contain test paths or test split keys. Test paths
belong in the separate test config consumed only by ``final-test-eval``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS, SPLIT_FILES
from kazsandra.data import add_normalized, load_split
from kazsandra.ensemble import (
    average_probabilities,
    probabilities_to_logits,
    softmax,
    threshold_bce_logits_to_class_logits,
    validate_probabilities,
)
from kazsandra.metrics import macro_f1, repeated_paired_group_bootstrap, report
from kazsandra.phase4_data import load_manifest, load_validation_arrays
from kazsandra.phase4_folds import make_group_folds, train_overlap_mask
from kazsandra.phase4_search import ALL6, nested_evaluate, select_on_train

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_CONFIG = REPO_ROOT / "configs" / "phase4_search.yaml"
EQUAL_PROBABILITY_AGGREGATION = "equal_probability_average"
DEFAULT_RARE_CLASS_MAX_DROP = 0.01

_TEST_TOKEN = re.compile(r"[^a-z0-9]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_sha256(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _text_sha256(values) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def _tokens(value: str) -> list[str]:
    return [part for part in _TEST_TOKEN.split(value.lower()) if part]


def _looks_like_path(value: str) -> bool:
    return (
        "/" in value
        or "\\" in value
        or value.lower().endswith((".csv", ".npy", ".npz", ".json", ".yaml", ".yml"))
    )


def _contains_test_reference(value, parent_key: str | None = None) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            if {"test", "tests"} & set(_tokens(key_text)):
                return True
            if _contains_test_reference(item, key_text):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_test_reference(item, parent_key) for item in value)
    if isinstance(value, str):
        if "10_sc_test" in value.lower():
            return True
        tokens = set(_tokens(value))
        if (
            parent_key
            and "split" in set(_tokens(parent_key))
            and tokens & {"test", "tests"}
        ):
            return True
        if _looks_like_path(value):
            parts = [part for part in re.split(r"[\\/]+", value) if part]
            if any(part.lower() in {"test", "tests"} for part in parts[:-1]):
                return True
            return bool({"test", "tests"} & set(_tokens(parts[-1])))
        return False
    return False


def assert_no_test_reference(config: dict, label: str = "search config") -> None:
    if not isinstance(config, dict):
        raise TypeError(f"{label} must be a mapping")
    if _contains_test_reference(config):
        raise ValueError(
            f"{label} must not contain test paths or test split keys; "
            "put test paths in the separate test config"
        )


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"{path}: config must be a mapping")
    return config


def _get(config: dict, dotted: str):
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"config missing required key: {dotted}")
        value = value[part]
    return value


def _as_int(config: dict, dotted: str) -> int:
    value = _get(config, dotted)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"config key {dotted} must be an integer")
    return value


def _get_optional(config: dict, dotted: str, default):
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "PyYAML"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def _normalization_version(config: dict) -> str:
    value = _get(config, "data.normalization")
    if not isinstance(value, str) or not value:
        raise ValueError("config key data.normalization must be a non-empty string")
    return value


def _aggregation_rule(config: dict) -> str:
    value = _get(config, "search.aggregation")
    if value != EQUAL_PROBABILITY_AGGREGATION:
        raise ValueError(
            f"unsupported aggregation rule {value!r}; "
            f"only {EQUAL_PROBABILITY_AGGREGATION!r} is implemented"
        )
    return value


def _write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_run_log(config: dict, lines: list[str]) -> None:
    target = _resolve(_get(config, "outputs.run_log"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.writelines(f"{line}\n" for line in lines)


def load_validation_frame(config: dict) -> dict:
    data_dir = _resolve(_get(config, "data.dir"))
    valid_path = data_dir / SPLIT_FILES["valid"]
    # Load the validation CSV directly: loading every official split would read
    # the test CSV, which the search boundary forbids.
    frame = add_normalized(load_split(valid_path))
    expected_rows = _as_int(config, "data.expected_valid_rows")
    if len(frame) != expected_rows:
        raise ValueError(
            f"validation rows: expected {expected_rows}, got {len(frame)}"
        )
    labels = frame["label"].to_numpy(dtype=np.int64)
    groups, _ = pd.factorize(frame["norm"])
    return {
        "frame": frame,
        "labels": labels,
        "groups": groups.astype(np.int64),
        "normalization_version": _normalization_version(config),
        "normalization_sha256": _text_sha256(frame["norm"].tolist()),
    }


def _load_search_inputs(config: dict) -> dict:
    manifest_path = _resolve(_get(config, "logits.manifest"))
    manifest = load_manifest(manifest_path)
    logits_dir = _resolve(_get(config, "logits.dir"))
    valid = load_validation_frame(config)
    arrays = load_validation_arrays(manifest, logits_dir, valid["labels"])
    model_names = list(manifest["models"])
    missing = [name for name in ALL6 if name not in model_names]
    if missing:
        raise ValueError(f"manifest is missing all6 reference models: {missing}")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "logits_dir": logits_dir,
        "arrays": arrays,
        "model_names": model_names,
        **valid,
    }


def _overlap_info(config: dict, valid_frame: pd.DataFrame) -> dict:
    data_dir = _resolve(_get(config, "data.dir"))
    train_frame = load_split(data_dir / SPLIT_FILES["train"])
    mask = train_overlap_mask(train_frame["text"], valid_frame["text"])
    group_label_counts = valid_frame.groupby("norm")["label"].nunique()
    return {
        "mask": mask,
        "train_rows": len(train_frame),
        "overlap_rows": int(mask.sum()),
        "nonoverlap_rows": int((~mask).sum()),
        "overlap_groups": int(valid_frame.loc[mask, "norm"].nunique()),
        "conflicting_label_groups": int((group_label_counts > 1).sum()),
    }


def _search_settings(config: dict) -> dict:
    repeats = _get(config, "search.repeats")
    if (
        not isinstance(repeats, list)
        or not repeats
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in repeats)
    ):
        raise ValueError("search.repeats must be a non-empty list of integer seeds")
    return {
        "repeats": repeats,
        "outer_folds": _as_int(config, "search.outer_folds"),
        "inner_seed": _as_int(config, "search.inner_seed"),
        "k_a": _as_int(config, "search.k_a"),
        "k_b": _as_int(config, "search.k_b"),
        "bootstrap_n": _as_int(config, "search.bootstrap_n"),
        "bootstrap_seed": _as_int(config, "search.bootstrap_seed"),
        "aggregation": _aggregation_rule(config),
        "rare_class_max_drop": _as_float(
            _get_optional(
                config, "search.rare_class_max_drop", DEFAULT_RARE_CLASS_MAX_DROP
            ),
            "search.rare_class_max_drop",
        ),
        "allow_unaccepted_final": _as_bool(
            _get_optional(config, "search.allow_unaccepted_final", False),
            "search.allow_unaccepted_final",
        ),
    }


def _as_float(value, dotted: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"config key {dotted} must be a number")
    value = float(value)
    if value < 0:
        raise ValueError(f"config key {dotted} must be non-negative")
    return value


def _as_bool(value, dotted: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"config key {dotted} must be a boolean")
    return value


def _base_payload(
    config_path: Path,
    manifest_path: Path,
    mode: str,
    normalization_version: str,
) -> dict:
    return {
        "mode": mode,
        "config_sha256": _sha256(config_path),
        "manifest_sha256": _sha256(manifest_path),
        "git_commit": _git_commit(),
        "normalization_version": normalization_version,
        "aggregation_rule": EQUAL_PROBABILITY_AGGREGATION,
        "package_versions": _package_versions(),
    }


def _write_outer_folds(
    path: Path, labels, groups, fold_by_seed: dict[int, np.ndarray]
) -> None:
    frame = pd.DataFrame(
        {
            "row_id": np.arange(len(labels), dtype=np.int64),
            "group_id": np.asarray(groups, dtype=np.int64),
            "label": np.asarray(labels, dtype=np.int64),
        }
    )
    for seed, folds in fold_by_seed.items():
        frame[f"fold_seed_{seed}"] = np.asarray(folds, dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_inner_folds(path: Path, repeat_results: list[dict]) -> None:
    records = []
    for repeat in repeat_results:
        for fold in repeat["folds"]:
            for row_id, inner_fold in zip(
                fold["train_row_ids"], fold["inner_folds"]
            ):
                records.append(
                    {
                        "seed": repeat["seed"],
                        "outer_fold": fold["fold"],
                        "row_id": row_id,
                        "inner_fold": inner_fold,
                    }
                )
    frame = pd.DataFrame(records, columns=["seed", "outer_fold", "row_id", "inner_fold"])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _acceptance_report(
    repeat_results: list[dict],
    labels,
    groups,
    overlap_mask,
    bootstrap_n: int,
    bootstrap_seed: int,
    rare_class_max_drop: float,
) -> tuple[dict, dict]:
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    repeat_predictions = [
        np.asarray(result["predictions"], dtype=np.int64)
        for result in repeat_results
    ]
    repeat_all6_predictions = [
        np.asarray(result["all6_predictions"], dtype=np.int64)
        for result in repeat_results
    ]
    predictions = np.concatenate(repeat_predictions)
    all6_predictions = np.concatenate(repeat_all6_predictions)
    primary = repeated_paired_group_bootstrap(
        labels,
        repeat_predictions,
        repeat_all6_predictions,
        groups,
        n=bootstrap_n,
        seed=bootstrap_seed,
    )

    labels_stacked = np.concatenate([labels] * len(repeat_results))
    phase4_report = report(labels_stacked, predictions)
    all6_report = report(labels_stacked, all6_predictions)
    class_deltas = [
        float(phase4 - all6)
        for phase4, all6 in zip(
            phase4_report["per_class_f1"], all6_report["per_class_f1"]
        )
    ]
    rare_details = {
        f"class_{class_id}": {
            "delta": class_deltas[class_id],
            "support": int(phase4_report["support"][class_id]),
        }
        for class_id in (2, 3)
    }
    rare_guard = {
        "classes": rare_details,
        "max_absolute_drop": rare_class_max_drop,
        "passed": all(
            class_deltas[class_id] >= -rare_class_max_drop for class_id in (2, 3)
        ),
    }

    positive_folds = sum(
        1
        for result in repeat_results
        for fold in result["selections"]
        if fold["macro_f1"] > fold["all6_macro_f1"]
    )
    total_folds = sum(len(result["selections"]) for result in repeat_results)
    positive_repeats = sum(
        1
        for result in repeat_results
        if result["score"] > result["all6_score"]
    )
    fold_stability = {
        "positive_folds": int(positive_folds),
        "total_folds": int(total_folds),
        "positive_repeats": int(positive_repeats),
        "total_repeats": len(repeat_results),
        "rule": (
            "all repeats have a positive delta and at least half of the "
            "outer folds improve over all6"
        ),
        "stable": bool(
            positive_repeats == len(repeat_results)
            and positive_folds * 2 >= total_folds
        ),
    }

    nonoverlap = ~np.asarray(overlap_mask, dtype=bool)
    nonoverlap_deltas = []
    for result in repeat_results:
        predictions_rep = np.asarray(result["predictions"], dtype=np.int64)
        all6_rep = np.asarray(result["all6_predictions"], dtype=np.int64)
        if nonoverlap.any():
            delta = macro_f1(labels[nonoverlap], predictions_rep[nonoverlap]) - macro_f1(
                labels[nonoverlap], all6_rep[nonoverlap]
            )
        else:
            delta = 0.0
        nonoverlap_deltas.append(float(delta))
    nonoverlap_delta = float(np.mean(nonoverlap_deltas))
    overlap_sensitivity = {
        "overlap_rows": int(np.asarray(overlap_mask, dtype=bool).sum()),
        "nonoverlap_rows": int(nonoverlap.sum()),
        "nonoverlap_delta": nonoverlap_delta,
        "nonoverlap_repeat_deltas": nonoverlap_deltas,
        "rule": "train-nonoverlap delta must be non-negative",
        "passed": bool((not nonoverlap.any()) or nonoverlap_delta >= 0.0),
    }

    acceptance = {
        "accepted": bool(
            primary["delta"] > 0
            and primary["low"] > 0
            and fold_stability["stable"]
            and rare_guard["passed"]
            and overlap_sensitivity["passed"]
        ),
        "delta_positive": bool(primary["delta"] > 0),
        "ci_excludes_zero": bool(primary["low"] > 0),
        "fold_stability": fold_stability,
        "rare_class_guard": rare_guard,
        "train_overlap_sensitivity": overlap_sensitivity,
    }
    return primary, acceptance


def _require_nested_acceptance(config: dict, settings: dict) -> bool:
    path = _resolve(_get(config, "outputs.nested_cv"))
    if not path.exists():
        raise ValueError(
            f"nested acceptance artifact not found: {path}; "
            "final modes require an accepted nested-cv result"
        )
    try:
        nested = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"nested acceptance artifact is not valid JSON: {exc}"
        ) from exc
    acceptance = nested.get("acceptance") if isinstance(nested, dict) else None
    if isinstance(acceptance, dict) and acceptance.get("accepted") is True:
        return True
    if settings["allow_unaccepted_final"] is True:
        return False
    raise ValueError(
        "nested-cv acceptance.accepted is not true; keep all6 and stop "
        "(set search.allow_unaccepted_final: true only for an explicit audit rerun)"
    )


def run_nested_cv(config: dict, config_path: Path) -> None:
    assert_no_test_reference(config)
    settings = _search_settings(config)
    inputs = _load_search_inputs(config)
    labels = inputs["labels"]
    groups = inputs["groups"]
    arrays = inputs["arrays"]
    model_names = inputs["model_names"]
    overlap = _overlap_info(config, inputs["frame"])
    _append_run_log(
        config,
        [
            (
                f"mode=nested-cv event=start rows={len(labels)} "
                f"repeats={settings['repeats']} "
                f"inner_seed={settings['inner_seed']}"
            )
        ],
    )

    payload = _base_payload(
        config_path,
        inputs["manifest_path"],
        "nested-cv",
        inputs["normalization_version"],
    )
    payload.update(
        {
            "artifact": "phase4_nested_cv",
            "version": 1,
            "rows": len(labels),
            "groups": len(np.unique(groups)),
            "models": model_names,
            "normalization_sha256": inputs["normalization_sha256"],
            "group_sha256": _array_sha256(groups),
            "inner_seed": settings["inner_seed"],
            "search": settings,
            "repeats": [],
        }
    )
    shortlists = _base_payload(
        config_path,
        inputs["manifest_path"],
        "phase4_shortlists",
        inputs["normalization_version"],
    )
    shortlists.update(
        {
            "artifact": "phase4_shortlists",
            "version": 1,
            "inner_seed": settings["inner_seed"],
            "repeats": [],
        }
    )

    repeat_results = []
    fold_by_seed: dict[int, np.ndarray] = {}
    for seed in settings["repeats"]:
        print(f"[nested-cv] repeat seed={seed}: building outer folds", flush=True)
        outer_folds = make_group_folds(
            labels, groups, n_splits=settings["outer_folds"], seed=seed
        )
        result = nested_evaluate(
            arrays,
            model_names,
            labels,
            groups,
            outer_folds,
            k_a=settings["k_a"],
            k_b=settings["k_b"],
            inner_seed=settings["inner_seed"],
            bootstrap_n=settings["bootstrap_n"],
            bootstrap_seed=settings["bootstrap_seed"],
            progress_every=5000,
        )
        result["seed"] = seed
        repeat_results.append(result)
        fold_by_seed[seed] = outer_folds
        payload["repeats"].append(
            {
                "seed": seed,
                "pooled_macro_f1": float(result["score"]),
                "all6_macro_f1": float(result["all6_score"]),
                "delta": float(result["paired_group_bootstrap"]["delta"]),
                "paired_group_bootstrap": result["paired_group_bootstrap"],
                "selected_subset_frequency": result["subset_frequency"],
                "model_inclusion_frequency": result["model_inclusion_frequency"],
                "folds": result["selections"],
            }
        )
        shortlists["repeats"].append(
            {"seed": seed, "folds": result["selections"]}
        )
        print(
            f"[nested-cv] repeat seed={seed}: pooled_macro_f1="
            f"{result['score']:.6f} all6={result['all6_score']:.6f}",
            flush=True,
        )

    primary, acceptance = _acceptance_report(
        repeat_results,
        labels,
        groups,
        overlap["mask"],
        settings["bootstrap_n"],
        settings["bootstrap_seed"],
        settings["rare_class_max_drop"],
    )
    payload["paired_group_bootstrap"] = primary
    payload["paired_group_bootstrap_method"] = "repeated_paired_group_bootstrap"
    payload["mean_macro_f1"] = float(
        np.mean([item["pooled_macro_f1"] for item in payload["repeats"]])
    )
    payload["mean_all6_macro_f1"] = float(
        np.mean([item["all6_macro_f1"] for item in payload["repeats"]])
    )
    payload["paired_delta"] = float(primary["delta"])
    payload["acceptance"] = acceptance
    payload["train_overlap"] = {
        "train_rows": overlap["train_rows"],
        "overlap_rows": overlap["overlap_rows"],
        "nonoverlap_rows": overlap["nonoverlap_rows"],
        "overlap_groups": overlap["overlap_groups"],
        "conflicting_label_groups": overlap["conflicting_label_groups"],
    }

    subset_counts: Counter = Counter()
    model_counts: Counter = Counter()
    total_folds = 0
    for result in repeat_results:
        for item in result["subset_frequency"]:
            subset_counts[tuple(item["subset"])] += int(item["count"])
        for fold in result["selections"]:
            total_folds += 1
            for name in fold["selected_subset"]:
                model_counts[name] += 1
    payload["selected_subset_frequency"] = [
        {"subset": list(subset), "count": int(count)}
        for subset, count in sorted(
            subset_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    payload["model_inclusion_frequency"] = {
        name: float(model_counts.get(name, 0) / total_folds)
        for name in model_names
    }

    _write_json(_resolve(_get(config, "outputs.nested_cv")), payload)
    _write_json(_resolve(_get(config, "outputs.shortlists")), shortlists)

    stacked = {
        "labels": np.concatenate([labels] * len(repeat_results)).astype(np.int16),
        "groups": np.concatenate([groups] * len(repeat_results)).astype(np.int64),
        "repeat_ids": np.concatenate(
            [
                np.full(len(labels), seed, dtype=np.int64)
                for seed in settings["repeats"]
            ]
        ),
        "row_ids": np.tile(np.arange(len(labels), dtype=np.int64), len(repeat_results)),
        "fold_ids": np.concatenate(
            [fold_by_seed[seed] for seed in settings["repeats"]]
        ).astype(np.int16),
        "selected_probabilities": np.concatenate(
            [result["probabilities"] for result in repeat_results]
        ).astype(np.float32),
        "selected_predictions": np.concatenate(
            [
                np.asarray(result["predictions"], dtype=np.int64)
                for result in repeat_results
            ]
        ).astype(np.int16),
        "all6_probabilities": np.concatenate(
            [result["all6_probabilities"] for result in repeat_results]
        ).astype(np.float32),
        "all6_predictions": np.concatenate(
            [
                np.asarray(result["all6_predictions"], dtype=np.int64)
                for result in repeat_results
            ]
        ).astype(np.int16),
    }
    oof_path = _resolve(_get(config, "outputs.oof"))
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof_path, **stacked)

    _write_outer_folds(
        _resolve(_get(config, "outputs.outer_folds")), labels, groups, fold_by_seed
    )
    _write_inner_folds(
        _resolve(_get(config, "outputs.inner_folds")), payload["repeats"]
    )
    _append_run_log(
        config,
        [
            (
                f"mode=nested-cv event=finish "
                f"paired_delta={primary['delta']:.6f} "
                f"ci=[{primary['low']:.6f},{primary['high']:.6f}] "
                f"accepted={acceptance['accepted']}"
            )
        ],
    )
    print(f"[nested-cv] wrote {oof_path}", flush=True)


def run_final_valid_selection(config: dict, config_path: Path) -> None:
    assert_no_test_reference(config)
    settings = _search_settings(config)
    accepted = _require_nested_acceptance(config, settings)
    if not accepted:
        _append_run_log(
            config,
            ["mode=final-valid-selection event=acceptance_bypass"],
        )
    inputs = _load_search_inputs(config)
    labels = inputs["labels"]
    groups = inputs["groups"]
    overlap = _overlap_info(config, inputs["frame"])
    _append_run_log(
        config,
        [
            (
                f"mode=final-valid-selection event=start rows={len(labels)} "
                f"inner_seed={settings['inner_seed']}"
            )
        ],
    )
    result = select_on_train(
        inputs["arrays"],
        inputs["model_names"],
        labels,
        groups,
        k_a=settings["k_a"],
        k_b=settings["k_b"],
        inner_seed=settings["inner_seed"],
        must_include=[ALL6],
        progress_every=5000,
    )
    selected_models = list(result["selected_subset"])
    bias = np.asarray(result["bias"], dtype=np.float64)
    selected_probs = average_probabilities(
        [inputs["arrays"][name]["logits"] for name in selected_models]
    )
    raw_pred = selected_probs.argmax(axis=1)
    selected_pred = (probabilities_to_logits(selected_probs) + bias).argmax(axis=1)
    nonoverlap = ~overlap["mask"]

    payload = _base_payload(
        config_path,
        inputs["manifest_path"],
        "final-valid-selection",
        inputs["normalization_version"],
    )
    payload.update(
        {
            "artifact": "phase4_frozen_selection",
            "version": 1,
            "selected_models": selected_models,
            "selected_subset": selected_models,
            "bias": [float(value) for value in bias],
            "inner_score": float(result["inner_score"]),
            "valid_rows": len(labels),
            "validation_groups": len(np.unique(groups)),
            "normalization_sha256": inputs["normalization_sha256"],
            "group_sha256": _array_sha256(groups),
            "row_ids": list(range(len(labels))),
            "row_ids_sha256": _array_sha256(np.arange(len(labels), dtype=np.int64)),
            "inner_fold_ids": result["inner_folds"],
            "inner_fold_ids_sha256": _array_sha256(
                np.asarray(result["inner_folds"], dtype=np.int64)
            ),
            "inner_seed": settings["inner_seed"],
            "stage_a_shortlist": result["stage_a_shortlist"],
            "search": {
                "k_a": settings["k_a"],
                "k_b": settings["k_b"],
                "inner_seed": settings["inner_seed"],
                "aggregation": settings["aggregation"],
                "rare_class_max_drop": settings["rare_class_max_drop"],
            },
            "full_validation_metrics": report(labels, selected_pred),
            "full_validation_raw_metrics": report(labels, raw_pred),
        }
    )
    output_path = _resolve(_get(config, "outputs.frozen_selection"))
    _write_json(output_path, payload)

    sensitivity = _base_payload(
        config_path,
        inputs["manifest_path"],
        "phase4_train_overlap_sensitivity",
        inputs["normalization_version"],
    )
    sensitivity.update(
        {
            "artifact": "phase4_train_overlap_sensitivity",
            "version": 1,
            "selected_models": selected_models,
            "bias": [float(value) for value in bias],
            "valid_rows": len(labels),
            "train_rows": overlap["train_rows"],
            "overlap_rows": overlap["overlap_rows"],
            "nonoverlap_rows": overlap["nonoverlap_rows"],
            "overlap_groups": overlap["overlap_groups"],
            "conflicting_label_groups": overlap["conflicting_label_groups"],
            "full": report(labels, selected_pred),
            "nonoverlap": report(labels[nonoverlap], selected_pred[nonoverlap]),
            "full_raw": report(labels, raw_pred),
            "nonoverlap_raw": report(labels[nonoverlap], raw_pred[nonoverlap]),
        }
    )
    _write_json(_resolve(_get(config, "outputs.train_overlap")), sensitivity)

    _append_run_log(
        config,
        [
            (
                f"mode=final-valid-selection event=finish "
                f"selected={','.join(selected_models)} "
                f"valid_macro_f1="
                f"{payload['full_validation_metrics']['macro_f1']:.6f}"
            )
        ],
    )
    print(f"[final-valid-selection] froze {selected_models}")
    print(f"[final-valid-selection] wrote {output_path}", flush=True)


def _validate_test_labels(name: str, labels) -> np.ndarray:
    values = np.asarray(labels)
    expected = OFFICIAL_ROWS["test"]
    if values.ndim != 1 or values.shape[0] != expected:
        raise ValueError(
            f"{name}: expected {expected} test rows, got shape {values.shape}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name}: test labels must be integers")
    if values.size and (values.min() < 0 or values.max() >= NUM_CLASSES):
        raise ValueError(f"{name}: test labels must be class IDs 0-4")
    return values.astype(np.int64)


def _load_test_arrays(
    manifest: dict,
    logits_dir: Path,
    selected_models: list[str],
    base_model: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    expected_rows = OFFICIAL_ROWS["test"]
    models = manifest["models"]
    if base_model not in models:
        raise ValueError(f"base model {base_model!r} is absent from the manifest")
    base_prefix = models[base_model]["prefix"]
    base_labels = _validate_test_labels(
        f"{base_model} base", np.load(logits_dir / f"{base_prefix}_test_labels.npy")
    )

    arrays: dict[str, np.ndarray] = {}
    for name in selected_models:
        if name not in models:
            raise ValueError(f"frozen selected model {name!r} is absent from manifest")
        spec = models[name]
        prefix = spec["prefix"]
        logits = np.load(logits_dir / f"{prefix}_test_logits.npy")
        labels = _validate_test_labels(
            name, np.load(logits_dir / f"{prefix}_test_labels.npy")
        )
        if not np.isfinite(logits).all():
            raise ValueError(f"{name}: non-finite test logits")
        if spec.get("conversion") == "threshold_bce":
            logits = threshold_bce_logits_to_class_logits(logits)
        if logits.ndim != 2 or logits.shape != (expected_rows, NUM_CLASSES):
            raise ValueError(
                f"{name}: test logits must have shape "
                f"({expected_rows}, {NUM_CLASSES}), got {logits.shape}"
            )
        if not np.array_equal(labels, base_labels):
            raise ValueError(f"{name}: test labels do not match base labels")
        validate_probabilities(softmax(logits))
        arrays[name] = logits
    return base_labels, arrays


def _frozen_hash(frozen: dict, stem: str) -> str:
    value = frozen.get(f"{stem}_sha256", frozen.get(f"{stem}_hash"))
    if not isinstance(value, str) or not value:
        raise ValueError(f"frozen selection missing {stem} hash")
    return value


def _require_sha256(value, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"frozen selection {label} must be a SHA-256 hex digest")
    return value


def _load_frozen_selection(
    path: Path,
    config_path: Path,
    manifest_path: Path,
    manifest: dict,
    expected_valid_rows: int,
) -> tuple[dict, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"frozen selection artifact not found: {path}")
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"frozen selection artifact is not valid JSON: {exc}") from exc
    if not isinstance(frozen, dict):
        raise TypeError("frozen selection artifact must be a JSON object")

    if "selected_models" not in frozen:
        raise ValueError(
            "frozen selection must contain canonical selected_models; "
            "alias-only artifacts with selected_subset are rejected"
        )
    models = frozen["selected_models"]
    if (
        not isinstance(models, list)
        or not models
        or not all(isinstance(name, str) and name for name in models)
    ):
        raise ValueError("frozen selection must contain selected model IDs")
    if len(set(models)) != len(models):
        raise ValueError("frozen selection contains duplicate model IDs")
    if "selected_subset" in frozen and list(frozen["selected_subset"]) != list(models):
        raise ValueError(
            "frozen selection alias selected_subset disagrees with selected_models"
        )
    frozen["selected_models"] = list(models)
    unknown = [name for name in models if name not in manifest["models"]]
    if unknown:
        raise ValueError(f"frozen selection references unknown models: {unknown}")

    bias = np.asarray(frozen.get("bias"), dtype=np.float64)
    if bias.shape != (NUM_CLASSES,) or not np.isfinite(bias).all():
        raise ValueError("frozen selection bias must be five finite values")

    required = (
        "normalization_version",
        "normalization_sha256",
        "group_sha256",
        "aggregation_rule",
        "row_ids",
        "inner_fold_ids",
        "valid_rows",
    )
    missing = [key for key in required if key not in frozen]
    if missing:
        raise ValueError(f"frozen selection missing provenance fields: {missing}")
    if not isinstance(frozen["normalization_version"], str) or not frozen[
        "normalization_version"
    ]:
        raise ValueError("frozen selection normalization_version must be a string")
    _require_sha256(frozen["normalization_sha256"], "normalization_sha256")
    _require_sha256(frozen["group_sha256"], "group_sha256")
    if frozen["aggregation_rule"] != EQUAL_PROBABILITY_AGGREGATION:
        raise ValueError("frozen selection aggregation_rule is unsupported")
    valid_rows = frozen["valid_rows"]
    if isinstance(valid_rows, bool) or not isinstance(valid_rows, int):
        raise TypeError("frozen selection valid_rows must be an integer")
    if valid_rows != expected_valid_rows:
        raise ValueError(
            f"frozen selection valid_rows {valid_rows} does not match "
            f"expected {expected_valid_rows}"
        )
    if not isinstance(frozen["row_ids"], list) or len(frozen["row_ids"]) != valid_rows:
        raise ValueError("frozen selection row IDs do not match valid_rows")
    if frozen["row_ids"] != list(range(valid_rows)):
        raise ValueError(
            "frozen selection row IDs must be the ordered official row IDs"
        )
    if (
        not isinstance(frozen["inner_fold_ids"], list)
        or len(frozen["inner_fold_ids"]) != valid_rows
    ):
        raise ValueError("frozen selection fold IDs do not match valid_rows")
    if "row_ids_sha256" in frozen:
        _require_sha256(frozen["row_ids_sha256"], "row_ids_sha256")
        expected_row_hash = _array_sha256(
            np.asarray(frozen["row_ids"], dtype=np.int64)
        )
        if frozen["row_ids_sha256"] != expected_row_hash:
            raise ValueError("frozen selection row ID hash mismatch")
    if "inner_fold_ids_sha256" in frozen:
        _require_sha256(frozen["inner_fold_ids_sha256"], "inner_fold_ids_sha256")
        expected_fold_hash = _array_sha256(
            np.asarray(frozen["inner_fold_ids"], dtype=np.int64)
        )
        if frozen["inner_fold_ids_sha256"] != expected_fold_hash:
            raise ValueError("frozen selection inner fold ID hash mismatch")

    if _frozen_hash(frozen, "config") != _sha256(config_path):
        raise ValueError("frozen selection config hash mismatch")
    if _frozen_hash(frozen, "manifest") != _sha256(manifest_path):
        raise ValueError("frozen selection manifest hash mismatch")
    if not isinstance(frozen.get("git_commit"), str) or not frozen["git_commit"]:
        raise ValueError("frozen selection must record a git commit")
    return frozen, bias


def run_final_test_eval(
    config: dict, config_path: Path, test_config_path: Path
) -> None:
    assert_no_test_reference(config)
    settings = _search_settings(config)
    accepted = _require_nested_acceptance(config, settings)
    if not accepted:
        _append_run_log(config, ["mode=final-test-eval event=acceptance_bypass"])
    test_config = _load_yaml(test_config_path)
    normalization_version = _normalization_version(config)
    aggregation = _aggregation_rule(config)
    manifest_path = _resolve(_get(config, "logits.manifest"))
    manifest = load_manifest(manifest_path)
    test_manifest_path = _resolve(_get(test_config, "logits.manifest"))
    test_manifest = load_manifest(test_manifest_path)

    frozen_path = _resolve(_get(test_config, "frozen_selection"))
    frozen, bias = _load_frozen_selection(
        frozen_path,
        config_path,
        manifest_path,
        manifest,
        _as_int(config, "data.expected_valid_rows"),
    )
    if frozen["normalization_version"] != normalization_version:
        raise ValueError("frozen selection normalization version mismatch")
    if frozen["aggregation_rule"] != aggregation:
        raise ValueError("frozen selection aggregation rule mismatch")
    test_data = test_config.get("data", {})
    if (
        isinstance(test_data, dict)
        and test_data.get("normalization") is not None
        and test_data["normalization"] != normalization_version
    ):
        raise ValueError("test config normalization version mismatch")
    if _sha256(test_manifest_path) != _frozen_hash(frozen, "manifest"):
        raise ValueError("test config manifest hash mismatch")

    logits_dir = _resolve(_get(test_config, "logits.dir"))
    base_model = test_config.get("base_model", "base")
    base_labels, arrays = _load_test_arrays(
        test_manifest, logits_dir, list(frozen["selected_models"]), base_model
    )
    ensemble_logits = probabilities_to_logits(
        average_probabilities([arrays[name] for name in frozen["selected_models"]])
    )
    raw_pred = ensemble_logits.argmax(axis=1)
    calibrated_pred = (ensemble_logits + bias).argmax(axis=1)

    payload = _base_payload(
        config_path, manifest_path, "final-test-eval", normalization_version
    )
    payload.update(
        {
            "artifact": "phase4_final_test_exploratory",
            "version": 1,
            "exploratory": True,
            "selected_models": list(frozen["selected_models"]),
            "bias": [float(value) for value in bias],
            "rows": len(base_labels),
            "test_config_sha256": _sha256(test_config_path),
            "normalization_sha256": frozen["normalization_sha256"],
            "group_sha256": frozen["group_sha256"],
            "frozen_selection_sha256": _sha256(frozen_path),
            "frozen_git_commit": frozen["git_commit"],
            "raw": report(base_labels, raw_pred),
            "calibrated": report(base_labels, calibrated_pred),
        }
    )
    output_path = _resolve(_get(test_config, "outputs.final_test"))
    _write_json(output_path, payload)
    _append_run_log(
        config,
        [
            (
                f"mode=final-test-eval event=finish "
                f"selected={','.join(frozen['selected_models'])} "
                f"calibrated_macro_f1="
                f"{payload['calibrated']['macro_f1']:.6f} exploratory=true"
            )
        ],
    )
    print(
        "[final-test-eval] calibrated macro_f1="
        f"{payload['calibrated']['macro_f1']:.6f} (exploratory)"
    )
    print(f"[final-test-eval] wrote {output_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_SEARCH_CONFIG),
        help="search protocol config (must not contain test paths)",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["nested-cv", "final-valid-selection", "final-test-eval"],
    )
    parser.add_argument(
        "--test-config",
        default=None,
        help="separate test config required by final-test-eval",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = _resolve(args.config)
    try:
        config = _load_yaml(config_path)
        if args.mode == "nested-cv":
            run_nested_cv(config, config_path)
        elif args.mode == "final-valid-selection":
            run_final_valid_selection(config, config_path)
        else:
            if not args.test_config:
                raise ValueError("--test-config is required for final-test-eval")
            run_final_test_eval(config, config_path, _resolve(args.test_config))
    except (
        ValueError,
        TypeError,
        RuntimeError,
        FileNotFoundError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
