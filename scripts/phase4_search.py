#!/usr/bin/env python3
"""Phase 4 CLI: nested validation selection and frozen exploratory test evaluation.

Modes:

- ``nested-cv``: validation-only repeated nested group CV; writes OOF
  predictions, nested metrics, and shortlists.
- ``final-valid-selection``: run the same selection procedure once on the full
  official validation set and freeze the selected models plus bias.
- ``final-test-eval``: load only the frozen models' test arrays, apply the
  frozen bias without refitting, and write exploratory test metrics.

The search config must never contain test paths or test split keys. Test paths
belong in the separate test config consumed only by ``final-test-eval``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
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
from kazsandra.metrics import report
from kazsandra.phase4_data import load_manifest, load_validation_arrays
from kazsandra.phase4_folds import make_group_folds
from kazsandra.phase4_search import ALL6, nested_evaluate, select_on_train

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_CONFIG = REPO_ROOT / "configs" / "phase4_search.yaml"

_TEST_TOKEN = re.compile(r"[^a-z0-9]+")


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def _write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_validation_frame(config: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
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
    return frame, labels, groups.astype(np.int64)


def _load_search_inputs(config: dict) -> dict:
    manifest_path = _resolve(_get(config, "logits.manifest"))
    manifest = load_manifest(manifest_path)
    logits_dir = _resolve(_get(config, "logits.dir"))
    frame, labels, groups = load_validation_frame(config)
    arrays = load_validation_arrays(manifest, logits_dir, labels)
    model_names = list(manifest["models"])
    missing = [name for name in ALL6 if name not in model_names]
    if missing:
        raise ValueError(f"manifest is missing all6 reference models: {missing}")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "logits_dir": logits_dir,
        "frame": frame,
        "labels": labels,
        "groups": groups,
        "arrays": arrays,
        "model_names": model_names,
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
    }


def _base_payload(config_path: Path, manifest_path: Path, mode: str) -> dict:
    return {
        "mode": mode,
        "config_sha256": _sha256(config_path),
        "manifest_sha256": _sha256(manifest_path),
        "git_commit": _git_commit(),
        "normalization": "kazsandra.data.normalize_text",
    }


def run_nested_cv(config: dict, config_path: Path) -> None:
    assert_no_test_reference(config)
    settings = _search_settings(config)
    inputs = _load_search_inputs(config)
    labels = inputs["labels"]
    groups = inputs["groups"]
    arrays = inputs["arrays"]
    model_names = inputs["model_names"]

    payload = _base_payload(config_path, inputs["manifest_path"], "nested-cv")
    payload.update(
        {
            "artifact": "phase4_nested_cv",
            "version": 1,
            "rows": len(labels),
            "groups": len(np.unique(groups)),
            "models": model_names,
            "repeats": [],
        }
    )
    shortlists = _base_payload(
        config_path, inputs["manifest_path"], "phase4_shortlists"
    )
    shortlists.update({"artifact": "phase4_shortlists", "version": 1, "repeats": []})

    oof: dict[str, np.ndarray] = {
        "row_index": np.arange(len(labels), dtype=np.int64),
        "labels": labels.astype(np.int16),
        "groups": groups.astype(np.int64),
    }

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
        )
        payload["repeats"].append(
            {
                "seed": seed,
                "pooled_macro_f1": float(result["score"]),
                "folds": result["selections"],
            }
        )
        shortlists["repeats"].append(
            {"seed": seed, "folds": result["selections"]}
        )
        oof[f"fold_seed_{seed}"] = outer_folds.astype(np.int16)
        oof[f"pred_seed_{seed}"] = np.asarray(
            result["predictions"], dtype=np.int16
        )
        print(
            f"[nested-cv] repeat seed={seed}: pooled_macro_f1="
            f"{result['score']:.6f}",
            flush=True,
        )

    payload["mean_macro_f1"] = float(
        np.mean([item["pooled_macro_f1"] for item in payload["repeats"]])
    )

    _write_json(_resolve(_get(config, "outputs.nested_cv")), payload)
    _write_json(_resolve(_get(config, "outputs.shortlists")), shortlists)
    oof_path = _resolve(_get(config, "outputs.oof"))
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof_path, **oof)
    print(f"[nested-cv] wrote {oof_path}", flush=True)


def run_final_valid_selection(config: dict, config_path: Path) -> None:
    assert_no_test_reference(config)
    settings = _search_settings(config)
    inputs = _load_search_inputs(config)
    result = select_on_train(
        inputs["arrays"],
        inputs["model_names"],
        inputs["labels"],
        inputs["groups"],
        k_a=settings["k_a"],
        k_b=settings["k_b"],
        inner_seed=settings["inner_seed"],
        must_include=[ALL6],
    )

    payload = _base_payload(
        config_path, inputs["manifest_path"], "final-valid-selection"
    )
    payload.update(
        {
            "artifact": "phase4_frozen_selection",
            "version": 1,
            "selected_models": list(result["selected_subset"]),
            "selected_subset": list(result["selected_subset"]),
            "bias": [float(value) for value in result["bias"]],
            "inner_score": float(result["inner_score"]),
            "valid_rows": len(inputs["labels"]),
            "validation_groups": len(np.unique(inputs["groups"])),
            "search": {
                "k_a": settings["k_a"],
                "k_b": settings["k_b"],
                "inner_seed": settings["inner_seed"],
            },
        }
    )
    output_path = _resolve(_get(config, "outputs.frozen_selection"))
    _write_json(output_path, payload)
    print(f"[final-valid-selection] froze {payload['selected_models']}")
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
        labels = _validate_test_labels(name, np.load(logits_dir / f"{prefix}_test_labels.npy"))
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


def _load_frozen_selection(
    path: Path,
    config_path: Path,
    manifest_path: Path,
    manifest: dict,
) -> tuple[dict, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"frozen selection artifact not found: {path}")
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"frozen selection artifact is not valid JSON: {exc}") from exc
    if not isinstance(frozen, dict):
        raise TypeError("frozen selection artifact must be a JSON object")

    models = frozen.get("selected_models", frozen.get("selected_subset"))
    if (
        not isinstance(models, list)
        or not models
        or not all(isinstance(name, str) and name for name in models)
    ):
        raise ValueError("frozen selection must contain selected model IDs")
    if len(set(models)) != len(models):
        raise ValueError("frozen selection contains duplicate model IDs")
    unknown = [name for name in models if name not in manifest["models"]]
    if unknown:
        raise ValueError(f"frozen selection references unknown models: {unknown}")

    bias = np.asarray(frozen.get("bias"), dtype=np.float64)
    if bias.shape != (NUM_CLASSES,) or not np.isfinite(bias).all():
        raise ValueError("frozen selection bias must be five finite values")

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
    test_config = _load_yaml(test_config_path)
    manifest_path = _resolve(_get(config, "logits.manifest"))
    manifest = load_manifest(manifest_path)
    test_manifest_path = _resolve(_get(test_config, "logits.manifest"))
    test_manifest = load_manifest(test_manifest_path)

    frozen_path = _resolve(_get(test_config, "frozen_selection"))
    frozen, bias = _load_frozen_selection(
        frozen_path, config_path, manifest_path, manifest
    )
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

    payload = _base_payload(config_path, manifest_path, "final-test-eval")
    payload.update(
        {
            "artifact": "phase4_final_test_exploratory",
            "version": 1,
            "exploratory": True,
            "selected_models": list(frozen["selected_models"]),
            "bias": [float(value) for value in bias],
            "rows": len(base_labels),
            "frozen_selection_sha256": _sha256(frozen_path),
            "frozen_git_commit": frozen["git_commit"],
            "raw": report(base_labels, raw_pred),
            "calibrated": report(base_labels, calibrated_pred),
        }
    )
    output_path = _resolve(_get(test_config, "outputs.final_test"))
    _write_json(output_path, payload)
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
