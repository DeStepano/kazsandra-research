"""CLI boundary tests for scripts/phase4_search.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from kazsandra.ensemble import average_probabilities, probabilities_to_logits
from kazsandra.metrics import report

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "phase4_search.py"
ALL6 = (
    "base",
    "seed_123",
    "seed_2024",
    "mbert",
    "no_weights",
    "mdeberta_base_ce",
)
NORMALIZATION = "kazsandra.data.normalize_text.v1"


def _cli():
    spec = importlib.util.spec_from_file_location(
        "phase4_search_cli_under_test", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.yaml"
    models = {
        name: {"block": "test", "prefix": name, "conversion": "identity"}
        for name in ALL6
    }
    path.write_text(yaml.safe_dump({"models": models}, sort_keys=True), encoding="utf-8")
    return path


def _write_config(path: Path, config: dict) -> None:
    path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")


def _search_setup(tmp_path: Path, n_rows: int = 50) -> dict:
    manifest_path = _write_manifest(tmp_path)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    labels = np.arange(n_rows) % 5
    texts = [f"review {index}" for index in range(n_rows)]
    frame = pd.DataFrame(
        {
            "text": texts,
            "text_cleaned": texts,
            "label": labels,
            "domain": "test",
        }
    )
    frame.to_csv(data_dir / "09_sc_valid.csv", index=False)
    train_texts = texts[:10] + [f"train only {index}" for index in range(10)]
    pd.DataFrame(
        {
            "text": train_texts,
            "text_cleaned": train_texts,
            "label": np.arange(len(train_texts)) % 5,
            "domain": "train",
        }
    ).to_csv(data_dir / "06_sc_train_ib.csv", index=False)

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    rng = np.random.default_rng(7)
    for name in ALL6:
        np.save(logits_dir / f"{name}_valid_logits.npy", rng.normal(size=(n_rows, 5)))
        np.save(logits_dir / f"{name}_valid_labels.npy", labels)

    output_dir = tmp_path / "results"
    config = {
        "protocol": "phase4_cli_test",
        "data": {
            "dir": str(data_dir),
            "expected_valid_rows": n_rows,
            "normalization": NORMALIZATION,
        },
        "logits": {"dir": str(logits_dir), "manifest": str(manifest_path)},
        "search": {
            "repeats": [42, 2026],
            "outer_folds": 5,
            "k_a": 3,
            "k_b": 2,
            "inner_seed": 42,
            "bootstrap_n": 25,
            "bootstrap_seed": 42,
            "aggregation": "equal_probability_average",
            "rare_class_max_drop": 0.01,
            "allow_unaccepted_final": False,
        },
        "outputs": {
            "nested_cv": str(output_dir / "phase4_nested_cv.json"),
            "shortlists": str(output_dir / "phase4_shortlists.json"),
            "oof": str(output_dir / "phase4_valid_oof.npz"),
            "frozen_selection": str(output_dir / "phase4_frozen_selection.json"),
            "train_overlap": str(output_dir / "phase4_train_overlap.json"),
            "outer_folds": str(output_dir / "phase4_outer_folds.csv"),
            "inner_folds": str(output_dir / "phase4_inner_folds.csv"),
            "run_log": str(output_dir / "phase4_run.log"),
        },
    }
    config_path = tmp_path / "phase4_search.yaml"
    _write_config(config_path, config)
    return {
        "config_path": config_path,
        "config": config,
        "manifest_path": manifest_path,
        "logits_dir": logits_dir,
        "labels": labels,
    }


def _test_config(tmp_path: Path, setup: dict, frozen_path: Path) -> Path:
    config = {
        "protocol": "phase4_test_cli_test",
        "frozen_selection": str(frozen_path),
        "base_model": "base",
        "data": {"normalization": NORMALIZATION},
        "logits": {
            "dir": str(setup["logits_dir"]),
            "manifest": str(setup["manifest_path"]),
        },
        "outputs": {"final_test": str(tmp_path / "results" / "phase4_test.json")},
    }
    path = tmp_path / "phase4_test.yaml"
    _write_config(path, config)
    return path


def _write_nested_acceptance(config: dict, accepted: bool = True) -> None:
    path = Path(config["outputs"]["nested_cv"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"acceptance": {"accepted": accepted}}) + "\n",
        encoding="utf-8",
    )


def _freeze(cli, config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _write_nested_acceptance(config)
    code = cli.main(
        ["--config", str(config_path), "--mode", "final-valid-selection"]
    )
    assert code == 0
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frozen = json.loads(
        Path(config["outputs"]["frozen_selection"]).read_text(encoding="utf-8")
    )
    return frozen


def _write_test_arrays(logits_dir: Path, labels, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    for name in ALL6:
        np.save(
            logits_dir / f"{name}_test_logits.npy",
            rng.normal(size=(len(labels), 5)),
        )
        np.save(logits_dir / f"{name}_test_labels.npy", labels)


def test_checked_in_configs_respect_boundary_and_bootstrap():
    cli = _cli()
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "phase4_search.yaml").read_text(encoding="utf-8")
    )
    cli.assert_no_test_reference(config)
    assert config["search"]["bootstrap_n"] == 10000
    assert config["search"]["bootstrap_seed"] == 42
    assert config["search"]["aggregation"] == "equal_probability_average"
    assert config["data"]["normalization"] == NORMALIZATION

    test_config = yaml.safe_load(
        (REPO_ROOT / "configs" / "phase4_test.yaml").read_text(encoding="utf-8")
    )
    assert "frozen_selection" in test_config
    assert "final_test" in test_config["outputs"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda config: config.update({"test_logits_dir": "results/logits"}),
        lambda config: config["outputs"].update({"nested_cv": "results/test/x.json"}),
        lambda config: config["data"].update({"split": "test"}),
        lambda config: config["data"].update({"dir": "data/10_sc_test.csv"}),
    ],
)
def test_nested_cv_rejects_test_keys_and_paths(tmp_path, capsys, mutate):
    cli = _cli()
    setup = _search_setup(tmp_path)
    config = setup["config"]
    mutate(config)
    _write_config(setup["config_path"], config)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "nested-cv"]
    )

    assert code == 2
    assert "test" in capsys.readouterr().err.lower()


def test_nested_cv_does_not_read_test_files_and_writes_analysis_artifacts(
    tmp_path, monkeypatch, capsys
):
    cli = _cli()
    setup = _search_setup(tmp_path)
    logits_dir = setup["logits_dir"]
    (logits_dir / "base_test_logits.npy").write_bytes(b"poisoned test logits")

    real_load = np.load

    def guarded_load(path, *args, **kwargs):
        name = Path(path).name.lower()
        assert "test" not in name, f"nested-cv loaded a test array: {path}"
        return real_load(path, *args, **kwargs)

    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        assert "10_sc_test" not in str(path), f"nested-cv read test csv: {path}"
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded_load)
    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "nested-cv"]
    )

    assert code == 0, capsys.readouterr().err
    config = setup["config"]
    labels = setup["labels"]
    nested = json.loads(
        Path(config["outputs"]["nested_cv"]).read_text(encoding="utf-8")
    )
    shortlists = json.loads(
        Path(config["outputs"]["shortlists"]).read_text(encoding="utf-8")
    )
    oof = np.load(config["outputs"]["oof"])
    n_rows = len(labels)
    n_stacked = n_rows * 2

    required_oof = {
        "labels",
        "groups",
        "repeat_ids",
        "row_ids",
        "fold_ids",
        "selected_probabilities",
        "selected_predictions",
        "all6_probabilities",
        "all6_predictions",
    }
    assert required_oof <= set(oof.files)
    assert oof["selected_probabilities"].shape == (n_stacked, 5)
    assert oof["all6_probabilities"].shape == (n_stacked, 5)
    np.testing.assert_allclose(
        oof["selected_probabilities"].sum(axis=1), 1.0, atol=1e-5
    )
    np.testing.assert_allclose(oof["all6_probabilities"].sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(
        oof["labels"], np.concatenate([labels] * 2)
    )
    np.testing.assert_array_equal(
        oof["repeat_ids"], np.repeat([42, 2026], n_rows)
    )
    np.testing.assert_array_equal(
        oof["row_ids"], np.tile(np.arange(n_rows), 2)
    )
    assert oof["selected_predictions"].shape == (n_stacked,)
    assert oof["all6_predictions"].shape == (n_stacked,)

    assert [item["seed"] for item in nested["repeats"]] == [42, 2026]
    assert nested["inner_seed"] == 42
    assert nested["search"]["inner_seed"] == 42
    assert len(nested["repeats"][0]["folds"]) == 5
    for repeat in nested["repeats"]:
        assert np.isfinite(repeat["pooled_macro_f1"])
        assert np.isfinite(repeat["all6_macro_f1"])
        assert set(repeat["paired_group_bootstrap"]) >= {
            "delta",
            "low",
            "high",
            "n",
            "seed",
        }
        for fold in repeat["folds"]:
            assert len(fold["support"]) == 5
            assert np.isfinite(fold["macro_f1"])
            assert np.isfinite(fold["all6_macro_f1"])
            assert len(fold["predictions"]) == fold["holdout_rows"]
            assert len(fold["all6_predictions"]) == fold["holdout_rows"]
            assert len(fold["inner_folds"]) == fold["holdout_rows"] * 4
    assert set(nested["paired_group_bootstrap"]) >= {
        "delta",
        "low",
        "high",
        "repeat_deltas",
        "n",
        "seed",
    }
    assert nested["paired_group_bootstrap"]["n"] == 25
    assert nested["paired_group_bootstrap"]["seed"] == 42
    assert len(nested["paired_group_bootstrap"]["repeat_deltas"]) == 2
    assert nested["paired_group_bootstrap"]["delta"] == pytest.approx(
        np.mean(nested["paired_group_bootstrap"]["repeat_deltas"])
    )
    assert nested["paired_group_bootstrap_method"] == (
        "repeated_paired_group_bootstrap"
    )
    assert all(fold["stage_a_shortlist"] for fold in nested["repeats"][0]["folds"])
    assert set(nested["acceptance"]) == {
        "accepted",
        "delta_positive",
        "ci_excludes_zero",
        "fold_stability",
        "rare_class_guard",
        "train_overlap_sensitivity",
    }
    assert nested["selected_subset_frequency"]
    assert set(nested["model_inclusion_frequency"]) == set(ALL6)
    assert nested["train_overlap"]["overlap_rows"] == 10
    assert [item["seed"] for item in shortlists["repeats"]] == [42, 2026]

    outer = pd.read_csv(config["outputs"]["outer_folds"])
    inner = pd.read_csv(config["outputs"]["inner_folds"])
    assert {"row_id", "group_id", "label", "fold_seed_42", "fold_seed_2026"} <= set(
        outer.columns
    )
    assert len(outer) == n_rows
    assert set(inner.columns) == {"seed", "outer_fold", "row_id", "inner_fold"}
    assert len(inner) > 0
    assert Path(config["outputs"]["run_log"]).read_text(encoding="utf-8")


def test_nested_cv_propagates_configured_inner_seed(tmp_path, monkeypatch, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    config = setup["config"]
    config["search"]["inner_seed"] = 13
    config["search"]["repeats"] = [42]
    _write_config(setup["config_path"], config)
    captured = {}
    real_nested_evaluate = cli.nested_evaluate

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_nested_evaluate(*args, **kwargs)

    monkeypatch.setattr(cli, "nested_evaluate", spy)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "nested-cv"]
    )

    assert code == 0, capsys.readouterr().err
    assert captured["inner_seed"] == 13
    nested = json.loads(
        Path(config["outputs"]["nested_cv"]).read_text(encoding="utf-8")
    )
    assert nested["inner_seed"] == 13
    assert nested["search"]["inner_seed"] == 13


def test_final_test_eval_requires_separate_test_config(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "final-test-eval"]
    )

    assert code == 2
    assert "--test-config" in capsys.readouterr().err


def test_final_test_eval_refuses_without_frozen_artifact(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    _write_nested_acceptance(setup["config"])
    test_config = _test_config(
        tmp_path, setup, tmp_path / "results" / "phase4_frozen_selection.json"
    )

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "frozen" in capsys.readouterr().err.lower()


def test_final_valid_selection_writes_frozen_artifact_with_provenance(tmp_path):
    cli = _cli()
    setup = _search_setup(tmp_path)

    frozen = _freeze(cli, setup["config_path"])

    assert frozen["selected_models"]
    assert set(frozen["selected_models"]) <= set(ALL6)
    assert frozen["selected_subset"] == frozen["selected_models"]
    assert len(frozen["bias"]) == 5
    assert np.isfinite(frozen["bias"]).all()
    assert frozen["valid_rows"] == len(setup["labels"])
    assert frozen["config_sha256"] == hashlib.sha256(
        setup["config_path"].read_bytes()
    ).hexdigest()
    assert frozen["manifest_sha256"] == hashlib.sha256(
        setup["manifest_path"].read_bytes()
    ).hexdigest()
    assert frozen["git_commit"]
    assert frozen["normalization_version"] == NORMALIZATION
    assert frozen["aggregation_rule"] == "equal_probability_average"
    assert len(frozen["normalization_sha256"]) == 64
    assert len(frozen["group_sha256"]) == 64
    assert frozen["row_ids"] == list(range(len(setup["labels"])))
    assert len(frozen["inner_fold_ids"]) == len(setup["labels"])
    assert frozen["inner_seed"] == 42
    assert frozen["stage_a_shortlist"]
    assert "macro_f1" in frozen["full_validation_raw_metrics"]
    assert set(frozen["package_versions"]) >= {"python", "numpy", "pandas"}
    assert frozen["search"]["rare_class_max_drop"] == 0.01

    overlap = json.loads(
        Path(setup["config"]["outputs"]["train_overlap"]).read_text(
            encoding="utf-8"
        )
    )
    assert overlap["overlap_rows"] == 10
    assert overlap["nonoverlap_rows"] == len(setup["labels"]) - 10
    assert "macro_f1" in overlap["full"]
    assert "macro_f1" in overlap["nonoverlap"]
    assert "macro_f1" in overlap["full_raw"]
    assert "macro_f1" in overlap["nonoverlap_raw"]


def test_final_test_eval_rejects_stale_config_hash(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )

    config = setup["config"]
    config["search"]["k_a"] = 4
    _write_config(setup["config_path"], config)
    assert frozen["config_sha256"] != hashlib.sha256(
        setup["config_path"].read_bytes()
    ).hexdigest()

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "hash" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    ("case", "expected"),
    [("rows", "17516"), ("shape", "shape"), ("labels", "label")],
)
def test_final_test_eval_fails_closed_on_bad_arrays(
    tmp_path, capsys, case, expected
):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )

    n_rows = 17516
    labels = np.arange(n_rows) % 5
    logits_dir = setup["logits_dir"]
    _write_test_arrays(logits_dir, labels)

    if case == "rows":
        for name in ALL6:
            np.save(logits_dir / f"{name}_test_logits.npy", np.zeros((n_rows - 1, 5)))
            np.save(logits_dir / f"{name}_test_labels.npy", labels[:-1])
    elif case == "shape":
        for name in ALL6:
            np.save(logits_dir / f"{name}_test_logits.npy", np.zeros((n_rows, 4)))
    else:
        culprit = frozen["selected_models"][0]
        np.save(logits_dir / f"{culprit}_test_labels.npy", (labels + 1) % 5)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert expected in capsys.readouterr().err.lower()


def test_final_test_eval_rejects_non_finite_test_logits(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )
    labels = np.arange(17516) % 5
    _write_test_arrays(setup["logits_dir"], labels)
    culprit = frozen["selected_models"][0]
    logits = np.load(setup["logits_dir"] / f"{culprit}_test_logits.npy")
    logits[0, 0] = np.inf
    np.save(setup["logits_dir"] / f"{culprit}_test_logits.npy", logits)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "non-finite" in capsys.readouterr().err.lower()


def test_final_test_eval_rejects_manifest_hash_mismatch(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )
    with open(setup["manifest_path"], "a", encoding="utf-8") as handle:
        handle.write("\n# changed after freeze\n")

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "manifest hash" in capsys.readouterr().err.lower()


def test_final_test_eval_rejects_alias_only_frozen_artifact(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    del frozen["selected_models"]
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    frozen_path.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_config = _test_config(tmp_path, setup, frozen_path)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "selected_models" in capsys.readouterr().err.lower()


def test_final_test_eval_loads_only_selected_test_logits(
    tmp_path, monkeypatch, capsys
):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    frozen["selected_models"] = ["base"]
    frozen["selected_subset"] = ["base"]
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    frozen_path.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_config = _test_config(tmp_path, setup, frozen_path)
    labels = np.arange(17516) % 5
    _write_test_arrays(setup["logits_dir"], labels)
    for name in set(ALL6) - {"base"}:
        (setup["logits_dir"] / f"{name}_test_logits.npy").write_bytes(b"poison")

    loaded = []
    real_load = np.load

    def guarded_load(path, *args, **kwargs):
        name = Path(path).name
        if name.endswith("_test_logits.npy"):
            loaded.append(name)
        assert "valid" not in name, f"final-test-eval loaded validation array: {path}"
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded_load)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert set(loaded) == {"base_test_logits.npy"}


def test_final_test_eval_writes_exploratory_metrics_without_selection(
    tmp_path, monkeypatch, capsys
):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )

    n_rows = 17516
    labels = np.arange(n_rows) % 5
    _write_test_arrays(setup["logits_dir"], labels)

    def forbidden(*args, **kwargs):
        raise AssertionError("final-test-eval must not select or refit")

    monkeypatch.setattr(cli, "select_on_train", forbidden)
    monkeypatch.setattr(cli, "nested_evaluate", forbidden)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 0, capsys.readouterr().err
    output = json.loads(
        Path(
            yaml.safe_load(test_config.read_text(encoding="utf-8"))["outputs"][
                "final_test"
            ]
        ).read_text(encoding="utf-8")
    )
    assert output["exploratory"] is True
    assert output["rows"] == n_rows
    assert output["selected_models"] == frozen["selected_models"]
    assert output["normalization_version"] == NORMALIZATION
    assert output["group_sha256"] == frozen["group_sha256"]
    assert output["test_config_sha256"] == hashlib.sha256(
        test_config.read_bytes()
    ).hexdigest()
    assert set(output["package_versions"]) >= {"python", "numpy", "pandas"}

    selected_logits = [
        np.load(setup["logits_dir"] / f"{name}_test_logits.npy")
        for name in frozen["selected_models"]
    ]
    expected_logits = probabilities_to_logits(
        average_probabilities(selected_logits)
    )
    expected_pred = (expected_logits + np.asarray(frozen["bias"])).argmax(axis=1)
    assert output["calibrated"]["macro_f1"] == pytest.approx(
        report(labels, expected_pred)["macro_f1"]
    )


def _set_expected_valid_rows(setup: dict, expected: int) -> str:
    config = setup["config"]
    config["data"]["expected_valid_rows"] = expected
    _write_config(setup["config_path"], config)
    return hashlib.sha256(setup["config_path"].read_bytes()).hexdigest()


def test_final_modes_require_nested_acceptance(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "final-valid-selection"]
    )
    assert code == 2
    assert "nested acceptance artifact not found" in capsys.readouterr().err

    _write_nested_acceptance(setup["config"], accepted=False)
    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "final-valid-selection"]
    )
    assert code == 2
    assert "acceptance" in capsys.readouterr().err.lower()

    test_config = _test_config(
        tmp_path,
        setup,
        Path(setup["config"]["outputs"]["frozen_selection"]),
    )
    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )
    assert code == 2
    assert "acceptance" in capsys.readouterr().err.lower()


def test_final_valid_selection_explicit_acceptance_bypass(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    setup["config"]["search"]["allow_unaccepted_final"] = True
    _write_config(setup["config_path"], setup["config"])
    _write_nested_acceptance(setup["config"], accepted=False)

    code = cli.main(
        ["--config", str(setup["config_path"]), "--mode", "final-valid-selection"]
    )

    assert code == 0, capsys.readouterr().err
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    assert frozen_path.exists()
    assert "acceptance_bypass" in Path(
        setup["config"]["outputs"]["run_log"]
    ).read_text(encoding="utf-8")


def test_final_test_eval_rejects_non_official_valid_rows(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    new_hash = _set_expected_valid_rows(setup, 17516)
    frozen["config_sha256"] = new_hash
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    frozen_path.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_config = _test_config(tmp_path, setup, frozen_path)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "valid_rows" in capsys.readouterr().err


def test_final_test_eval_rejects_row_id_hash_mismatch(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    frozen["row_ids_sha256"] = "0" * 64
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    frozen_path.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_config = _test_config(tmp_path, setup, frozen_path)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 2
    assert "hash mismatch" in capsys.readouterr().err.lower()


def test_final_test_eval_accepts_official_valid_row_count(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    new_hash = _set_expected_valid_rows(setup, 17516)
    n_rows = 17516

    frozen["valid_rows"] = n_rows
    frozen["row_ids"] = list(range(n_rows))
    frozen["row_ids_sha256"] = hashlib.sha256(
        np.arange(n_rows, dtype=np.int64).tobytes()
    ).hexdigest()
    inner_folds = [index % 5 for index in range(n_rows)]
    frozen["inner_fold_ids"] = inner_folds
    frozen["inner_fold_ids_sha256"] = hashlib.sha256(
        np.asarray(inner_folds, dtype=np.int64).tobytes()
    ).hexdigest()
    frozen["config_sha256"] = new_hash
    frozen["selected_models"] = ["base"]
    frozen["selected_subset"] = ["base"]
    frozen["bias"] = [0.0] * 5
    frozen_path = Path(setup["config"]["outputs"]["frozen_selection"])
    frozen_path.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_config = _test_config(tmp_path, setup, frozen_path)
    labels = np.arange(n_rows) % 5
    _write_test_arrays(setup["logits_dir"], labels)

    code = cli.main(
        [
            "--config",
            str(setup["config_path"]),
            "--mode",
            "final-test-eval",
            "--test-config",
            str(test_config),
        ]
    )

    assert code == 0, capsys.readouterr().err
    output = json.loads(
        Path(
            yaml.safe_load(test_config.read_text(encoding="utf-8"))["outputs"][
                "final_test"
            ]
        ).read_text(encoding="utf-8")
    )
    assert output["rows"] == n_rows
