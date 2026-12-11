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

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    rng = np.random.default_rng(7)
    for name in ALL6:
        np.save(logits_dir / f"{name}_valid_logits.npy", rng.normal(size=(n_rows, 5)))
        np.save(logits_dir / f"{name}_valid_labels.npy", labels)

    output_dir = tmp_path / "results"
    config = {
        "protocol": "phase4_cli_test",
        "data": {"dir": str(data_dir), "expected_valid_rows": n_rows},
        "logits": {"dir": str(logits_dir), "manifest": str(manifest_path)},
        "search": {
            "repeats": [42, 2026],
            "outer_folds": 5,
            "k_a": 3,
            "k_b": 2,
            "inner_seed": 42,
        },
        "outputs": {
            "nested_cv": str(output_dir / "phase4_nested_cv.json"),
            "shortlists": str(output_dir / "phase4_shortlists.json"),
            "oof": str(output_dir / "phase4_valid_oof.npz"),
            "frozen_selection": str(output_dir / "phase4_frozen_selection.json"),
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
        "logits": {
            "dir": str(setup["logits_dir"]),
            "manifest": str(setup["manifest_path"]),
        },
        "outputs": {"final_test": str(tmp_path / "results" / "phase4_test.json")},
    }
    path = tmp_path / "phase4_test.yaml"
    _write_config(path, config)
    return path


def _freeze(cli, config_path: Path) -> dict:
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
        np.save(logits_dir / f"{name}_test_logits.npy", rng.normal(size=(len(labels), 5)))
        np.save(logits_dir / f"{name}_test_labels.npy", labels)


def test_checked_in_search_config_has_no_test_references():
    cli = _cli()
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "phase4_search.yaml").read_text(encoding="utf-8")
    )
    cli.assert_no_test_reference(config)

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


def test_nested_cv_does_not_read_test_files(tmp_path, monkeypatch, capsys):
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
    nested = json.loads(
        Path(config["outputs"]["nested_cv"]).read_text(encoding="utf-8")
    )
    shortlists = json.loads(
        Path(config["outputs"]["shortlists"]).read_text(encoding="utf-8")
    )
    oof = np.load(config["outputs"]["oof"])

    assert [item["seed"] for item in nested["repeats"]] == [42, 2026]
    assert len(nested["repeats"][0]["folds"]) == 5
    assert [item["seed"] for item in shortlists["repeats"]] == [42, 2026]
    np.testing.assert_array_equal(oof["labels"], setup["labels"])
    assert oof["fold_seed_42"].shape == setup["labels"].shape
    assert oof["pred_seed_2026"].shape == setup["labels"].shape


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


def test_final_valid_selection_writes_frozen_artifact_with_hashes(tmp_path):
    cli = _cli()
    setup = _search_setup(tmp_path)

    frozen = _freeze(cli, setup["config_path"])
    assert frozen["selected_models"]
    assert set(frozen["selected_models"]) <= set(ALL6)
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


def test_final_test_eval_rejects_stale_config_hash(tmp_path, capsys):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(tmp_path, setup, Path(
        setup["config"]["outputs"]["frozen_selection"]
    ))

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
        tmp_path, setup, Path(setup["config"]["outputs"]["frozen_selection"])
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
        np.save(
            logits_dir / f"{culprit}_test_labels.npy", (labels + 1) % 5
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
    assert expected in capsys.readouterr().err.lower()


def test_final_test_eval_writes_exploratory_metrics_without_selection(
    tmp_path, monkeypatch, capsys
):
    cli = _cli()
    setup = _search_setup(tmp_path)
    frozen = _freeze(cli, setup["config_path"])
    test_config = _test_config(
        tmp_path, setup, Path(setup["config"]["outputs"]["frozen_selection"])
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
    output = json.loads(Path(
        yaml.safe_load(test_config.read_text(encoding="utf-8"))["outputs"]["final_test"]
    ).read_text(encoding="utf-8"))
    assert output["exploratory"] is True
    assert output["rows"] == n_rows
    assert output["selected_models"] == frozen["selected_models"]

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
