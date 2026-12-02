import ast
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "reproduce_xlmr.py"
KERNEL_SCRIPT = REPO_ROOT / "kaggle" / "xlmr-repro" / "reproduce_xlmr.py"
YAML_CONFIG = REPO_ROOT / "configs" / "xlmr_repro.yaml"
KERNEL_METADATA = REPO_ROOT / "kaggle" / "xlmr-repro" / "kernel-metadata.json"

RECIPE_KEYS = (
    "max_len",
    "batch_size",
    "epochs",
    "lr",
    "weight_decay",
    "warmup_steps",
    "class_weight_mode",
    "early_stopping_patience",
)

OFFICIAL_RECIPE = {
    "max_len": 128,
    "batch_size": 32,
    "epochs": 16,
    "lr": 0.00001,
    "weight_decay": 0.001,
    "warmup_steps": 800,
    "class_weight_mode": "none",
    "early_stopping_patience": 3,
}


def script_config(path: Path = SCRIPT) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CONFIG"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"CONFIG assignment not found in {path}")


def test_script_config_matches_official_recipe():
    config = script_config()
    for key, expected in OFFICIAL_RECIPE.items():
        assert config[key] == expected, key
    assert config["model_name"] == "/kaggle/input/xlm-roberta-base"


def test_yaml_contract_matches_script_config():
    # The script CONFIG is the runtime source of truth; the YAML is the
    # human-readable contract and must stay in sync with it.
    config = script_config()
    contract = yaml.safe_load(YAML_CONFIG.read_text(encoding="utf-8"))
    for key in RECIPE_KEYS:
        assert contract[key] == config[key], key
    assert contract["model_name"] == config["model_name"]


def test_kernel_script_is_byte_identical_copy():
    assert SCRIPT.read_bytes() == KERNEL_SCRIPT.read_bytes()


def test_kernel_metadata_uses_kaggle_sources_and_internet_fallback():
    metadata = json.loads(KERNEL_METADATA.read_text(encoding="utf-8"))
    assert metadata["code_file"] == "reproduce_xlmr.py"
    assert metadata["enable_internet"] is True
    assert set(metadata["dataset_sources"]) == {
        "stepandem/kazsandra-score-data",
        "stepandem/xlm-roberta-base",
    }
