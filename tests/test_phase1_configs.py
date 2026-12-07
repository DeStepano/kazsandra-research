from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "phase1"


def test_phase1_configs_cover_the_six_models():
    names = {path.stem for path in CONFIG_DIR.glob("*.yaml")}
    assert names == {"base", "seed_123", "seed_2024", "mbert", "no_weights", "mdeberta"}


def test_phase1_configs_are_train_valid_only():
    required = {
        "model_name",
        "seed",
        "output_dir",
        "train_path",
        "valid_path",
        "text_col",
        "max_len",
        "batch_size",
        "eval_batch_size",
        "epochs",
        "lr",
        "weight_decay",
        "gradient_clip",
        "class_weight_mode",
        "warmup_ratio",
        "amp",
    }
    for path in CONFIG_DIR.glob("*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert required <= set(config), path.name
        assert "test_path" not in config, path.name
        assert config["text_col"] == "text_cleaned", path.name
