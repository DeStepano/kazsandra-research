from pathlib import Path

import yaml


def test_xlmr_reproduction_config_matches_official_recipe():
    path = Path(__file__).resolve().parents[1] / "configs" / "xlmr_repro.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["model_name"] == "/kaggle/input/xlm-roberta-base"
    assert config["max_len"] == 128
    assert config["batch_size"] == 32
    assert config["epochs"] == 16
    assert config["lr"] == 0.00001
    assert config["weight_decay"] == 0.001
    assert config["warmup_steps"] == 800
    assert config["class_weight_mode"] == "none"
    assert config["early_stopping_patience"] == 3
