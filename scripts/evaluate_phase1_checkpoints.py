#!/usr/bin/env python3
"""Evaluate frozen Phase 1 checkpoints on the official test split.

Train all candidate models first with scripts/train_phase1.py (which saves
validation outputs but does not touch the test split by default). Freeze the
model/config/ensemble choices, then run this script once to create test logits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS, SPLIT_FILES
from kazsandra.metrics import report

ROOT = Path(__file__).resolve().parents[1]
PREFIX = {
    "base": "base",
    "seed_123": "seed_123",
    "seed_2024": "seed_2024",
    "mbert": "mbert",
    "no_weights": "no_weights",
    "mdeberta": "mdeberta_base_ce",
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs", nargs="+", required=True,
        help="Frozen YAML configs, one for each ensemble member.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results/logits")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Official test inference requires a CUDA GPU.")
    device = torch.device("cuda")
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_path = ROOT / "data" / SPLIT_FILES["test"]
    frame = pd.read_csv(test_path)
    if len(frame) != OFFICIAL_ROWS["test"]:
        raise ValueError(
            f"Official test: expected {OFFICIAL_ROWS['test']} rows, got {len(frame)}"
        )
    text_col = "text_cleaned" if "text_cleaned" in frame else "text"
    if "text" in frame:
        frame["model_text"] = frame[text_col].fillna(frame["text"]).astype(str)
    else:
        frame["model_text"] = frame[text_col].astype(str)
    labels = frame["label"].astype(int).to_numpy()
    if not set(np.unique(labels)).issubset(set(range(NUM_CLASSES))):
        raise ValueError("Test labels must be in 0..4")

    seen = set()
    for config_arg in args.configs:
        config_path = resolve_path(config_arg)
        import yaml
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        name = str(config["name"])
        if name not in PREFIX:
            raise ValueError(f"Unknown Phase 1 model name: {name}")
        if name in seen:
            raise ValueError(f"Duplicate config for model: {name}")
        seen.add(name)

        run_dir = resolve_path(config["output_dir"])
        checkpoint = run_dir / "best_state.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing checkpoint {checkpoint}; train this config first."
            )
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
        encoded = tokenizer(
            frame["model_text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=int(config["max_len"]),
            return_tensors="pt",
        )
        dataset = torch.utils.data.TensorDataset(
            encoded["input_ids"], encoded["attention_mask"]
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            config["model_name"], num_labels=NUM_CLASSES
        ).to(device).float()
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        logits_all = []
        with torch.inference_mode():
            for input_ids, attention_mask in loader:
                logits = model(
                    input_ids=input_ids.to(device, non_blocking=True),
                    attention_mask=attention_mask.to(device, non_blocking=True),
                ).logits
                logits_all.append(logits.float().cpu().numpy())
        logits = np.concatenate(logits_all)
        if logits.shape != (OFFICIAL_ROWS["test"], NUM_CLASSES):
            raise ValueError(f"{name}: unexpected test logits shape {logits.shape}")

        prefix = PREFIX[name]
        np.save(output_dir / f"{prefix}_test_logits.npy", logits)
        np.save(output_dir / f"{prefix}_test_labels.npy", labels)

        # Copy the validation outputs produced during training into the
        # canonical layout expected by the ensemble/evaluation scripts.
        valid_logits_path = run_dir / "valid_logits.npy"
        valid_labels_path = run_dir / "valid_labels.npy"
        if not valid_logits_path.exists() or not valid_labels_path.exists():
            raise FileNotFoundError(f"{name}: missing saved validation logits/labels")
        np.save(output_dir / f"{prefix}_valid_logits.npy", np.load(valid_logits_path))
        np.save(output_dir / f"{prefix}_valid_labels.npy", np.load(valid_labels_path))

        metrics = report(labels, logits.argmax(axis=1))
        metrics_dir = ROOT / "results" / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / f"retrained_phase1_{name}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\\n",
            encoding="utf-8",
        )
        print(name, metrics["macro_f1"], flush=True)
        del model
        torch.cuda.empty_cache()

    if seen != set(PREFIX):
        missing = sorted(set(PREFIX) - seen)
        raise ValueError(f"Expected all six Phase 1 configs; missing: {missing}")
    print(f"Saved aligned frozen test predictions to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
