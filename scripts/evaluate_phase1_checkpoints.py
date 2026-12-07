#!/usr/bin/env python3
"""Evaluate a frozen Phase 1 checkpoint on the official test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NUM_CLASSES = 5


def read_test(path: str, text_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["_text"] = frame[text_col].fillna(frame["text"]).astype(str)
    frame["label"] = frame["label"].astype(int)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--test-path", default="data/10_sc_test.csv")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    config = yaml.safe_load((checkpoint_dir / "config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = read_test(args.test_path, config["text_col"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    encoded = tokenizer(
        list(test["_text"]),
        truncation=True,
        padding=True,
        max_length=int(config["max_len"]),
        return_tensors="pt",
    )
    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor(test["label"].to_numpy(), dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=int(config["eval_batch_size"]), shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=NUM_CLASSES
    ).to(device).float()
    state = torch.load(checkpoint_dir / "best_state.pt", map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    logits, labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, batch_labels in loader:
            output = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            )
            logits.append(output.logits.float().cpu().numpy())
            labels.append(batch_labels.numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    pred = logits.argmax(axis=1)

    output_dir = Path(args.output_dir or checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "test_logits.npy", logits)
    np.save(output_dir / "test_labels.npy", labels)
    metrics = {
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "weighted_f1": float(f1_score(labels, pred, average="weighted")),
        "per_class_f1": [
            float(value) for value in f1_score(labels, pred, average=None).tolist()
        ],
        "confusion": confusion_matrix(labels, pred, labels=list(range(NUM_CLASSES))).tolist(),
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "test_report.txt").write_text(
        classification_report(labels, pred, digits=4), encoding="utf-8"
    )
    print("saved", output_dir)
    print("test macro-F1", metrics["macro_f1"])


if __name__ == "__main__":
    main()
