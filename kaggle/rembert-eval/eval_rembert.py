#!/usr/bin/env python3
"""Evaluate the best validation checkpoint of the RemBERT 9-epoch run."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "google/rembert"
MAX_LEN = 128
BATCH_SIZE = 32
NUM_CLASSES = 5
OUTPUT_DIR = Path("/kaggle/working/rembert_eval")
DATA_DIR = Path("/kaggle/working/kazsandra_data")
FILES = {
    "valid": ("09_sc_valid/09_sc_valid.csv", "09_sc_valid.csv"),
    "test": ("10_sc_test/10_sc_test.csv", "10_sc_test.csv"),
}
BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIPS = {"valid": "09_sc_valid.zip", "test": "10_sc_test.zip"}
ROWS = {"valid": 17516, "test": 17516}
STATE_PATH = Path("/kaggle/input/kazsandra-rembert-best/best_state.pt")


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, zip_name in ZIPS.items():
        archive = DATA_DIR / zip_name
        csv_name = FILES[split][1]
        if archive.exists() and (DATA_DIR / csv_name).exists():
            continue
        part = archive.with_name(archive.name + ".part")
        req = urllib.request.Request(BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as response:
            part.write_bytes(response.read())
        part.replace(archive)
        with zipfile.ZipFile(archive) as zf:
            inner = next(name for name in zf.namelist() if name.endswith(".csv"))
            (DATA_DIR / csv_name).write_bytes(zf.read(inner))


def load_splits() -> dict[str, pd.DataFrame]:
    download()
    frames = {}
    for split, (_, flat) in FILES.items():
        frame = pd.read_csv(DATA_DIR / flat)
        if len(frame) != ROWS[split]:
            raise ValueError(f"{split}: unexpected rows {len(frame)}")
        frame["label"] = frame["label"].astype(int)
        frame["_text"] = frame["text_cleaned"].fillna(frame["text"]).astype(str)
        frames[split] = frame
        print(split, frame.shape, frame["label"].value_counts().sort_index().to_dict(), flush=True)
    return frames


def metrics_dict(labels, logits) -> dict:
    pred = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "weighted_f1": float(f1_score(labels, pred, average="weighted")),
        "per_class_f1": [float(x) for x in f1_score(labels, pred, average=None, labels=list(range(NUM_CLASSES)))],
        "confusion": confusion_matrix(labels, pred, labels=list(range(NUM_CLASSES))).tolist(),
    }


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: GPU is required", flush=True)
        sys.exit(2)
    if not STATE_PATH.exists():
        raise FileNotFoundError(STATE_PATH)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    loaders = {}
    for split, frame in frames.items():
        encoded = tokenizer(
            list(frame["_text"]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        dataset = TensorDataset(
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.tensor(frame["label"].to_numpy(), dtype=torch.long),
        )
        loaders[split] = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES)
    state = torch.load(STATE_PATH, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    print("loaded state epoch", state.get("epoch"), "valid", state.get("valid_macro_f1"), flush=True)

    output = {"checkpoint_epoch": int(state.get("epoch", -1))}
    with torch.no_grad():
        for split, loader in loaders.items():
            logits, labels = [], []
            for input_ids, attention_mask, batch_labels in loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits.append(out.float().cpu().numpy())
                labels.append(batch_labels.numpy())
            logits = np.concatenate(logits)
            labels = np.concatenate(labels)
            np.save(OUTPUT_DIR / f"{split}_logits.npy", logits)
            np.save(OUTPUT_DIR / f"{split}_labels.npy", labels)
            output[split] = metrics_dict(labels, logits)
            if split == "test":
                (OUTPUT_DIR / "test_report.txt").write_text(
                    classification_report(
                        labels,
                        logits.argmax(1),
                        labels=list(range(NUM_CLASSES)),
                        digits=4,
                        zero_division=0,
                    ),
                    encoding="utf-8",
                )
            print(split, output[split]["macro_f1"], flush=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
