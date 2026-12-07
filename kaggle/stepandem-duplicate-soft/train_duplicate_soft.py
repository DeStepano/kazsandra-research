#!/usr/bin/env python3
"""Duplicate-aware soft-label XLM-R training.

Groups identical normalized training reviews.  A repeated group gets a
smoothed rating distribution q; unique reviews stay one-hot.  Training uses
soft cross-entropy with inverse-class and duplicate-group weights.  Validation
and test labels are never used to build q.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

VARIANT = "duplicate_soft"
TEXT_COL = "text_cleaned"
MODEL_NAME = "FacebookAI/xlm-roberta-base"
MAX_LEN = 128
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
EPOCHS = 5
LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 42
NUM_CLASSES = 5
SMOOTH_ALPHA = 1.0

OUTPUT_DIR = Path("/kaggle/working") / VARIANT
DATA_DIR = Path("/kaggle/working") / "kazsandra_data"
FILES = {
    "train": ("06_sc_train_ib/06_sc_train_ib.csv", "06_sc_train_ib.csv"),
    "valid": ("09_sc_valid/09_sc_valid.csv", "09_sc_valid.csv"),
    "test": ("10_sc_test/10_sc_test.csv", "10_sc_test.csv"),
}
BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIPS = {"train": "06_sc_train_ib.zip", "valid": "09_sc_valid.zip", "test": "10_sc_test.zip"}
ROWS = {"train": 140126, "valid": 17516, "test": 17516}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def normalize(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\W+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def download_splits() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, zip_name in ZIPS.items():
        archive = DATA_DIR / zip_name
        csv_name = FILES[split][1]
        if archive.exists() and (DATA_DIR / csv_name).exists():
            continue
        if not archive.exists():
            print("downloading", zip_name, flush=True)
            part = archive.with_name(archive.name + ".part")
            req = urllib.request.Request(BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as response:
                part.write_bytes(response.read())
            part.replace(archive)
        with zipfile.ZipFile(archive) as zf:
            inner = next(name for name in zf.namelist() if name.endswith(".csv"))
            (DATA_DIR / csv_name).write_bytes(zf.read(inner))


def load_splits() -> dict[str, pd.DataFrame]:
    root = Path("/kaggle/input/kazsandra-score-data")
    if not all((root / relative).exists() for relative, _ in FILES.values()):
        download_splits()
        root = DATA_DIR
    frames = {}
    for split, (relative, flat) in FILES.items():
        path = root / relative
        if not path.exists():
            path = root / flat
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if len(frame) != ROWS[split]:
            raise ValueError(f"{split}: expected {ROWS[split]} rows, found {len(frame)}")
        frame["label"] = frame["label"].astype(int)
        if set(frame["label"].unique()) - set(range(NUM_CLASSES)):
            raise ValueError(f"{split}: invalid labels")
        frame["_text"] = frame[TEXT_COL].fillna(frame["text"]).astype(str)
        frame["_norm"] = frame["_text"].map(normalize)
        frames[split] = frame
        print(split, frame.shape, frame["label"].value_counts().sort_index().to_dict(), flush=True)
    return frames


def tokenize(tokenizer, texts):
    return tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt",
    )


def build_soft_targets(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    labels = train["label"].to_numpy()
    prior = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    prior = prior / prior.sum()
    inverse = 1.0 / np.maximum(np.bincount(labels, minlength=NUM_CLASSES), 1)
    inverse = inverse / inverse.mean()
    counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    for text, label in zip(train["_norm"], labels):
        counts[text][int(label)] += 1
    targets = np.zeros((len(train), NUM_CLASSES), dtype=np.float32)
    weights = np.ones(len(train), dtype=np.float32)
    for i, (text, label) in enumerate(zip(train["_norm"], labels)):
        group = counts[text]
        n = group.sum()
        q = (group + SMOOTH_ALPHA * prior) / (n + SMOOTH_ALPHA * NUM_CLASSES)
        targets[i] = q.astype(np.float32)
        weights[i] = inverse[int(label)] / np.sqrt(max(n, 1.0))
    weights = weights / weights.mean()
    print("duplicate groups:", sum(1 for n in (c.sum() for c in counts.values()) if n > 1), flush=True)
    return targets, weights


def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, _, _, batch_labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask).logits
            logits.append(output.float().cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(logits), np.concatenate(labels)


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
    set_seed(SEED)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = load_splits()
    targets, sample_weights = build_soft_targets(frames["train"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    encoded = {split: tokenize(tokenizer, frames[split]["_text"]) for split in frames}
    train_dataset = TensorDataset(
        encoded["train"]["input_ids"],
        encoded["train"]["attention_mask"],
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(sample_weights, dtype=torch.float32),
        torch.tensor(frames["train"]["label"].to_numpy(), dtype=torch.long),
    )
    valid_dataset = TensorDataset(
        encoded["valid"]["input_ids"],
        encoded["valid"]["attention_mask"],
        torch.zeros((len(frames["valid"]), NUM_CLASSES), dtype=torch.float32),
        torch.ones(len(frames["valid"]), dtype=torch.float32),
        torch.tensor(frames["valid"]["label"].to_numpy(), dtype=torch.long),
    )
    test_dataset = TensorDataset(
        encoded["test"]["input_ids"],
        encoded["test"]["attention_mask"],
        torch.zeros((len(frames["test"]), NUM_CLASSES), dtype=torch.float32),
        torch.ones(len(frames["test"]), dtype=torch.float32),
        torch.tensor(frames["test"]["label"].to_numpy(), dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES).to(device)
    model = model.float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=True)

    best = -1.0
    best_epoch = 0
    valid_metrics = {}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, (input_ids, attention_mask, soft_targets, weights, _) in enumerate(train_loader, 1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            soft_targets = soft_targets.to(device)
            weights = weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1)
                loss = (loss * weights).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
            if step % 500 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {total_loss / step:.6f}", flush=True)
        valid_logits, valid_labels = evaluate(model, valid_loader, device)
        score = float(f1_score(valid_labels, valid_logits.argmax(1), average="macro"))
        print(f"epoch {epoch} train_loss {total_loss / len(train_loader):.6f} val_macro_f1 {score:.6f}", flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "valid_macro_f1": score},
                OUTPUT_DIR / "best_state.pt",
            )
            np.save(OUTPUT_DIR / "valid_logits.npy", valid_logits)
            np.save(OUTPUT_DIR / "valid_labels.npy", valid_labels)
            valid_metrics = metrics_dict(valid_labels, valid_logits)

    test_logits, test_labels = evaluate(model, test_loader, device)
    test_metrics = metrics_dict(test_labels, test_logits)
    np.save(OUTPUT_DIR / "test_logits.npy", test_logits)
    np.save(OUTPUT_DIR / "test_labels.npy", test_labels)
    (OUTPUT_DIR / "test_report.txt").write_text(
        classification_report(test_labels, test_logits.argmax(1), labels=list(range(NUM_CLASSES)), digits=4, zero_division=0),
        encoding="utf-8",
    )
    summary = {
        "variant": VARIANT,
        "text_col": TEXT_COL,
        "model_name": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "smooth_alpha": SMOOTH_ALPHA,
        "valid_macro_f1": best,
        "valid": valid_metrics,
        "test": test_metrics,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("BEST_VALID", best, "TEST_MACRO_F1", test_metrics["macro_f1"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
