#!/usr/bin/env python3
"""Domain-adaptive MLM + five-class classification for KazSAnDRA.

Stage 1 continues XLM-R masked-language-model pretraining on the official
training texts only. Stage 2 fine-tunes the resulting encoder for five-class
score classification. The test split is touched only after the best validation
checkpoint is fixed.
"""

from __future__ import annotations

import json
import os
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
)

MODEL_NAME = "FacebookAI/xlm-roberta-base"
VARIANT = "xlmr_mlm"
MLM_EPOCHS = 3
MAX_LEN = 128
MLM_BATCH_SIZE = 8
MLM_GRAD_ACCUM = 4
CLS_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
MLM_LR = 2e-5
CLS_LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
CLS_EPOCHS = 5
PATIENCE = 2
SEED = 42
NUM_CLASSES = 5

OUTPUT_DIR = Path("/kaggle/working") / VARIANT
DATA_DIR = Path("/kaggle/working") / "kazsandra_data"
MLM_DIR = OUTPUT_DIR / "mlm"
MLM_CHECKPOINT_DIR = OUTPUT_DIR / "mlm_checkpoints"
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
        frame["_text"] = frame["text_cleaned"].fillna(frame["text"]).astype(str)
        frames[split] = frame
        print(split, frame.shape, frame["label"].value_counts().sort_index().to_dict(), flush=True)
    return frames


class TextDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        item = {
            "input_ids": torch.tensor(self.encodings["input_ids"][index], dtype=torch.long),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][index], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return item


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("class missing from train")
    weights = 1.0 / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, batch_labels in loader:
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


def run_mlm(frames, tokenizer, device):
    print("stage 1: domain-adaptive MLM", MLM_EPOCHS, "epoch(s)", flush=True)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(device).float()
    model.gradient_checkpointing_enable()
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    dataset = TextDataset(frames["train"]["_text"], tokenizer=tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=MLM_BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=MLM_LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    for epoch in range(1, MLM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast("cuda", enabled=True):
                loss = model(**batch).loss / MLM_GRAD_ACCUM
            scaler.scale(loss).backward()
            if step % MLM_GRAD_ACCUM == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach().cpu()) * MLM_GRAD_ACCUM
            if step % 500 == 0:
                print(f"mlm epoch {epoch} step {step}/{len(loader)} loss {total_loss / step:.6f}", flush=True)
        print(f"mlm epoch {epoch} loss {total_loss / len(loader):.6f}", flush=True)
        checkpoint = MLM_CHECKPOINT_DIR / f"epoch_{epoch}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        (OUTPUT_DIR / "mlm_progress.json").write_text(
            json.dumps(
                {
                    "epoch": epoch,
                    "epochs": MLM_EPOCHS,
                    "loss": total_loss / len(loader),
                    "checkpoint": str(checkpoint),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("mlm checkpoint saved", checkpoint, flush=True)
    MLM_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MLM_DIR)
    tokenizer.save_pretrained(MLM_DIR)
    del model
    torch.cuda.empty_cache()
    print("mlm saved", MLM_DIR, flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: GPU is required", flush=True)
        sys.exit(2)
    set_seed(SEED)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    run_mlm(frames, tokenizer, device)

    print("stage 2: five-class classification", flush=True)
    cls_tokenizer = AutoTokenizer.from_pretrained(MLM_DIR, use_fast=True)
    encoded = {
        split: cls_tokenizer(
            list(frames[split]["_text"]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        for split in frames
    }
    loaders = {}
    for split, values in encoded.items():
        dataset = TensorDataset(
            values["input_ids"],
            values["attention_mask"],
            torch.tensor(frames[split]["label"].to_numpy(), dtype=torch.long),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=CLS_BATCH_SIZE if split == "train" else EVAL_BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=2,
            pin_memory=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        MLM_DIR, num_labels=NUM_CLASSES
    ).to(device).float()
    weights = class_weights(frames["train"]["label"].to_numpy()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CLS_LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=True)

    best = -1.0
    best_epoch = 0
    bad_epochs = 0
    valid_metrics = None
    for epoch in range(1, CLS_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, (input_ids, attention_mask, batch_labels) in enumerate(loaders["train"], 1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, batch_labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
            if step % 500 == 0:
                print(f"epoch {epoch} step {step}/{len(loaders['train'])} loss {total_loss / step:.6f}", flush=True)
        valid_logits, valid_labels = evaluate(model, loaders["valid"], device)
        score = float(f1_score(valid_labels, valid_logits.argmax(1), average="macro"))
        print(f"epoch {epoch} train_loss {total_loss / len(loaders['train']):.6f} val_macro_f1 {score:.6f}", flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "valid_macro_f1": score},
                OUTPUT_DIR / "best_state.pt",
            )
            np.save(OUTPUT_DIR / "valid_logits.npy", valid_logits)
            np.save(OUTPUT_DIR / "valid_labels.npy", valid_labels)
            valid_metrics = metrics_dict(valid_labels, valid_logits)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early stopping after epoch {epoch}", flush=True)
                break

    state = torch.load(OUTPUT_DIR / "best_state.pt", map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print("loaded best epoch", state["epoch"], flush=True)
    test_logits, test_labels = evaluate(model, loaders["test"], device)
    test_metrics = metrics_dict(test_labels, test_logits)
    np.save(OUTPUT_DIR / "test_logits.npy", test_logits)
    np.save(OUTPUT_DIR / "test_labels.npy", test_labels)
    (OUTPUT_DIR / "test_report.txt").write_text(
        classification_report(
            test_labels,
            test_logits.argmax(1),
            labels=list(range(NUM_CLASSES)),
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    summary = {
        "variant": VARIANT,
        "model_name": MODEL_NAME,
        "mlm_epochs": MLM_EPOCHS,
        "seed": SEED,
        "classification_epochs": CLS_EPOCHS,
        "best_epoch": best_epoch,
        "valid_macro_f1": best,
        "valid": valid_metrics,
        "test": test_metrics,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("BEST_VALID", best, "TEST_MACRO_F1", test_metrics["macro_f1"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
