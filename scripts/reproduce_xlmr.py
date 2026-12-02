#!/usr/bin/env python3
"""Official-recipe XLM-R-base reproduction for KazSAnDRA SC.

This script is intentionally standalone so it can be uploaded as a Kaggle
script kernel. It never trains on CPU: the process exits if CUDA is absent.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Runtime source of truth. `configs/xlmr_repro.yaml` is the human-readable
# contract and must stay in sync with these values; tests enforce the match.
CONFIG = {
    "name": "xlmr_repro",
    "model_name": "/kaggle/input/xlm-roberta-base",
    "data_dir": "/kaggle/input/kazsandra-score-data",
    "output_dir": "/kaggle/working",
    "text_col": "text_cleaned",
    "max_len": 128,
    "batch_size": 32,
    "eval_batch_size": 64,
    "epochs": 16,
    "lr": 1e-5,
    "weight_decay": 1e-3,
    "warmup_steps": 800,
    "class_weight_mode": "none",
    "label_smoothing": 0.0,
    "seed": 42,
    "early_stopping_patience": 3,
    "amp": True,
    "save_state": False,
}

FILES = {
    "train": ("06_sc_train_ib/06_sc_train_ib.csv", "06_sc_train_ib.csv"),
    "valid": ("09_sc_valid/09_sc_valid.csv", "09_sc_valid.csv"),
    "test": ("10_sc_test/10_sc_test.csv", "10_sc_test.csv"),
}

BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
DATA_ZIPS = {
    "train": "06_sc_train_ib.zip",
    "valid": "09_sc_valid.zip",
    "test": "10_sc_test.zip",
}

NUM_CLASSES = 5
OFFICIAL_ROWS = {"train": 140126, "valid": 17516, "test": 17516}


def _download_splits(root: Path) -> None:
    """Download/extract official CSVs when the Kaggle dataset is unavailable."""
    root.mkdir(parents=True, exist_ok=True)
    print("Kaggle data dataset unavailable; downloading from GitHub", flush=True)
    for split, zip_name in DATA_ZIPS.items():
        archive = root / zip_name
        if not archive.exists():
            part = archive.with_name(archive.name + ".part")
            request = urllib.request.Request(
                BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"}
            )
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    part.write_bytes(response.read())
                part.replace(archive)
            except Exception:
                part.unlink(missing_ok=True)
                raise
        with zipfile.ZipFile(archive) as zf:
            csv_name = next(name for name in zf.namelist() if name.endswith(".csv"))
            (root / FILES[split][1]).write_bytes(zf.read(csv_name))


def load_config() -> dict:
    config_path = os.environ.get("KAZSANDRA_CONFIG")
    if config_path and Path(config_path).exists():
        import yaml

        with open(config_path, encoding="utf-8") as handle:
            CONFIG.update(yaml.safe_load(handle))
    return CONFIG


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def load_splits(config: dict) -> dict[str, pd.DataFrame]:
    root = Path(config["data_dir"])
    if not all(
        (root / relative).exists() or (root / flat).exists()
        for relative, flat in FILES.values()
    ):
        root = Path(config["output_dir"]) / "kazsandra_data"
        _download_splits(root)
    splits = {}
    for split, (relative, flat) in FILES.items():
        path = root / relative
        if not path.exists():
            path = root / flat
        if not path.exists():
            raise FileNotFoundError(f"missing {split}: {path}")
        frame = pd.read_csv(path)
        expected_rows = OFFICIAL_ROWS[split]
        if len(frame) != expected_rows:
            raise ValueError(
                f"{split}: expected {expected_rows} rows, found {len(frame)} "
                f"in {path}"
            )
        frame["label"] = frame["label"].astype(int)
        unknown = sorted(set(frame["label"].unique()) - set(range(NUM_CLASSES)))
        if unknown:
            raise ValueError(
                f"{split}: labels must be in 0..{NUM_CLASSES - 1}, "
                f"found {unknown}"
            )
        text_col = config["text_col"] if config["text_col"] in frame.columns else "text"
        frame["text"] = frame[text_col].fillna(frame["text"]).astype(str)
        splits[split] = frame
        print(split, frame.shape, frame["label"].value_counts().sort_index().to_dict())
    return splits


def make_optimizer(model, config: dict):
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "layer_norm.bias"]
    parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": config["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(parameters, lr=config["lr"])


def main() -> None:
    config = load_config()
    if config["class_weight_mode"] != "none":
        raise ValueError(
            "this reproduction supports only class_weight_mode='none', "
            f"got {config['class_weight_mode']!r}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    if device.type != "cuda":
        print("ERROR: transformer training is Kaggle-GPU only", flush=True)
        sys.exit(2)
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    set_seed(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(config)
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    model_path = Path(config["model_name"])
    local_only = (model_path / "config.json").exists()
    model_name = str(model_path) if local_only else "FacebookAI/xlm-roberta-base"
    if not local_only:
        print("local model unavailable; using Hugging Face fallback", flush=True)
    print("model_name:", model_name, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, local_files_only=local_only
    )
    print("tokenizer loaded", flush=True)

    def encode(frame):
        return tokenizer(
            frame["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=int(config["max_len"]),
            return_tensors="pt",
        )

    def make_loader(frame, batch_size, shuffle):
        encoded = encode(frame)
        dataset = TensorDataset(
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.tensor(frame["label"].to_numpy(), dtype=torch.long),
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=True,
        )

    train_loader = make_loader(train, int(config["batch_size"]), True)
    valid_loader = make_loader(valid, int(config["eval_batch_size"]), False)
    test_loader = make_loader(test, int(config["eval_batch_size"]), False)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_CLASSES, local_files_only=local_only
    ).to(device)
    model = model.float()
    optimizer = make_optimizer(model, config)
    total_steps = len(train_loader) * int(config["epochs"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(config["warmup_steps"]),
        num_training_steps=total_steps,
    )
    use_amp = bool(config["amp"]) and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=float(config["label_smoothing"])
    )

    def autocast():
        if hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=use_amp)
        return torch.cuda.amp.autocast(enabled=use_amp)

    def evaluate(loader):
        model.eval()
        logits_all, labels_all = [], []
        with torch.inference_mode(), autocast():
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(device, non_blocking=True)
                attention_mask = attention_mask.to(device, non_blocking=True)
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
                logits_all.append(logits.float().cpu().numpy())
                labels_all.append(labels.numpy())
        logits = np.concatenate(logits_all)
        labels = np.concatenate(labels_all)
        pred = logits.argmax(axis=1)
        return {
            "logits": logits,
            "labels": labels,
            "accuracy": float(accuracy_score(labels, pred)),
            "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(labels, pred, average="weighted", zero_division=0)
            ),
        }

    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    bad_epochs = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        started = time.time()
        total_loss = 0.0
        for step, (input_ids, attention_mask, labels) in enumerate(train_loader, 1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())
            if step % 500 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {total_loss / step:.4f}",
                    flush=True,
                )
        valid_metrics = evaluate(valid_loader)
        print(
            f"epoch {epoch} train_loss {total_loss / len(train_loader):.4f} "
            f"val_acc {valid_metrics['accuracy']:.4f} "
            f"val_macro_f1 {valid_metrics['macro_f1']:.4f} "
            f"val_weighted_f1 {valid_metrics['weighted_f1']:.4f} "
            f"time {time.time() - started:.0f}s",
            flush=True,
        )
        if valid_metrics["macro_f1"] > best["macro_f1"]:
            best = {
                "macro_f1": valid_metrics["macro_f1"],
                "epoch": epoch,
                "state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(config["early_stopping_patience"]):
                print("early stopping", flush=True)
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
        print("best epoch:", best["epoch"], "best val macro_f1:", best["macro_f1"])
        if config["save_state"]:
            torch.save(best["state"], output_dir / "best_state.pt")

    for split, loader in [("valid", valid_loader), ("test", test_loader)]:
        metrics = evaluate(loader)
        print(f"\n=== {split} ===")
        print("accuracy", round(metrics["accuracy"], 4))
        print("macro_f1", round(metrics["macro_f1"], 4))
        print("weighted_f1", round(metrics["weighted_f1"], 4))
        print(
            classification_report(
                metrics["labels"],
                metrics["logits"].argmax(axis=1),
                digits=4,
                zero_division=0,
            )
        )
        print("confusion_matrix")
        print(confusion_matrix(metrics["labels"], metrics["logits"].argmax(axis=1)))
        np.save(output_dir / f"{split}_logits.npy", metrics["logits"])
        np.save(output_dir / f"{split}_labels.npy", metrics["labels"])
        (output_dir / f"{split}_report.txt").write_text(
            classification_report(
                metrics["labels"],
                metrics["logits"].argmax(axis=1),
                digits=4,
                zero_division=0,
            ),
            encoding="utf-8",
        )
        (output_dir / f"{split}_metrics.json").write_text(
            json.dumps(
                {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
