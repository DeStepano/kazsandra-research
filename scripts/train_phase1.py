#!/usr/bin/env python3
"""Train one Phase 1 model from a YAML configuration.

The script reads only the official training and validation splits.  Test data is
evaluated separately by ``evaluate_phase1_checkpoints.py`` after the model pool
and ensemble configuration have been frozen.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NUM_CLASSES = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(path: str, text_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if text_col not in frame.columns:
        raise ValueError(f"{path}: missing text column {text_col!r}")
    frame["_text"] = frame[text_col].fillna(frame["text"]).astype(str)
    frame["label"] = frame["label"].astype(int)
    return frame


def class_weights(labels: np.ndarray, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("every class must be present in the training split")
    if mode == "inverse":
        weights = 1.0 / counts
    elif mode == "sqrt":
        weights = 1.0 / np.sqrt(counts)
    elif mode == "effective":
        beta = 0.999
        effective = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / effective
    else:
        raise ValueError(f"unknown class_weight_mode: {mode}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def tokenize(tokenizer, texts, max_len: int) -> dict:
    encoded = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return encoded


def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, batch_labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            logits.append(output.logits.float().cpu().numpy())
            labels.append(batch_labels.cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def parse_config(argv=None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--historical-schedule", action="store_true",
        help="Keep the YAML epoch count, use constant LR and disable early stopping.",
    )
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.historical_schedule:
        config.update(lr_schedule="constant", warmup_ratio=0.0, early_stopping_patience=0)
    return config


def main() -> None:
    config = parse_config()
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), flush=True)

    train = read_split(config["train_path"], config["text_col"])
    valid = read_split(config["valid_path"], config["text_col"])
    labels = train["label"].to_numpy()
    weights = class_weights(labels, config["class_weight_mode"])

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], use_fast=True
    )
    train_encoded = tokenize(tokenizer, train["_text"], int(config["max_len"]))
    valid_encoded = tokenize(tokenizer, valid["_text"], int(config["max_len"]))
    train_dataset = TensorDataset(
        train_encoded["input_ids"],
        train_encoded["attention_mask"],
        torch.tensor(labels, dtype=torch.long),
    )
    valid_dataset = TensorDataset(
        valid_encoded["input_ids"],
        valid_encoded["attention_mask"],
        torch.tensor(valid["label"].to_numpy(), dtype=torch.long),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=int(config["batch_size"]), shuffle=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=int(config["eval_batch_size"]), shuffle=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=NUM_CLASSES,
    ).to(device)
    model = model.float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    total_steps = max(1, len(train_loader) * int(config["epochs"]))
    warmup_steps = int(float(config.get("warmup_ratio", 0.0)) * total_steps)

    lr_schedule = str(config.get("lr_schedule", "linear")).lower()
    if lr_schedule == "constant":
        # Historical Phase 1 scripts used a constant learning rate.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    elif lr_schedule == "linear":
        def lr_lambda(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return step / max(1, warmup_steps)
            return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        raise ValueError(f"unknown lr_schedule: {lr_schedule}")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=config.get("amp", True) and device.type == "cuda")
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=config.get("amp", True) and device.type == "cuda")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    best_score = -1.0
    best_epoch = 0
    patience = int(config.get("early_stopping_patience", 3))
    bad_epochs = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        for step, (input_ids, attention_mask, batch_labels) in enumerate(train_loader, 1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=config.get("amp", True) and device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, batch_labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("gradient_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            if step % int(config.get("log_every", 100)) == 0:
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {running_loss / step:.6f}",
                    flush=True,
                )

        valid_logits, valid_labels = evaluate(model, valid_loader, device)
        valid_pred = valid_logits.argmax(axis=1)
        score = f1_score(valid_labels, valid_pred, average="macro")
        accuracy = accuracy_score(valid_labels, valid_pred)
        print(
            f"epoch {epoch} loss {running_loss / len(train_loader):.6f} "
            f"valid_accuracy {accuracy:.4f} valid_macro_f1 {score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "valid_macro_f1": score,
                    "config": config,
                },
                output_dir / "best_state.pt",
            )
            np.save(output_dir / "valid_logits.npy", valid_logits)
            np.save(output_dir / "valid_labels.npy", valid_labels)
        else:
            bad_epochs += 1
            if patience > 0 and bad_epochs >= patience:
                print(
                    f"early stopping after epoch {epoch} "
                    f"(no improvement for {bad_epochs} epochs)",
                    flush=True,
                )
                break

    metrics = {
        "model_name": config["model_name"],
        "seed": int(config["seed"]),
        "class_weight_mode": config["class_weight_mode"],
        "epochs": int(config["epochs"]),
        "best_epoch": best_epoch,
        "valid_macro_f1": float(best_score),
    }
    (output_dir / "valid_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("best epoch:", best_epoch, "best valid macro-F1:", best_score)
    print("saved", output_dir)


if __name__ == "__main__":
    main()
