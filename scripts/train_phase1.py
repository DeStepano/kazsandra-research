#!/usr/bin/env python3
"""GPU training entry point for the six Phase 1 model configurations.

This provides an executable, documented rerun protocol. Because the original
Phase 1 run scripts/checkpoints were not retained in the public repository,
a rerun is reproducible from these configs but is not claimed to be bitwise
identical to the historical Kaggle runs.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from kazsandra.constants import NUM_CLASSES, OFFICIAL_ROWS, SPLIT_FILES
from kazsandra.data import class_weights
from kazsandra.metrics import report

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_frames(data_dir: Path, include_test: bool = False) -> dict[str, pd.DataFrame]:
    frames = {}
    selected_splits = ("train", "valid", "test") if include_test else ("train", "valid")
    for split in selected_splits:
        filename = SPLIT_FILES[split]
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {split} split: {path}. Run scripts/download_data.py.")
        frame = pd.read_csv(path)
        if len(frame) != OFFICIAL_ROWS[split]:
            raise ValueError(f"{split}: expected {OFFICIAL_ROWS[split]} rows, got {len(frame)}")
        if "label" not in frame:
            raise ValueError(f"{path}: missing label column")
        text_col = "text_cleaned" if "text_cleaned" in frame else "text"
        if text_col not in frame:
            raise ValueError(f"{path}: neither text_cleaned nor text is present")
        raw = frame["text"] if "text" in frame else frame[text_col]
        frame["model_text"] = frame[text_col].fillna(raw).astype(str)
        frame["label"] = frame["label"].astype(int)
        if not set(frame["label"].unique()).issubset(set(range(NUM_CLASSES))):
            raise ValueError(f"{split}: labels must be in 0..4")
        frames[split] = frame
    return frames


def encode_frame(tokenizer, frame: pd.DataFrame, max_len: int) -> TensorDataset:
    enc = tokenizer(
        frame["model_text"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return TensorDataset(
        enc["input_ids"],
        enc["attention_mask"],
        torch.tensor(frame["label"].to_numpy(), dtype=torch.long),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a YAML model config")
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate the official test split. Use only after all model/config choices are frozen.",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("Transformer training requires a CUDA GPU; use a Kaggle T4 or equivalent.")

    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device("cuda")
    data_dir = Path(config.get("data_dir", ROOT / "data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    output_dir = Path(config.get("output_dir", ROOT / "runs" / config["name"]))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(data_dir, include_test=args.evaluate_test)
    weights_dict = class_weights(frames["train"], config["class_weight_mode"])
    class_weight_tensor = torch.tensor(
        [weights_dict[i] for i in range(NUM_CLASSES)], dtype=torch.float32, device=device
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    datasets = {
        split: encode_frame(tokenizer, frame, int(config["max_len"]))
        for split, frame in frames.items()
    }
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=int(config["batch_size"]),
            shuffle=True, num_workers=int(config.get("num_workers", 2)),
            pin_memory=True,
        ),
        "valid": DataLoader(
            datasets["valid"], batch_size=int(config["eval_batch_size"]),
            shuffle=False, num_workers=int(config.get("num_workers", 2)),
            pin_memory=True,
        ),
    }
    if args.evaluate_test:
        loaders["test"] = DataLoader(
            datasets["test"], batch_size=int(config["eval_batch_size"]),
            shuffle=False, num_workers=int(config.get("num_workers", 2)),
            pin_memory=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=NUM_CLASSES
    ).to(device).float()
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
            "weight_decay": float(config["weight_decay"]),
        },
        {
            "params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=float(config["learning_rate"]))
    total_steps = len(loaders["train"]) * int(config["epochs"])
    warmup_steps = int(total_steps * float(config.get("warmup_ratio", 0.0)))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    amp = bool(config.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weight_tensor)

    def evaluate(loader):
        model.eval()
        logits_all, labels_all = [], []
        with torch.inference_mode():
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(device, non_blocking=True)
                attention_mask = attention_mask.to(device, non_blocking=True)
                with torch.autocast("cuda", enabled=amp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits_all.append(logits.float().cpu().numpy())
                labels_all.append(labels.numpy())
        logits = np.concatenate(logits_all)
        labels = np.concatenate(labels_all)
        return logits, labels, float(f1_score(labels, logits.argmax(1), average="macro", zero_division=0))

    best_score, best_epoch, best_state, stale = -1.0, -1, None, 0
    history = []
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        losses = []
        started = time.time()
        for input_ids, attention_mask, labels in loaders["train"]:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        valid_logits, valid_labels, valid_f1 = evaluate(loaders["valid"])
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "valid_macro_f1_raw": valid_f1,
            "seconds": round(time.time() - started, 2),
        })
        print(f"epoch={epoch} loss={np.mean(losses):.5f} valid_macro_f1={valid_f1:.5f}", flush=True)
        if valid_f1 > best_score:
            best_score, best_epoch, stale = valid_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]):
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected")
    model.load_state_dict(best_state)
    if bool(config.get("save_checkpoint", True)):
        torch.save(best_state, output_dir / "best_state.pt")

    results = {
        "config": config,
        "config_path": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_valid_macro_f1_raw": best_score,
        "class_weights": weights_dict,
        "history": history,
        "environment": {
            "python": os.sys.version,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    evaluation_splits = ("valid", "test") if args.evaluate_test else ("valid",)
    results["test_evaluated"] = bool(args.evaluate_test)
    for split in evaluation_splits:
        logits, labels, _ = evaluate(loaders[split])
        np.save(output_dir / f"{split}_logits.npy", logits)
        np.save(output_dir / f"{split}_labels.npy", labels)
        results[split] = report(labels, logits.argmax(axis=1))
    (output_dir / "run_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"saved run to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
