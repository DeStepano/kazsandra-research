#!/usr/bin/env python3
"""Pilot: Kazakh-to-Russian translation view for KazSAnDRA.

The goal is diagnostic, not a leaderboard entry.  We translate a small sample
with NLLB-200 and compare four views:

  original train -> original valid
  original train -> translated valid
  translated train -> translated valid
  translated train -> original valid

Only aggregate metrics and predictions are written to the output.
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
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

VARIANT = "translation_pilot"
SRC_LANG = "kaz_Cyrl"
TGT_LANG = "rus_Cyrl"
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
CLASSIFIER_MODEL = "FacebookAI/xlm-roberta-base"
MAX_LEN = 128
MAX_NEW_TOKENS = 128
TRANSLATE_BATCH = 16
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 42
NUM_CLASSES = 5
TRAIN_SAMPLES = 2000
VALID_SAMPLES = 1000

OUTPUT_DIR = Path("/kaggle/working") / VARIANT
DATA_DIR = Path("/kaggle/working") / "kazsandra_data"
FILES = {
    "train": ("06_sc_train_ib/06_sc_train_ib.csv", "06_sc_train_ib.csv"),
    "valid": ("09_sc_valid/09_sc_valid.csv", "09_sc_valid.csv"),
}
BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIPS = {"train": "06_sc_train_ib.zip", "valid": "09_sc_valid.zip"}
ROWS = {"train": 140126, "valid": 17516}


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
            part = archive.with_name(archive.name + ".part")
            req = urllib.request.Request(
                BASE_URL + zip_name, headers={"User-Agent": "Mozilla/5.0"}
            )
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
        frame = pd.read_csv(path)
        if len(frame) != ROWS[split]:
            raise ValueError(f"{split}: expected {ROWS[split]}, found {len(frame)}")
        frame["label"] = frame["label"].astype(int)
        frame["_text"] = frame["text_cleaned"].fillna(frame["text"]).astype(str)
        frames[split] = frame
        print(split, frame.shape, flush=True)
    return frames


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    weights = 1.0 / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def translate(texts: list[str], tokenizer, model, device) -> list[str]:
    tokenizer.src_lang = SRC_LANG
    target_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    result: list[str] = []
    for start in range(0, len(texts), TRANSLATE_BATCH):
        batch_texts = texts[start : start + TRANSLATE_BATCH]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **enc,
                forced_bos_token_id=target_id,
                max_new_tokens=MAX_NEW_TOKENS,
            )
        result.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        print(f"translated {min(start + TRANSLATE_BATCH, len(texts))}/{len(texts)}", flush=True)
    return result


def metrics_dict(labels: np.ndarray, logits: np.ndarray) -> dict:
    pred = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "weighted_f1": float(f1_score(labels, pred, average="weighted")),
        "per_class_f1": [
            float(x)
            for x in f1_score(labels, pred, average=None, labels=list(range(NUM_CLASSES)))
        ],
        "prediction_counts": [int(x) for x in np.bincount(pred, minlength=NUM_CLASSES)],
        "confusion": confusion_matrix(
            labels, pred, labels=list(range(NUM_CLASSES))
        ).tolist(),
    }


def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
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


def train_view(
    train_texts: list[str],
    train_labels: np.ndarray,
    valid_views: dict[str, tuple[list[str], np.ndarray]],
    device,
    name: str,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL, use_fast=True)
    tokenized = tokenizer(
        train_texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
    )
    train_loader = DataLoader(
        TensorDataset(
            tokenized["input_ids"],
            tokenized["attention_mask"],
            torch.tensor(train_labels, dtype=torch.long),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    encoded_valid = {}
    loaders = {}
    for view, (texts, labels) in valid_views.items():
        tokenized_valid = tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )
        encoded_valid[view] = (tokenized_valid, labels)
        loaders[view] = DataLoader(
            TensorDataset(
                tokenized_valid["input_ids"],
                tokenized_valid["attention_mask"],
                torch.tensor(labels, dtype=torch.long),
            ),
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL, num_labels=NUM_CLASSES
    ).to(device).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=class_weights(train_labels).to(device)
    )
    best = -1.0
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach().cpu())
        scores = {}
        for view in valid_views:
            logits, labels = evaluate(model, loaders[view], device)
            scores[view] = metrics_dict(labels, logits)
        score = scores[next(iter(valid_views))]["macro_f1"]
        print(
            name,
            "epoch",
            epoch,
            "train_loss",
            round(total / len(train_loader), 6),
            {view: round(scores[view]["macro_f1"], 6) for view in scores},
            flush=True,
        )
        if score > best:
            best = score
            best_epoch = epoch
            for view in valid_views:
                logits, labels = evaluate(model, loaders[view], device)
                np.save(OUTPUT_DIR / f"{name}_{view}_logits.npy", logits)
                np.save(OUTPUT_DIR / f"{name}_{view}_labels.npy", labels)
                (OUTPUT_DIR / f"{name}_{view}_metrics.json").write_text(
                    json.dumps(metrics_dict(labels, logits), indent=2) + "\n",
                    encoding="utf-8",
                )

    # Re-evaluate the last state for the final artifact; the best epoch logits
    # are already written above.
    final = {}
    for view in valid_views:
        logits, labels = evaluate(model, loaders[view], device)
        final[view] = metrics_dict(labels, logits)
    return {"best_epoch": best_epoch, "best_score": best, "final": final}


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: GPU is required", flush=True)
        sys.exit(2)
    set_seed(SEED)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = load_splits()
    train = frames["train"].sample(n=TRAIN_SAMPLES, random_state=SEED).reset_index(drop=True)
    valid = frames["valid"].sample(n=VALID_SAMPLES, random_state=SEED).reset_index(drop=True)
    print("pilot:", len(train), len(valid), flush=True)

    print("loading NLLB", flush=True)
    translation_tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_MODEL, torch_dtype=torch.float16
    ).to(device).eval()
    train_translated = translate(train["_text"].tolist(), translation_tokenizer, translation_model, device)
    valid_translated = translate(valid["_text"].tolist(), translation_tokenizer, translation_model, device)
    del translation_model
    torch.cuda.empty_cache()

    train_labels = train["label"].to_numpy()
    valid_labels = valid["label"].to_numpy()
    original_train = train["_text"].tolist()
    original_valid = valid["_text"].tolist()

    # View A: original training, evaluate original and translated validation.
    view_a = train_view(
        original_train,
        train_labels,
        {"original": (original_valid, valid_labels), "translated": (valid_translated, valid_labels)},
        device,
        "original",
    )
    # View B: translated training, evaluate translated and original validation.
    view_b = train_view(
        train_translated,
        train_labels,
        {"translated": (valid_translated, valid_labels), "original": (original_valid, valid_labels)},
        device,
        "translated",
    )

    summary = {
        "variant": VARIANT,
        "source_language": SRC_LANG,
        "target_language": TGT_LANG,
        "translation_model": NLLB_MODEL,
        "classifier_model": CLASSIFIER_MODEL,
        "train_samples": len(train),
        "valid_samples": len(valid),
        "original_view": view_a,
        "translated_view": view_b,
    }
    (OUTPUT_DIR / "translation_pilot_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
