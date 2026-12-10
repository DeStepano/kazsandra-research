#!/usr/bin/env python3
"""Diagnostic: can XLM-R-large fit a small KazSAnDRA subset without AMP?"""

from __future__ import annotations

import json
import math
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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "FacebookAI/xlm-roberta-large"
OUTPUT_DIR = Path("/kaggle/working/xlmr_large_tiny_balanced")
DATA_DIR = Path("/kaggle/working/kazsandra_data")
BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIP_NAME = "06_sc_train_ib.zip"
CSV_NAME = "06_sc_train_ib.csv"
SAMPLE = 250
MAX_LEN = 128
BATCH = 4
STEPS = 500
LR = 2e-5
SEED = 42


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv = DATA_DIR / CSV_NAME
    if csv.exists():
        return
    archive = DATA_DIR / ZIP_NAME
    part = archive.with_name(archive.name + ".part")
    req = urllib.request.Request(BASE_URL + ZIP_NAME, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as response:
        part.write_bytes(response.read())
    part.replace(archive)
    with zipfile.ZipFile(archive) as zf:
        inner = next(name for name in zf.namelist() if name.endswith(".csv"))
        csv.write_bytes(zf.read(inner))


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: GPU required", flush=True)
        sys.exit(2)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    print("device", device, "gpu", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    download()
    frame = pd.read_csv(DATA_DIR / CSV_NAME)
    frame["label"] = frame["label"].astype(int)
    frame["_text"] = frame["text_cleaned"].fillna(frame["text"]).astype(str)
    per_class = SAMPLE // 5
    parts = [
        frame[frame["label"] == label].sample(n=per_class, random_state=SEED)
        for label in range(5)
    ]
    frame = (
        pd.concat(parts)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )
    print("sample", frame["label"].value_counts().sort_index().to_dict(), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    encoded = tokenizer(frame["_text"].tolist(), truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], torch.tensor(frame["label"].to_numpy(), dtype=torch.long))
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5).to(device).float()
    head_before = torch.cat([p.detach().flatten().cpu() for p in model.classifier.parameters()]).clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    logs = []
    skipped = 0
    model.train()
    iterator = iter(loader)
    for step in range(1, STEPS + 1):
        try:
            input_ids, attention_mask, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            input_ids, attention_mask, labels = next(iterator)
        input_ids = input_ids.to(device); attention_mask = attention_mask.to(device); labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = loss_fn(logits, labels)
        loss.backward()
        grad_norm = math.sqrt(sum(float(p.grad.detach().pow(2).sum().cpu()) for p in model.parameters() if p.grad is not None))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 20 == 0 or step == 1:
            logs.append({"step": step, "loss": float(loss.detach().cpu()), "grad_norm": grad_norm})
            print(f"step {step} loss {float(loss.detach().cpu()):.6f} grad_norm {grad_norm:.6f}", flush=True)
    model.eval()
    pred_parts = []
    eval_loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    with torch.no_grad():
        for input_ids, attention_mask, _ in eval_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            pred_parts.append(logits.argmax(1).cpu().numpy())
    pred = np.concatenate(pred_parts)
    labels = frame["label"].to_numpy()
    head_after = torch.cat([p.detach().flatten().cpu() for p in model.classifier.parameters()]).clone()
    result = {
        "model": MODEL_NAME,
        "sample": SAMPLE,
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "amp": False,
        "class_weights": None,
        "loss_first": logs[0]["loss"],
        "loss_last": logs[-1]["loss"],
        "grad_norm_first": logs[0]["grad_norm"],
        "grad_norm_last": logs[-1]["grad_norm"],
        "head_delta_norm": float((head_after - head_before).norm()),
        "train_accuracy": float(accuracy_score(labels, pred)),
        "train_macro_f1": float(f1_score(labels, pred, average="macro")),
        "prediction_counts": {str(i): int((pred == i).sum()) for i in range(5)},
        "true_counts": {str(i): int((labels == i).sum()) for i in range(5)},
        "logs": logs,
    }
    torch.cuda.empty_cache()
    (OUTPUT_DIR / "diagnostic.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(result, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
