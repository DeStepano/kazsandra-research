#!/usr/bin/env python3
"""Smoke test for Qwen3.5-4B Kazakh classification on Kaggle T4.

This is a feasibility probe, not a benchmark run.  It loads the model in 4-bit,
adds LoRA adapters and a five-class head, and trains on a small subset to check
VRAM, forward/backward, and the installed Transformers/PEFT stack.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "issai/Qwen3.5-4B-Base-Kazakh-OptimizedTokenizer"
OUTPUT_DIR = Path("/kaggle/working") / "qwen_smoke_v2"
DATA_DIR = Path("/kaggle/working") / "kazsandra_data"
FILES = {
    "train": ("06_sc_train_ib/06_sc_train_ib.csv", "06_sc_train_ib.csv"),
    "valid": ("09_sc_valid/09_sc_valid.csv", "09_sc_valid.csv"),
}
BASE_URL = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIPS = {"train": "06_sc_train_ib.zip", "valid": "09_sc_valid.zip"}
ROWS = {"train": 140126, "valid": 17516}
MAX_LEN = 128
TRAIN_SAMPLES = 2000
VALID_SAMPLES = 500
STEPS = 120
LR = 1e-4
SEED = 42


def install_if_needed() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "bitsandbytes", "accelerate"],
        check=False,
    )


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


def load_frame(split: str) -> pd.DataFrame:
    download()
    path = DATA_DIR / FILES[split][1]
    frame = pd.read_csv(path)
    if len(frame) != ROWS[split]:
        raise ValueError(f"{split}: unexpected rows {len(frame)}")
    frame["label"] = frame["label"].astype(int)
    frame["_text"] = frame["text_cleaned"].fillna(frame["text"]).astype(str)
    return frame


def main() -> None:
    install_if_needed()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        print("ERROR: GPU required", flush=True)
        sys.exit(2)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = load_frame("train").sample(n=TRAIN_SAMPLES, random_state=SEED).reset_index(drop=True)
    valid = load_frame("valid").sample(n=VALID_SAMPLES, random_state=SEED).reset_index(drop=True)
    print("train/valid", train.shape, valid.shape, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def encode(frame):
        return tokenizer(
            frame["_text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )

    train_enc = encode(train)
    valid_enc = encode(valid)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    try:
        model.enable_input_require_grads()
    except Exception:
        pass

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    head = nn.Linear(model.config.hidden_size, 5).to(device)
    model.print_trainable_parameters()
    print("vram after load GB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(head.parameters()),
        lr=LR,
    )
    loss_fn = nn.CrossEntropyLoss()

    def batch_at(index: int):
        return (
            train_enc["input_ids"][index].unsqueeze(0).to(device),
            train_enc["attention_mask"][index].unsqueeze(0).to(device),
            torch.tensor([train["label"].iloc[index]], dtype=torch.long, device=device),
        )

    model.train()
    losses = []
    for step in range(STEPS):
        input_ids, attention_mask, labels = batch_at(step % len(train))
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]
        last = attention_mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=device), last].float()
        logits = head(pooled)
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad] + list(head.parameters()),
            1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step + 1) % 20 == 0:
            print("step", step + 1, "loss", round(np.mean(losses[-20:]), 6), flush=True)

    model.eval()
    predictions, truths = [], []
    with torch.no_grad():
        for start in range(0, len(valid), 4):
            end = min(start + 4, len(valid))
            input_ids = valid_enc["input_ids"][start:end].to(device)
            attention_mask = valid_enc["attention_mask"][start:end].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[-1]
            last = attention_mask.sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=device), last].float()
            logits = head(pooled)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truths.extend(valid["label"].tolist())

    result = {
        "model": MODEL_NAME,
        "train_samples": TRAIN_SAMPLES,
        "valid_samples": VALID_SAMPLES,
        "steps": STEPS,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad) + sum(p.numel() for p in head.parameters())),
        "valid_accuracy": float(accuracy_score(truths, predictions)),
        "valid_macro_f1": float(f1_score(truths, predictions, average="macro")),
        "vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 2),
    }
    (OUTPUT_DIR / "qwen_smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(result), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
