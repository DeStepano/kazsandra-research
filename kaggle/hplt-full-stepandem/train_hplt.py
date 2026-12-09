#!/usr/bin/env python3
"""Train an XLM-R-base variant on KazSAnDRA score classification.

Variant is selected by the constants below.  Each kernel copy changes only the
VARIANT / TEXT_COL / DOMAIN_PREFIX block.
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
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Variant configuration
# ---------------------------------------------------------------------------
VARIANT = "hplt_kk"
TEXT_COL = "text_cleaned"
DOMAIN_PREFIX = False

MODEL_NAME = "HPLT/hplt_bert_base_kk"
MAX_LEN = 128
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
EPOCHS = 5
LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 42
NUM_CLASSES = 5
CLASS_WEIGHT_MODE = "inverse"
PILOT = False
TRAIN_SAMPLES = 4096
VALID_SAMPLES = 1024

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
        text = frame[TEXT_COL].fillna(frame["text"]).astype(str)
        if DOMAIN_PREFIX:
            domain = frame["domain"].fillna("unknown").astype(str).str.lower()
            text = domain.map(lambda value: f"[{value.upper()}] ") + text
        frame["_text"] = text
        frames[split] = frame
        print(split, frame.shape, frame["label"].value_counts().sort_index().to_dict(), flush=True)
    return frames


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("class missing from train")
    if CLASS_WEIGHT_MODE == "sqrt":
        weights = 1.0 / np.sqrt(counts)
    elif CLASS_WEIGHT_MODE == "effective":
        beta = 0.999
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    elif CLASS_WEIGHT_MODE == "inverse":
        weights = 1.0 / counts
    elif CLASS_WEIGHT_MODE == "none":
        weights = np.ones_like(counts)
    else:
        raise ValueError(CLASS_WEIGHT_MODE)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def tokenize(tokenizer, texts, max_len: int):
    return tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )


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
        "prediction_counts": [int(x) for x in np.bincount(pred, minlength=NUM_CLASSES)],
        "confusion": confusion_matrix(labels, pred, labels=list(range(NUM_CLASSES))).tolist(),
    }


def patch_masked_softmax(encoder) -> None:
    """Replace HPLT's private softmax_backward_data call.

    The remote HPLT code imports an old Transformers internal whose signature
    no longer matches the current environment.  The replacement is the
    standard softmax gradient, which is the same operation.
    """
    import sys

    module = sys.modules.get(encoder.__class__.__module__)
    if module is None:
        raise RuntimeError("HPLT dynamic module is not loaded")
    masked_softmax = getattr(module, "MaskedSoftmax", None)
    if masked_softmax is None:
        raise RuntimeError("HPLT MaskedSoftmax class not found")

    def backward(ctx, grad_output):
        output, = ctx.saved_tensors
        grad = output * (
            grad_output - (grad_output * output).sum(dim=ctx.dim, keepdim=True)
        )
        return grad, None, None

    masked_softmax.backward = staticmethod(backward)
    print("patched HPLT MaskedSoftmax.backward", flush=True)


class HpltClassifier(nn.Module):
    def __init__(self, encoder, hidden_size: int):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, NUM_CLASSES)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(pooled))
        loss = None if labels is None else nn.functional.cross_entropy(logits, labels)
        return type("Output", (), {"logits": logits, "loss": loss})()


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: GPU is required", flush=True)
        sys.exit(2)
    set_seed(SEED)
    device = torch.device("cuda")
    print("device:", device, "gpu:", torch.cuda.get_device_name(0), flush=True)
    print("variant:", VARIANT, "text_col:", TEXT_COL, "domain_prefix:", DOMAIN_PREFIX, flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = load_splits()
    if PILOT:
        frames["train"] = (
            frames["train"].sample(n=TRAIN_SAMPLES, random_state=SEED).reset_index(drop=True)
        )
        frames["valid"] = (
            frames["valid"].sample(n=VALID_SAMPLES, random_state=SEED).reset_index(drop=True)
        )
        print(
            "pilot subset:",
            len(frames["train"]),
            len(frames["valid"]),
            flush=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    encoded = {split: tokenize(tokenizer, frames[split]["_text"], MAX_LEN) for split in frames}
    loaders = {}
    for split, encoded_split in encoded.items():
        dataset = TensorDataset(
            encoded_split["input_ids"],
            encoded_split["attention_mask"],
            torch.tensor(frames[split]["label"].to_numpy(), dtype=torch.long),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE if split == "train" else EVAL_BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=2,
            pin_memory=True,
        )

    # The remote HPLT class predates the newer transformers tied-weights API.
    # Patch the dynamically loaded class before AutoModel constructs it.
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        ltgbert_cls = get_class_from_dynamic_module(
            "modeling_ltgbert.LtgbertModel", MODEL_NAME
        )
        ltgbert_cls.all_tied_weights_keys = {}
        ltgbert_cls._tied_weights_keys = []
    except Exception as exc:
        print("HPLT tied-weights patch skipped:", exc, flush=True)
    encoder = AutoModel.from_pretrained(
        MODEL_NAME, trust_remote_code=True, low_cpu_mem_usage=False
    )
    patch_masked_softmax(encoder)
    hidden_size = int(encoder.config.hidden_size)
    model = HpltClassifier(encoder, hidden_size).to(device).float()
    weights = class_weights(frames["train"]["label"].to_numpy()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=True)

    best = -1.0
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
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
        print(
            f"epoch {epoch} train_loss {total_loss / len(loaders['train']):.6f} "
            f"val_macro_f1 {score:.6f} "
            f"pred_counts {np.bincount(valid_logits.argmax(1), minlength=NUM_CLASSES).tolist()}",
            flush=True,
        )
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
        if epoch >= 1:
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "valid_macro_f1": score},
                OUTPUT_DIR / f"epoch_{epoch}_state.pt",
            )

    if (OUTPUT_DIR / "best_state.pt").exists():
        state = torch.load(OUTPUT_DIR / "best_state.pt", map_location=device)
        model.load_state_dict(state["model_state_dict"])
        print("loaded best epoch", state["epoch"], flush=True)
    test_logits, test_labels = evaluate(model, loaders["test"], device)
    test_metrics = metrics_dict(test_labels, test_logits)
    np.save(OUTPUT_DIR / "test_logits.npy", test_logits)
    np.save(OUTPUT_DIR / "test_labels.npy", test_labels)
    report = classification_report(
        test_labels,
        test_logits.argmax(1),
        labels=list(range(NUM_CLASSES)),
        digits=4,
        zero_division=0,
    )
    (OUTPUT_DIR / "test_report.txt").write_text(report, encoding="utf-8")
    summary = {
        "variant": VARIANT,
        "text_col": TEXT_COL,
        "domain_prefix": DOMAIN_PREFIX,
        "model_name": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "pilot": PILOT,
        "train_samples": int(len(frames["train"])),
        "valid_samples": int(len(frames["valid"])),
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
