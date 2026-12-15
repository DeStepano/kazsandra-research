# %% [code]
import os, sys, json, zipfile, urllib.request, time, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("ERROR: GPU is not enabled for this kernel")
    sys.exit(2)

BASE = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
FILES = {
    "train": "06_sc_train_ib/06_sc_train_ib.csv",
    "valid": "09_sc_valid/09_sc_valid.csv",
    "test": "10_sc_test/10_sc_test.csv",
}
DATA_DIR = "/kaggle/input/kazsandra-score-data"
os.makedirs(DATA_DIR, exist_ok=True)

dfs = {}
for split, fn in FILES.items():
    path = os.path.join(DATA_DIR, fn)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["label"] = df["label"].astype(int)
    dfs[split] = df
    print(split, df.shape, df["label"].value_counts().sort_index().to_dict())

train, valid, test = dfs["train"], dfs["valid"], dfs["test"]
text_col = "text_cleaned" if "text_cleaned" in train.columns else "text"
for df in (train, valid, test):
    df[text_col] = df[text_col].fillna(df["text"]).astype(str)

num_labels = 5
counts = train["label"].value_counts().sort_index()
class_weights = len(train) / (num_labels * counts.astype(float))
class_weights = class_weights / class_weights.mean()
class_weights_t = torch.tensor(class_weights.values, dtype=torch.float, device=device)
print("class counts:", counts.to_dict())
print("class weights:", class_weights.round(3).to_dict())

MODEL_DIR = "/kaggle/input/xlm-roberta-base"
model_name = MODEL_DIR if os.path.exists(os.path.join(MODEL_DIR, "config.json")) else "xlm-roberta-base"
print("model_name:", model_name)
max_len = 128
batch_size = 32
epochs = 5
lr = 2e-5

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
except Exception as e:
    print("fast tokenizer failed, fallback:", e)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
print("tokenizer loaded")

def encode(df):
    return tokenizer(
        df[text_col].tolist(),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )

t0 = time.time()
enc_train = encode(train)
enc_valid = encode(valid)
enc_test = encode(test)
print("tokenization seconds:", round(time.time() - t0, 1))

def make_ds(enc, df):
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(df["label"].values, dtype=torch.long))

train_dl = DataLoader(make_ds(enc_train, train), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
valid_dl = DataLoader(make_ds(enc_valid, valid), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
test_dl = DataLoader(make_ds(enc_test, test), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights_t)

use_amp = device.type == "cuda"
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
else:
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

def autocast_context():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)

print("amp:", use_amp, flush=True)

def evaluate(dl):
    model.eval()
    preds, ys, all_logits = [], [], []
    with torch.inference_mode(), autocast_context():
        for input_ids, attention_mask, labels in dl:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_logits.append(logits.float().cpu().numpy())
            preds.append(logits.argmax(-1).cpu().numpy())
            ys.append(labels.numpy())
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "pred": pred,
        "y": y,
        "logits": np.concatenate(all_logits),
    }

best = {"macro_f1": -1.0, "state": None, "epoch": -1}
for epoch in range(1, epochs + 1):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    for step, (input_ids, attention_mask, labels) in enumerate(train_dl, 1):
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = criterion(out.logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        if step % 100 == 0:
            elapsed = time.time() - t0
            ips = step / max(elapsed, 1e-9)
            eta = (len(train_dl) - step) / max(ips, 1e-9)
            print(
                f"epoch {epoch} step {step}/{len(train_dl)} loss {total_loss/step:.4f} "
                f"{ips:.2f} it/s eta {eta/60:.0f}m",
                flush=True,
            )
    val = evaluate(valid_dl)
    print(
        f"epoch {epoch} train_loss {total_loss/len(train_dl):.4f} "
        f"val_acc {val['accuracy']:.4f} val_macro_f1 {val['macro_f1']:.4f} "
        f"val_weighted_f1 {val['weighted_f1']:.4f} time {time.time()-t0:.0f}s",
        flush=True,
    )
    if val["macro_f1"] > best["macro_f1"]:
        best = {
            "macro_f1": val["macro_f1"],
            "epoch": epoch,
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }

if best["state"] is not None:
    model.load_state_dict(best["state"])
    print("best epoch:", best["epoch"], "best val macro_f1:", best["macro_f1"])
    torch.save(best["state"], "/kaggle/working/best_state.pt")

for split, dl, df in [("valid", valid_dl, valid), ("test", test_dl, test)]:
    r = evaluate(dl)
    print(f"\n=== {split} ===")
    print("accuracy", round(r["accuracy"], 4))
    print("macro_f1", round(r["macro_f1"], 4))
    print("weighted_f1", round(r["weighted_f1"], 4))
    print(classification_report(r["y"], r["pred"], digits=4, zero_division=0))
    print("confusion_matrix")
    print(confusion_matrix(r["y"], r["pred"]))
    np.save(f"/kaggle/working/{split}_logits.npy", r["logits"])
    np.save(f"/kaggle/working/{split}_labels.npy", r["y"])
    with open(f"/kaggle/working/{split}_report.txt", "w") as f:
        f.write(classification_report(r["y"], r["pred"], digits=4, zero_division=0))
    with open(f"/kaggle/working/{split}_metrics.json", "w") as f:
        json.dump({"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "weighted_f1": r["weighted_f1"]}, f, indent=2)

print("DONE")
