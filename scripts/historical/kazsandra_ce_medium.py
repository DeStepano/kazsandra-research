import os, sys, json, zipfile, urllib.request, time, random, gc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
print("device:", device, flush=True)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
else:
    print("ERROR: GPU is not enabled.", flush=True)
    sys.exit(2)

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(OUT_DIR, exist_ok=True)
HF_CACHE = os.path.join(OUT_DIR, "hf")
os.makedirs(HF_CACHE, exist_ok=True)

DATA_DIR = "/kaggle/input/kazsandra-score-data"
FILES = {
    "train": "06_sc_train_ib/06_sc_train_ib.csv",
    "valid": "09_sc_valid/09_sc_valid.csv",
    "test": "10_sc_test/10_sc_test.csv",
}
URL_BASE = "https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/"
ZIPS = {
    "train": "06_sc_train_ib.zip",
    "valid": "09_sc_valid.zip",
    "test": "10_sc_test.zip",
}

dfs = {}
if os.path.exists(os.path.join(DATA_DIR, FILES["train"])):
    for split, fn in FILES.items():
        df = pd.read_csv(os.path.join(DATA_DIR, fn))
        df["label"] = df["label"].astype(int)
        dfs[split] = df
        print(split, df.shape, df["label"].value_counts().sort_index().to_dict(), flush=True)
else:
    DATA_DIR = os.path.join(OUT_DIR, "kazsandra_data")
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Kaggle dataset not found; downloading data from GitHub", flush=True)
    for split, fn in ZIPS.items():
        path = os.path.join(DATA_DIR, fn)
        if not os.path.exists(path):
            req = urllib.request.Request(URL_BASE + fn, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as f:
                f.write(r.read())
        with zipfile.ZipFile(path) as z:
            csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
            df = pd.read_csv(z.open(csv_name))
        df["label"] = df["label"].astype(int)
        dfs[split] = df
        print(split, df.shape, df["label"].value_counts().sort_index().to_dict(), flush=True)

train, valid, test = dfs["train"], dfs["valid"], dfs["test"]
text_col = "text_cleaned" if "text_cleaned" in train.columns else "text"
for df in (train, valid, test):
    df[text_col] = df[text_col].fillna(df["text"]).astype(str)

NUM_LABELS = 5
counts = train["label"].value_counts().sort_index()
class_weights = len(train) / (NUM_LABELS * counts.astype(float))
class_weights = class_weights / class_weights.mean()
class_weights_t = torch.tensor(class_weights.values, dtype=torch.float, device=device)
print("class weights:", class_weights.round(3).to_dict(), flush=True)

BASE_DIR = "/kaggle/input/xlm-roberta-base"
BASE_MODEL = BASE_DIR if os.path.exists(os.path.join(BASE_DIR, "config.json")) else "xlm-roberta-base"
print("base_model:", BASE_MODEL, flush=True)

MAX_LEN = 128
BATCH_SIZE = 32
LR = 2e-5

def autocast_context():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=torch.cuda.is_available())
    return torch.cuda.amp.autocast(enabled=torch.cuda.is_available())

def make_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    return torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

def tune_bias(y, logits, rounds=4, grid=np.arange(-2.0, 2.01, 0.1)):
    bias = np.zeros(logits.shape[1], dtype=np.float64)
    best = -1.0
    best_bias = bias.copy()
    for _ in range(rounds):
        for c in range(logits.shape[1]):
            base = bias[c]
            for delta in grid:
                bias[c] = base + delta
                score = f1_score(y, (logits + bias).argmax(1), average="macro", zero_division=0)
                if score > best:
                    best = score
                    best_bias = bias.copy()
            bias[c] = base
        bias = best_bias.copy()
    return bias, best

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()

def run(name, model_name, seed, use_weights=True, epochs=5, focal=False, max_len=MAX_LEN):
    print(f"=== {name} model={model_name} seed={seed} weights={use_weights} epochs={epochs} ===", flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=HF_CACHE)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        cache_dir=HF_CACHE,
    ).to(device)
    model = model.float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    if focal:
        criterion = FocalLoss(class_weights_t if use_weights else None, 2.0)
    else:
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights_t if use_weights else None)
    scaler = make_scaler()

    def encode(df):
        return tokenizer(
            df[text_col].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )

    def make_ds(enc, df):
        return TensorDataset(
            enc["input_ids"],
            enc["attention_mask"],
            torch.tensor(df["label"].values, dtype=torch.long),
        )

    enc_train = encode(train)
    enc_valid = encode(valid)
    enc_test = encode(test)
    train_dl = DataLoader(make_ds(enc_train, train), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    valid_dl = DataLoader(make_ds(enc_valid, valid), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    test_dl = DataLoader(make_ds(enc_test, test), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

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
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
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
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        val = evaluate(valid_dl)
        print(
            f"{name} epoch {epoch} train_loss {total_loss/len(train_dl):.4f} "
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

    model.load_state_dict(best["state"])
    print(f"{name} best epoch {best['epoch']} val_macro_f1 {best['macro_f1']:.4f}", flush=True)

    valid_r = evaluate(valid_dl)
    test_r = evaluate(test_dl)
    print(f"\n=== {name} valid ===", flush=True)
    print("accuracy", round(valid_r["accuracy"], 4), "macro_f1", round(valid_r["macro_f1"], 4), "weighted_f1", round(valid_r["weighted_f1"], 4), flush=True)
    print(classification_report(valid_r["y"], valid_r["pred"], digits=4, zero_division=0), flush=True)
    print(f"\n=== {name} test ===", flush=True)
    print("accuracy", round(test_r["accuracy"], 4), "macro_f1", round(test_r["macro_f1"], 4), "weighted_f1", round(test_r["weighted_f1"], 4), flush=True)
    print(classification_report(test_r["y"], test_r["pred"], digits=4, zero_division=0), flush=True)
    print("confusion_matrix", flush=True)
    print(confusion_matrix(test_r["y"], test_r["pred"]), flush=True)

    np.save(os.path.join(OUT_DIR, f"{name}_valid_logits.npy"), valid_r["logits"])
    np.save(os.path.join(OUT_DIR, f"{name}_test_logits.npy"), test_r["logits"])
    np.save(os.path.join(OUT_DIR, f"{name}_valid_labels.npy"), valid_r["y"])
    np.save(os.path.join(OUT_DIR, f"{name}_test_labels.npy"), test_r["y"])
    with open(os.path.join(OUT_DIR, f"{name}_valid_report.txt"), "w") as f:
        f.write(classification_report(valid_r["y"], valid_r["pred"], digits=4, zero_division=0))
    with open(os.path.join(OUT_DIR, f"{name}_test_report.txt"), "w") as f:
        f.write(classification_report(test_r["y"], test_r["pred"], digits=4, zero_division=0))
    with open(os.path.join(OUT_DIR, f"{name}_metrics.json"), "w") as f:
        json.dump(
            {
                "name": name,
                "model": model_name,
                "seed": seed,
                "use_weights": use_weights,
                "epochs": epochs,
                "best_epoch": best["epoch"],
                "valid": {k: valid_r[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
                "test": {k: test_r[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
            },
            f,
            indent=2,
        )

    bias, valid_tuned = tune_bias(valid_r["y"], valid_r["logits"])
    test_before = f1_score(test_r["y"], test_r["logits"].argmax(1), average="macro", zero_division=0)
    test_after = f1_score(test_r["y"], (test_r["logits"] + bias).argmax(1), average="macro", zero_division=0)
    print(f"\n=== {name} threshold-tuned test ===", flush=True)
    print("test_macro_f1_before", round(float(test_before), 4), flush=True)
    print("test_macro_f1_after", round(float(test_after), 4), flush=True)
    print("bias", np.round(bias, 3).tolist(), flush=True)
    print(classification_report(test_r["y"], (test_r["logits"] + bias).argmax(1), digits=4, zero_division=0), flush=True)
    with open(os.path.join(OUT_DIR, f"{name}_final_metrics.json"), "w") as f:
        json.dump(
            {
                "test_macro_f1_raw": float(test_before),
                "test_macro_f1_threshold_tuned": float(test_after),
                "valid_macro_f1_tuned": float(valid_tuned),
                "bias": np.round(bias, 3).tolist(),
            },
            f,
            indent=2,
        )

    del model, optimizer, scaler, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

run("mdeberta_base_ce", "microsoft/mdeberta-v3-base", 42, use_weights=True, epochs=5, focal=False, max_len=128)
run("xlmr_192_ce", BASE_MODEL, 42, use_weights=True, epochs=5, focal=False, max_len=192)

print("DONE", flush=True)
