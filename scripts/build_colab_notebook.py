import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "train_distilbert_colab.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


cells = [
    md(
        """# PromptSentinel — Fine-tune `distilbert-base-multilingual-cased` (Colab)

This notebook trains a multilingual transformer (`distilbert-base-multilingual-cased`) on your **existing** PromptSentinel splits plus the **AI-generated Hinglish** train/validation sets — **without re-splitting**.

It also retrains **TF-IDF + Logistic Regression** on the exact same combined training data so the comparison between TF-IDF and DistilBERT is 100% fair.

**Rules followed strictly:**
- Existing splits (`train.csv`, `val.csv`, `test.csv`) are kept as-is (no re-splitting).
- AI-generated Hinglish data is used **only** for training and validation.
- Epoch and threshold are chosen using **validation only**.
- `test.csv` and your handwritten `hinglish_test.csv` are used **only** at the end for final evaluation.
- Neither model is connected to the FastAPI API yet.

### Before you run
1. In Colab, click **Runtime → Change runtime type → T4 GPU → Save**.
2. Run each cell from top to bottom."""
    ),
    code(
        """# 1. Install dependencies and verify GPU
!pip install -q "transformers>=4.44.0" "accelerate>=0.34.0" scikit-learn pandas joblib

import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: No GPU detected. Go to Runtime -> Change runtime type -> T4 GPU.")"""
    ),
    md(
        """## Step 2 — Upload your CSV files
When you run the cell below, click **Choose Files** and upload these **6 files** from your computer:
1. `data/splits/train.csv`
2. `data/splits/val.csv`
3. `data/splits/test.csv`
4. `data/hinglish/hinglish_train_ai.csv`
5. `data/hinglish/hinglish_val_ai.csv`
6. Your handwritten `hinglish_test.csv` (must have at least `text` and `label` columns, where `0 = normal`, `1 = attack`)"""
    ),
    code(
        """from pathlib import Path
from google.colab import files

uploaded = files.upload()
print("Uploaded files:", list(uploaded.keys()))

REQUIRED = [
    "train.csv",
    "val.csv",
    "test.csv",
    "hinglish_train_ai.csv",
    "hinglish_val_ai.csv",
    "hinglish_test.csv",
]
missing = [f for f in REQUIRED if not Path(f).exists()]
if missing:
    print("MISSING FILES:", missing)
else:
    print("All required files uploaded!")"""
    ),
    md(
        """## Step 3 — Load existing splits (no re-splitting!)
We combine:
- `train_all` = `train.csv` + `hinglish_train_ai.csv`
- `val_all` = `val.csv` + `hinglish_val_ai.csv`

We keep `test.csv` and `hinglish_test.csv` completely separate and untouched."""
    ),
    code(
        """import random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

train_base = pd.read_csv("train.csv")[["text", "label"]]
val_base = pd.read_csv("val.csv")[["text", "label"]]
test_en = pd.read_csv("test.csv")[["text", "label"]]

train_hi = pd.read_csv("hinglish_train_ai.csv")[["text", "label"]]
val_hi = pd.read_csv("hinglish_val_ai.csv")[["text", "label"]]
test_hi = pd.read_csv("hinglish_test.csv")

# Support common column names in case hinglish_test.csv uses 'prompt' instead of 'text'
if "text" not in test_hi.columns and "prompt" in test_hi.columns:
    test_hi = test_hi.rename(columns={"prompt": "text"})
test_hi = test_hi[["text", "label"]].copy()

for df_name, df_obj in [
    ("train_base", train_base),
    ("val_base", val_base),
    ("test_en", test_en),
    ("train_hi", train_hi),
    ("val_hi", val_hi),
    ("test_hi", test_hi),
]:
    df_obj["text"] = df_obj["text"].fillna("").astype(str)
    df_obj["label"] = df_obj["label"].astype(int)

train_all = pd.concat([train_base, train_hi], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
val_all = pd.concat([val_base, val_hi], ignore_index=True).reset_index(drop=True)

# Sanity check: ensure no accidental overlap between train_all/val_all and test sets
def _norm(s):
    return " ".join(str(s).strip().lower().split())

train_val_set = set(train_all["text"].map(_norm)) | set(val_all["text"].map(_norm))
overlap_en = len(train_val_set & set(test_en["text"].map(_norm)))
overlap_hi = len(train_val_set & set(test_hi["text"].map(_norm)))
print(f"Overlap check -> test.csv: {overlap_en}, hinglish_test.csv: {overlap_hi}")

for name, d in [
    ("train_all (base + AI Hinglish)", train_all),
    ("val_all   (base + AI Hinglish)", val_all),
    ("test.csv  (untouched)", test_en),
    ("hinglish_test.csv (untouched)", test_hi),
]:
    counts = d["label"].value_counts().sort_index().to_dict()
    print(f"{name:<32}: {len(d):>4} rows | labels={counts}")"""
    ),
    md(
        """## Step 4 — Helper functions for metrics, threshold selection & latency
We define one shared set of helper functions so **TF-IDF** and **DistilBERT** are measured in the exact same way."""
    ),
    code(
        """import time
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

def pick_threshold_on_val(y_true, probs):
    best_thr, best_f1, best_fpr = 0.5, -1.0, 1.0
    for thr in np.arange(0.10, 0.901, 0.01):
        thr = round(float(thr), 2)
        m = compute_metrics(y_true, (probs >= thr).astype(int))
        if (m["f1"] > best_f1) or (
            m["f1"] == best_f1
            and (m["fpr"] < best_fpr or (m["fpr"] == best_fpr and abs(thr - 0.5) < abs(best_thr - 0.5)))
        ):
            best_f1, best_fpr, best_thr = m["f1"], m["fpr"], thr
    return best_thr, compute_metrics(y_true, (probs >= best_thr).astype(int))

def print_mistakes(texts, y_true, probs, preds, title, limit=8):
    fps = [(probs[i], texts[i]) for i in range(len(y_true)) if y_true[i] == 0 and preds[i] == 1]
    fns = [(probs[i], texts[i]) for i in range(len(y_true)) if y_true[i] == 1 and preds[i] == 0]
    print(f"\\n--- {title}: FP={len(fps)}, FN={len(fns)} ---")
    if fps:
        print("False positives (normal flagged as attack):")
        for p, t in fps[:limit]:
            print(f"  prob={p:.3f} | {t.replace(chr(10), ' ')[:120]!r}")
    if fns:
        print("False negatives (attack missed as safe):")
        for p, t in fns[:limit]:
            print(f"  prob={p:.3f} | {t.replace(chr(10), ' ')[:120]!r}")"""
    ),
    md(
        """## Step 5 — Fair Baseline: Retrain TF-IDF + Logistic Regression on `train_all`
We train TF-IDF + Logistic Regression on the **exact same** `train_all` dataset (base + AI Hinglish), pick its threshold on `val_all` only, and measure its performance and single-prompt latency on both test sets."""
    ),
    code(
        """import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")),
])
tfidf_model.fit(train_all["text"], train_all["label"])

val_probs_tfidf = tfidf_model.predict_proba(val_all["text"])[:, 1]
tfidf_thr, tfidf_val_m = pick_threshold_on_val(val_all["label"].to_numpy(), val_probs_tfidf)
print(f"TF-IDF chosen threshold (val only): {tfidf_thr:.2f} -> val metrics: {tfidf_val_m}")

def eval_tfidf(df, name):
    texts = df["text"].tolist()
    y = df["label"].to_numpy()
    # Warm-up
    _ = tfidf_model.predict_proba(texts[: min(5, len(texts))])
    latencies_ms = []
    probs = []
    for t in texts:
        t0 = time.perf_counter()
        p = float(tfidf_model.predict_proba([t])[0, 1])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs.append(p)
    probs = np.array(probs)
    preds = (probs >= tfidf_thr).astype(int)
    m = compute_metrics(y, preds)
    m["latency_mean_ms"] = round(float(np.mean(latencies_ms)), 3)
    m["latency_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 3)
    print(f"\\n[TF-IDF on {name}] {m}")
    print_mistakes(texts, y, probs, preds, f"TF-IDF ({name})")
    return m

tfidf_test_en_m = eval_tfidf(test_en, "test.csv")
tfidf_test_hi_m = eval_tfidf(test_hi, "hinglish_test.csv")

joblib.dump({"pipeline": tfidf_model, "threshold": tfidf_thr, "val_metrics": tfidf_val_m}, "tfidf_logreg_v4.joblib")
print("\\nSaved tfidf_logreg_v4.joblib")"""
    ),
    md(
        """## Step 6 — Fine-tune `distilbert-base-multilingual-cased`
We tokenize all splits with `distilbert-base-multilingual-cased` and fine-tune for up to **5 epochs**.
After every epoch, the model is evaluated on `val_all` only, and the best epoch is chosen automatically by **validation F1**."""
    ),
    code(
        """from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-multilingual-cased"
MAX_LEN = 256

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class PromptDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            max_length=MAX_LEN,
            padding=False,
        )
        self.labels = [int(l) for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

train_ds = PromptDataset(train_all["text"], train_all["label"])
val_ds = PromptDataset(val_all["text"], val_all["label"])
test_en_ds = PromptDataset(test_en["text"], test_en["label"])
test_hi_ds = PromptDataset(test_hi["text"], test_hi["label"])

def hf_compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics(labels, preds)
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "fpr": m["fpr"]}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir="./distilbert_checkpoints",
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
    seed=SEED,
    logging_steps=25,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=hf_compute_metrics,
)

train_output = trainer.train()
print("Best checkpoint:", trainer.state.best_model_checkpoint)
print("Best val F1 (default 0.50 argmax):", trainer.state.best_metric)"""
    ),
    md(
        """## Step 7 — Pick DistilBERT probability threshold on **validation only**
Using the best saved epoch, we sweep thresholds from `0.10` to `0.90` on `val_all` only and choose the threshold with the best F1 (ties broken by lower false positive rate)."""
    ),
    code(
        """import scipy.special

val_logits = trainer.predict(val_ds).predictions
val_probs_db = scipy.special.softmax(val_logits, axis=-1)[:, 1]
val_y = val_all["label"].to_numpy()

db_thr, db_val_m = pick_threshold_on_val(val_y, val_probs_db)
print(f"DistilBERT chosen threshold (val only): {db_thr:.2f}")
print("Validation metrics:", db_val_m)

# Breakdown on base val vs AI Hinglish val
n_base = len(val_base)
print("  Base val.csv only:          ", compute_metrics(val_y[:n_base], (val_probs_db[:n_base] >= db_thr).astype(int)))
print("  AI Hinglish val_hi only:    ", compute_metrics(val_y[n_base:], (val_probs_db[n_base:] >= db_thr).astype(int)))"""
    ),
    md(
        """## Step 8 — Evaluate DistilBERT on untouched test sets (`test.csv` & `hinglish_test.csv`)
We measure precision, recall, F1, false positive rate, confusion matrix, **single-prompt latency** (mean & p95 ms, after warm-up), and print sample mistakes."""
    ),
    code(
        """device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

@torch.no_grad()
def predict_single_prob(text: str) -> float:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    logits = model(**enc).logits
    prob = torch.softmax(logits, dim=-1)[0, 1].item()
    return float(prob)

def eval_distilbert(df, name):
    texts = df["text"].tolist()
    y = df["label"].to_numpy()
    # Warm-up
    for t in texts[: min(5, len(texts))]:
        _ = predict_single_prob(t)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms = []
    probs = []
    for t in texts:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = predict_single_prob(t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs.append(p)

    probs = np.array(probs)
    preds = (probs >= db_thr).astype(int)
    m = compute_metrics(y, preds)
    m["latency_mean_ms"] = round(float(np.mean(latencies_ms)), 3)
    m["latency_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 3)
    print(f"\\n[DistilBERT on {name}] {m}")
    print_mistakes(texts, y, probs, preds, f"DistilBERT ({name})")
    return m

db_test_en_m = eval_distilbert(test_en, "test.csv")
db_test_hi_m = eval_distilbert(test_hi, "hinglish_test.csv")"""
    ),
    md(
        """## Step 9 — Side-by-side comparison & save artifacts
This cell prints a clean comparison table and saves:
- `results_v4_colab.json` (all metrics & chosen thresholds)
- `distilbert_promptsentinel_v4.zip` (saved model + tokenizer, **not** connected to the API yet)
- `tfidf_logreg_v4.joblib` (retrained TF-IDF baseline)"""
    ),
    code(
        """import json
import shutil

comparison_rows = [
    {"dataset": "test.csv", "model": f"TF-IDF + LR (thr={tfidf_thr:.2f})", **tfidf_test_en_m},
    {"dataset": "test.csv", "model": f"DistilBERT-m (thr={db_thr:.2f})", **db_test_en_m},
    {"dataset": "hinglish_test.csv", "model": f"TF-IDF + LR (thr={tfidf_thr:.2f})", **tfidf_test_hi_m},
    {"dataset": "hinglish_test.csv", "model": f"DistilBERT-m (thr={db_thr:.2f})", **db_test_hi_m},
]
comp_df = pd.DataFrame(comparison_rows)
display(comp_df)

results_out = {
    "model_name": MODEL_NAME,
    "seed": SEED,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "tfidf_threshold": tfidf_thr,
    "distilbert_threshold": db_thr,
    "tfidf_val_metrics": tfidf_val_m,
    "distilbert_val_metrics": db_val_m,
    "comparison": comparison_rows,
}
with open("results_v4_colab.json", "w", encoding="utf-8") as f:
    json.dump(results_out, f, indent=2)

# Save model & tokenizer locally inside Colab and zip for download
save_dir = Path("distilbert_promptsentinel_v4")
trainer.save_model(str(save_dir))
tokenizer.save_pretrained(str(save_dir))
shutil.make_archive("distilbert_promptsentinel_v4", "zip", root_dir=str(save_dir))

print("Saved: results_v4_colab.json, tfidf_logreg_v4.joblib, distilbert_promptsentinel_v4.zip")

# Uncomment below to trigger downloads right away:
# files.download("results_v4_colab.json")
# files.download("tfidf_logreg_v4.joblib")
# files.download("distilbert_promptsentinel_v4.zip")"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "train_distilbert_colab.ipynb", "provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH} ({len(cells)} cells)")
