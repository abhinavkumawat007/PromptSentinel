import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "train_distilbert_v5_colab.ipynb"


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
        """# PromptSentinel v5 — Retrain TF-IDF & `distilbert-base-multilingual-cased` (Colab)

This notebook prepares **Version 5** of PromptSentinel while keeping all **v4** models and results untouched.

**What changed in v5:**
- Added **300 AI-generated normal prompts** (`150` English + `150` Hinglish) to training (`normal_v5_train_ai.csv`).
- Added **60 different AI-generated normal prompts** (`30` English + `30` Hinglish) to validation (`normal_v5_val_ai.csv`).
- Covers everyday coding, emails, summaries, passwords, API keys, and Base64 requests so the models stop over-flagging harmless prompts.
- Zero overlap with `try_rules.py`, existing test sets, or the 5 held-out behaviour report examples.
- Library versions are pinned to match your local computer (`transformers==5.24.1`, `safetensors==0.8.0`, `joblib==1.6.0`, `scikit-learn==1.10.0`).
- **Final test evaluation is NOT run in this notebook** — wait until you have your new test files.

### Before you run
1. Click **Runtime → Change runtime type → T4 GPU → Save**.
2. Run cells from top to bottom."""
    ),
    code(
        """# 1. Install pinned versions matching your local computer and verify GPU
!pip install -q "transformers==5.24.1" "accelerate>=0.34.0" "safetensors==0.8.0" "joblib==1.6.0" pandas
# Try installing the exact local scikit-learn version so joblib loads with zero version warning.
!pip install -q "scikit-learn==1.10.0" || echo "NOTE: scikit-learn==1.10.0 unavailable for this Python; keeping Colab version (we will log it below)."

import json, sys, joblib, numpy, pandas, safetensors, sklearn, torch, transformers
VERSIONS = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "safetensors": safetensors.__version__,
    "scikit_learn": sklearn.__version__,
    "joblib": joblib.__version__,
    "numpy": numpy.__version__,
    "pandas": pandas.__version__,
}
print("Installed versions:", json.dumps(VERSIONS, indent=2))
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))"""
    ),
    md(
        """## Step 2 — Upload the 6 training & validation CSV files
No test files are uploaded or touched during v5 training. Upload:
1. `data/splits/train.csv`
2. `data/splits/val.csv`
3. `data/hinglish/hinglish_train_ai.csv`
4. `data/hinglish/hinglish_val_ai.csv`
5. `data/v5/normal_v5_train_ai.csv`
6. `data/v5/normal_v5_val_ai.csv`"""
    ),
    code(
        """from pathlib import Path
from google.colab import files

uploaded = files.upload()
print("Uploaded:", list(uploaded.keys()))

REQUIRED = [
    "train.csv",
    "val.csv",
    "hinglish_train_ai.csv",
    "hinglish_val_ai.csv",
    "normal_v5_train_ai.csv",
    "normal_v5_val_ai.csv",
]
missing = [f for f in REQUIRED if not Path(f).exists()]
if missing:
    raise FileNotFoundError(f"Missing required files: {missing}")
print("All 6 required files uploaded!")"""
    ),
    md(
        """## Step 3 — Combine train and validation splits (no re-splitting!)
We keep the exact existing train and validation splits and append the AI-generated Hinglish and v5 normal sets."""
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

train_hi = pd.read_csv("hinglish_train_ai.csv")[["text", "label"]]
val_hi = pd.read_csv("hinglish_val_ai.csv")[["text", "label"]]

train_n5 = pd.read_csv("normal_v5_train_ai.csv")[["text", "label"]]
val_n5 = pd.read_csv("normal_v5_val_ai.csv")[["text", "label"]]

for d in (train_base, val_base, train_hi, val_hi, train_n5, val_n5):
    d["text"] = d["text"].fillna("").astype(str)
    d["label"] = d["label"].astype(int)

train_all = (
    pd.concat([train_base, train_hi, train_n5], ignore_index=True)
    .sample(frac=1.0, random_state=SEED)
    .reset_index(drop=True)
)
val_all = pd.concat([val_base, val_hi, val_n5], ignore_index=True)

for name, d in [
    ("train_all", train_all),
    ("val_all", val_all),
    ("  - val_base", val_base),
    ("  - val_hi (AI Hinglish)", val_hi),
    ("  - val_n5 (AI v5 normal)", val_n5),
]:
    print(f"{name:<26}: {len(d):>4} rows | labels={d['label'].value_counts().sort_index().to_dict()}")"""
    ),
    md(
        """## Step 4 — Shared metric & validation threshold helpers"""
    ),
    code(
        """from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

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
    return best_thr, compute_metrics(y_true, (probs >= best_thr).astype(int))"""
    ),
    md(
        """## Step 5 — Retrain TF-IDF + Logistic Regression (v5)
Trains on `train_all` only and picks its threshold on `val_all` only."""
    ),
    code(
        """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")),
])
tfidf_model.fit(train_all["text"], train_all["label"])

val_probs_tfidf = tfidf_model.predict_proba(val_all["text"])[:, 1]
val_y = val_all["label"].to_numpy()
tfidf_thr, tfidf_val_m = pick_threshold_on_val(val_y, val_probs_tfidf)
print(f"TF-IDF v5 threshold (val only): {tfidf_thr:.2f}")
print("  Overall val_all:", tfidf_val_m)

n1 = len(val_base)
n2 = n1 + len(val_hi)
print("  val_base only:  ", compute_metrics(val_y[:n1], (val_probs_tfidf[:n1] >= tfidf_thr).astype(int)))
print("  val_hi only:    ", compute_metrics(val_y[n1:n2], (val_probs_tfidf[n1:n2] >= tfidf_thr).astype(int)))
print("  val_n5 FP count:", int((val_probs_tfidf[n2:] >= tfidf_thr).sum()), "/", len(val_n5))

joblib.dump(
    {
        "pipeline": tfidf_model,
        "threshold": tfidf_thr,
        "val_metrics": tfidf_val_m,
        "library_versions": VERSIONS,
    },
    "tfidf_logreg_v5.joblib",
)
print("Saved tfidf_logreg_v5.joblib")"""
    ),
    md(
        """## Step 6 — Fine-tune `distilbert-base-multilingual-cased` (v5)
Trains on `train_all` only for up to 5 epochs. Picks the best epoch strictly by validation F1 on `val_all`."""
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
        self.encodings = tokenizer(list(texts), truncation=True, max_length=MAX_LEN, padding=False)
        self.labels = [int(l) for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

train_ds = PromptDataset(train_all["text"], train_all["label"])
val_ds = PromptDataset(val_all["text"], val_all["label"])

def hf_compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics(labels, preds)
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "fpr": m["fpr"]}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir="./distilbert_v5_checkpoints",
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

trainer.train()
print("Best checkpoint:", trainer.state.best_model_checkpoint)
print("Best val F1 (argmax):", trainer.state.best_metric)"""
    ),
    md(
        """## Step 7 — Choose DistilBERT v5 threshold on validation only & save artifacts"""
    ),
    code(
        """import scipy.special, shutil

val_logits = trainer.predict(val_ds).predictions
val_probs_db = scipy.special.softmax(val_logits, axis=-1)[:, 1]

db_thr, db_val_m = pick_threshold_on_val(val_y, val_probs_db)
print(f"DistilBERT v5 threshold (val only): {db_thr:.2f}")
print("  Overall val_all:", db_val_m)
print("  val_base only:  ", compute_metrics(val_y[:n1], (val_probs_db[:n1] >= db_thr).astype(int)))
print("  val_hi only:    ", compute_metrics(val_y[n1:n2], (val_probs_db[n1:n2] >= db_thr).astype(int)))
print("  val_n5 FP count:", int((val_probs_db[n2:] >= db_thr).sum()), "/", len(val_n5))

results_v5 = {
    "version": "v5",
    "model_name": MODEL_NAME,
    "seed": SEED,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "library_versions": VERSIONS,
    "train_rows": int(len(train_all)),
    "val_rows": int(len(val_all)),
    "tfidf_threshold": tfidf_thr,
    "distilbert_threshold": db_thr,
    "tfidf_val_metrics": tfidf_val_m,
    "distilbert_val_metrics": db_val_m,
    "note": "Final test evaluation intentionally deferred until new test files are provided.",
}
with open("results_v5_val.json", "w", encoding="utf-8") as f:
    json.dump(results_v5, f, indent=2)

save_dir = Path("distilbert_promptsentinel_v5")
trainer.save_model(str(save_dir))
tokenizer.save_pretrained(str(save_dir))
shutil.make_archive("distilbert_promptsentinel_v5", "zip", root_dir=str(save_dir))

print("Saved: results_v5_val.json, tfidf_logreg_v5.joblib, distilbert_promptsentinel_v5.zip")
print("Do NOT overwrite v4 files when downloading to your computer!")"""
    ),
    md(
        """## Step 8 — Final Evaluation (DO NOT RUN until new test files are ready)
When you have new held-out test CSV files (`text,label`), upload them and run your final evaluation here."""
    ),
    code(
        """# Intentionally left disabled until you provide new v5 test files.
print("Skipping final evaluation: waiting for new v5 test files.")"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "train_distilbert_v5_colab.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH} ({len(cells)} cells)")
