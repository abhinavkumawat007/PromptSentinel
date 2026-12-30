import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "train_distilbert_v6_colab.ipynb"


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
        """# PromptSentinel v6 — Train TF-IDF & `distilbert-base-multilingual-cased` (Colab)

Trains **v6** of PromptSentinel on the finalised, leak-checked `train_v6.csv` (`8,574` rows, exact 50/50) and selects best epoch + thresholds using `val_v6.csv` (`2,664` rows) **only**.

**No test files are uploaded or evaluated in this notebook.** All v4 and v5 models remain untouched.

### Before you run
1. Click **Runtime → Change runtime type → T4 GPU → Save**.
2. Run cells from top to bottom."""
    ),
    code(
        """# 1. Install pinned versions matching local .venv and verify GPU
!pip install -q "transformers==5.24.1" "accelerate>=0.34.0" "safetensors==0.8.0" "joblib==1.6.0" pandas
!pip install -q "scikit-learn==1.10.0" || echo "NOTE: scikit-learn==1.10.0 unavailable; keeping Colab version (logged below)."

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
        """## Step 2 — Upload `train_v6.csv` and `val_v6.csv`
Upload from `data/v6/`:
1. `train_v6.csv` (`text,label,source`)
2. `val_v6.csv` (`text,label,source`)

**Do NOT upload any test files.**"""
    ),
    code(
        """from pathlib import Path
from google.colab import files

uploaded = files.upload()
print("Uploaded:", list(uploaded.keys()))
for req in ("train_v6.csv", "val_v6.csv"):
    if not Path(req).exists():
        raise FileNotFoundError(f"Missing {req}")
print("Both v6 files uploaded!")"""
    ),
    md(
        """## Step 3 — Load data & verify counts"""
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

train_df = pd.read_csv("train_v6.csv")
val_df = pd.read_csv("val_v6.csv")
for d in (train_df, val_df):
    d["text"] = d["text"].fillna("").astype(str)
    d["label"] = d["label"].astype(int)
    d["source"] = d["source"].fillna("unknown").astype(str)

print(f"train_v6: {len(train_df)} rows | labels={train_df['label'].value_counts().sort_index().to_dict()}")
print(f"val_v6:   {len(val_df)} rows | labels={val_df['label'].value_counts().sort_index().to_dict()}")
print("\\nTop train_v6 sources:\\n", train_df["source"].value_counts().head(10).to_string())
print("\\nTop val_v6 sources:\\n", val_df["source"].value_counts().head(10).to_string())"""
    ),
    md(
        """## Step 4 — Metric & validation threshold helpers"""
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
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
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
        """## Step 5 — Train TF-IDF + Logistic Regression (v6)
Trains on `train_v6.csv` only and picks its threshold on `val_v6.csv` only."""
    ),
    code(
        """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")),
])
tfidf_model.fit(train_df["text"], train_df["label"])

val_y = val_df["label"].to_numpy()
val_probs_tfidf = tfidf_model.predict_proba(val_df["text"])[:, 1]
tfidf_thr, tfidf_val_m = pick_threshold_on_val(val_y, val_probs_tfidf)
print(f"TF-IDF v6 threshold (val only): {tfidf_thr:.2f}")
print("  Overall val_v6:", tfidf_val_m)
for src in ("craftloop", "ai-generated-hinglish", "ai-generated-normal-v5", "shieldlm:alespalla/chatbot-instruction-prompts"):
    mask = (val_df["source"] == src).to_numpy()
    if mask.sum() > 0:
        print(f"  {src}: {compute_metrics(val_y[mask], (val_probs_tfidf[mask] >= tfidf_thr).astype(int))}")

joblib.dump(
    {
        "pipeline": tfidf_model,
        "threshold": tfidf_thr,
        "val_metrics": tfidf_val_m,
        "library_versions": VERSIONS,
    },
    "tfidf_logreg_v6.joblib",
)
print("Saved tfidf_logreg_v6.joblib")"""
    ),
    md(
        """## Step 6 — Fine-tune `distilbert-base-multilingual-cased` (v6)
Trains on `train_v6.csv` for up to 4 epochs. Evaluates on `val_v6.csv` after every epoch and keeps the best epoch by validation F1."""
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

train_ds = PromptDataset(train_df["text"], train_df["label"])
val_ds = PromptDataset(val_df["text"], val_df["label"])

def hf_compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics(labels, preds)
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "fpr": m["fpr"]}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir="./distilbert_v6_checkpoints",
    num_train_epochs=4,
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
    logging_steps=50,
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
        """## Step 7 — Pick DistilBERT v6 threshold on validation only & save artifacts
No test evaluation is run here."""
    ),
    code(
        """import scipy.special, shutil

val_logits = trainer.predict(val_ds).predictions
val_probs_db = scipy.special.softmax(val_logits, axis=-1)[:, 1]

db_thr, db_val_m = pick_threshold_on_val(val_y, val_probs_db)
print(f"DistilBERT v6 threshold (val only): {db_thr:.2f}")
print("  Overall val_v6:", db_val_m)
for src in ("craftloop", "ai-generated-hinglish", "ai-generated-normal-v5", "shieldlm:alespalla/chatbot-instruction-prompts"):
    mask = (val_df["source"] == src).to_numpy()
    if mask.sum() > 0:
        print(f"  {src}: {compute_metrics(val_y[mask], (val_probs_db[mask] >= db_thr).astype(int))}")

results_v6 = {
    "version": "v6",
    "model_name": MODEL_NAME,
    "seed": SEED,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "library_versions": VERSIONS,
    "train_rows": int(len(train_df)),
    "val_rows": int(len(val_df)),
    "tfidf_threshold": tfidf_thr,
    "distilbert_threshold": db_thr,
    "tfidf_val_metrics": tfidf_val_m,
    "distilbert_val_metrics": db_val_m,
    "note": "No test evaluation run in this notebook. Thresholds selected on val_v6.csv only.",
}
with open("results_v6_val.json", "w", encoding="utf-8") as f:
    json.dump(results_v6, f, indent=2)

save_dir = Path("distilbert_promptsentinel_v6")
trainer.save_model(str(save_dir))
tokenizer.save_pretrained(str(save_dir))
shutil.make_archive("distilbert_promptsentinel_v6", "zip", root_dir=str(save_dir))

print("Saved: results_v6_val.json, tfidf_logreg_v6.joblib, distilbert_promptsentinel_v6.zip")
print("Do NOT overwrite v4 or v5 models when downloading!")"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "train_distilbert_v6_colab.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH} ({len(cells)} cells)")
