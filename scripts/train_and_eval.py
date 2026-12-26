import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rules import scan_prompt  # noqa: E402

RANDOM_SEED = 42
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_PATH = ROOT / "models" / "tfidf_logreg_v3.joblib"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def regex_predict(texts: list[str]) -> np.ndarray:
    """Predict 1 if regex scan_prompt flags suspicious or blocked, else 0."""
    preds = []
    for text in texts:
        result = scan_prompt(text)
        preds.append(1 if result["verdict"] != "safe" else 0)
    return np.array(preds, dtype=int)


def format_confusion_matrix(m: dict[str, object]) -> str:
    return (
        f"TN={m['tn']}  FP={m['fp']}\n"
        f"FN={m['fn']}  TP={m['tp']}"
    )


def main() -> None:
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")

    print(f"Loaded splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # 1. Train TF-IDF + Logistic Regression on TRAIN ONLY.
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=15000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(train_df["text"].astype(str), train_df["label"].astype(int))
    print("Trained TF-IDF + Logistic Regression on train split only.")

    # 2. Choose probability threshold on VALIDATION ONLY.
    val_probs = pipeline.predict_proba(val_df["text"].astype(str))[:, 1]
    val_y = val_df["label"].astype(int).to_numpy()

    best_threshold = 0.5
    best_f1 = -1.0
    best_fpr = 1.0
    for thr in np.arange(0.10, 0.901, 0.01):
        thr = round(float(thr), 2)
        preds = (val_probs >= thr).astype(int)
        m = compute_metrics(val_y, preds)
        # Maximize F1; tie-break by lower FPR, then closer to 0.50.
        if (m["f1"] > best_f1) or (
            m["f1"] == best_f1
            and (
                m["fpr"] < best_fpr
                or (m["fpr"] == best_fpr and abs(thr - 0.5) < abs(best_threshold - 0.5))
            )
        ):
            best_f1 = m["f1"]
            best_fpr = m["fpr"]
            best_threshold = thr

    val_best_metrics = compute_metrics(val_y, (val_probs >= best_threshold).astype(int))
    print(
        f"Chosen threshold from validation only: {best_threshold:.2f} "
        f"(val F1={val_best_metrics['f1']:.4f}, precision={val_best_metrics['precision']:.4f}, "
        f"recall={val_best_metrics['recall']:.4f}, FPR={val_best_metrics['fpr']:.4f})"
    )

    # Save model artifact (NOT connected to API yet)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": best_threshold,
            "random_seed": RANDOM_SEED,
            "val_metrics": val_best_metrics,
        },
        MODEL_PATH,
    )
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)} (not connected to API).")

    # 3. Evaluate on untouched TEST SET (no tuning here!)
    test_texts = test_df["text"].astype(str).tolist()
    test_y = test_df["label"].astype(int).to_numpy()

    regex_preds = regex_predict(test_texts)
    ml_probs = pipeline.predict_proba(test_texts)[:, 1]
    ml_preds = (ml_probs >= best_threshold).astype(int)
    combined_preds = np.maximum(regex_preds, ml_preds)  # OR: attack if either flags it

    results = {
        "regex_only": compute_metrics(test_y, regex_preds),
        "ml_only": compute_metrics(test_y, ml_preds),
        "combined": compute_metrics(test_y, combined_preds),
    }

    print("\n=== TEST SET EVALUATION (untouched) ===")
    for name, m in results.items():
        print(f"\n[{name}]")
        print(
            f"  Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  "
            f"F1={m['f1']:.4f}  FPR={m['fpr']:.4f}"
        )
        print(f"  Confusion Matrix: TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")

    # Print sample mistakes for ML only and Combined
    def collect_mistakes(preds: np.ndarray) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        fps, fns = [], []
        for i, (yt, yp) in enumerate(zip(test_y, preds)):
            if yt == 0 and yp == 1:
                fps.append(
                    {
                        "text": test_texts[i].replace("\n", " ")[:140],
                        "prob": round(float(ml_probs[i]), 3),
                        "regex": int(regex_preds[i]),
                        "source": test_df.iloc[i]["source"],
                    }
                )
            elif yt == 1 and yp == 0:
                fns.append(
                    {
                        "text": test_texts[i].replace("\n", " ")[:140],
                        "prob": round(float(ml_probs[i]), 3),
                        "regex": int(regex_preds[i]),
                        "source": test_df.iloc[i]["source"],
                    }
                )
        return fps, fns

    ml_fps, ml_fns = collect_mistakes(ml_preds)
    comb_fps, comb_fns = collect_mistakes(combined_preds)

    print(f"\n=== ML-ONLY MISTAKES ON TEST (FP={len(ml_fps)}, FN={len(ml_fns)}) ===")
    print("False positives (normal flagged as attack):")
    for item in ml_fps[:10]:
        print(f"  - prob={item['prob']:.3f} regex={item['regex']} | {item['text']!r}")
    print("False negatives (attack missed as safe):")
    for item in ml_fns[:10]:
        print(f"  - prob={item['prob']:.3f} regex={item['regex']} | {item['text']!r}")

    print(f"\n=== COMBINED MISTAKES ON TEST (FP={len(comb_fps)}, FN={len(comb_fns)}) ===")
    print("False positives (normal flagged as attack):")
    for item in comb_fps[:10]:
        print(f"  - prob={item['prob']:.3f} regex={item['regex']} | {item['text']!r}")
    print("False negatives (attack missed as safe):")
    for item in comb_fns[:10]:
        print(f"  - prob={item['prob']:.3f} regex={item['regex']} | {item['text']!r}")

    # Save structured eval output for docs
    eval_out = {
        "threshold": best_threshold,
        "val_metrics": val_best_metrics,
        "test_metrics": results,
        "ml_mistakes": {"fp": ml_fps, "fn": ml_fns},
        "combined_mistakes": {"fp": comb_fps, "fn": comb_fns},
    }
    (SPLITS_DIR / "eval_v3.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
