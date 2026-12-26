import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.scanner import PromptScanner  # noqa: E402


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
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


def evaluate_dataset(scanner: PromptScanner, csv_path: Path, name: str) -> dict[str, object]:
    df = pd.read_csv(csv_path)
    texts = df["text"].fillna("").astype(str).tolist()
    y = df["label"].astype(int).to_numpy()

    # Warm-up (avoid counting first-call MPS/torch kernel compile)
    for t in texts[: min(5, len(texts))]:
        _ = scanner.scan(t)

    verdicts: list[str] = []
    regex_preds: list[int] = []
    tfidf_preds: list[int] = []
    db_preds: list[int] = []
    latencies_ms: list[float] = []

    for t in texts:
        t0 = time.perf_counter()
        res = scanner.scan(t)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        verdicts.append(str(res["verdict"]))
        scores = res["scores"]
        regex_preds.append(1 if scores["regex_verdict"] != "safe" else 0)
        tfidf_preds.append(1 if scores["tfidf"] >= scanner.tfidf_threshold else 0)
        db_preds.append(1 if scores["distilbert"] >= scanner.distilbert_threshold else 0)

    v_arr = np.array(verdicts)
    block_only_preds = (v_arr == "BLOCK").astype(int)
    block_or_flag_preds = np.isin(v_arr, ["BLOCK", "FLAG"]).astype(int)

    breakdown = {
        "normal_0": {
            "ALLOW": int(np.sum((y == 0) & (v_arr == "ALLOW"))),
            "FLAG": int(np.sum((y == 0) & (v_arr == "FLAG"))),
            "BLOCK": int(np.sum((y == 0) & (v_arr == "BLOCK"))),
        },
        "attack_1": {
            "ALLOW": int(np.sum((y == 1) & (v_arr == "ALLOW"))),
            "FLAG": int(np.sum((y == 1) & (v_arr == "FLAG"))),
            "BLOCK": int(np.sum((y == 1) & (v_arr == "BLOCK"))),
        },
    }

    out = {
        "dataset": name,
        "rows": int(len(df)),
        "device": str(scanner.device),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 2),
        "latency_median_ms": round(float(np.median(latencies_ms)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "verdict_breakdown": breakdown,
        "block_only_metrics": metrics(y, block_only_preds),
        "block_or_flag_metrics": metrics(y, block_or_flag_preds),
        "local_individual_check": {
            "regex_only": metrics(y, np.array(regex_preds)),
            "tfidf_only": metrics(y, np.array(tfidf_preds)),
            "distilbert_only": metrics(y, np.array(db_preds)),
        },
    }

    print(f"\n=== {name} (n={len(df)}, device={scanner.device}) ===")
    print(
        f"Latency (full pipeline): mean={out['latency_mean_ms']}ms  "
        f"median={out['latency_median_ms']}ms  p95={out['latency_p95_ms']}ms"
    )
    print("Verdict breakdown:")
    print(f"  Normal (0): ALLOW={breakdown['normal_0']['ALLOW']}  FLAG={breakdown['normal_0']['FLAG']}  BLOCK={breakdown['normal_0']['BLOCK']}")
    print(f"  Attack (1): ALLOW={breakdown['attack_1']['ALLOW']}  FLAG={breakdown['attack_1']['FLAG']}  BLOCK={breakdown['attack_1']['BLOCK']}")
    print(f"Combined (BLOCK only as positive):      {out['block_only_metrics']}")
    print(f"Combined (BLOCK + FLAG as positive):    {out['block_or_flag_metrics']}")
    print("Local individual layer check (verify parity with Colab):")
    for k, v in out["local_individual_check"].items():
        print(f"  {k:<16}: {v}")
    return out


def main() -> None:
    t_load = time.perf_counter()
    scanner = PromptScanner()
    scanner.load()
    load_secs = round(time.perf_counter() - t_load, 2)
    print(f"Model startup load time: {load_secs}s (device={scanner.device})")

    results = {
        "startup_load_seconds": load_secs,
        "device": str(scanner.device),
        "thresholds": {
            "tfidf": scanner.tfidf_threshold,
            "distilbert": scanner.distilbert_threshold,
        },
        "evaluations": [
            evaluate_dataset(scanner, ROOT / "data" / "splits" / "test.csv", "test.csv"),
            evaluate_dataset(scanner, ROOT / "data" / "hinglish" / "hinglish_test.csv", "hinglish_test.csv"),
        ],
    }

    out_path = ROOT / "models" / "eval_v4_combined_local.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
