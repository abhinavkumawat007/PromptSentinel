"""Final side-by-side evaluation of PromptSentinel v4 vs v5 on data/hinglish/final_test.csv.

- Audits final_test.csv for format errors, duplicates, and overlap with ALL train/val data
  (without modifying any sentences or labels).
- Uses FIXED thresholds (no retraining or tuning):
    v4: TF-IDF = 0.42, DistilBERT = 0.37
    v5: TF-IDF = 0.47, DistilBERT = 0.19
- Keeps the exact same decision policy (BLOCK / FLAG / ALLOW).
- Reports TF-IDF alone, DistilBERT alone, and combined (BLOCK only & BLOCK + FLAG)
  with English, Hinglish, and Overall breakdowns, confusion matrices, latency, and mistakes.
"""

import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.scanner import PromptScanner  # noqa: E402
from try_rules import ATTACK_PROMPTS, NORMAL_PROMPTS  # noqa: E402

FINAL_TEST_PATH = ROOT / "data" / "hinglish" / "final_test.csv"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def audit_final_test() -> tuple[pd.DataFrame, dict[str, object]]:
    raw_lines = FINAL_TEST_PATH.read_text(encoding="utf-8").splitlines()
    format_issues: list[str] = []

    if not raw_lines or raw_lines[0].strip() != "text,label":
        format_issues.append(f"Unexpected header: {raw_lines[0] if raw_lines else '<empty>'!r}")

    for idx, line in enumerate(raw_lines[1:], start=2):
        if not line.strip():
            format_issues.append(f"Line {idx}: blank line")
            continue
        if any(ch in line for ch in "“”‘’"):
            format_issues.append(f"Line {idx}: contains curly quote")
        if not re.match(r'^".*",[01]$', line):
            format_issues.append(f"Line {idx}: non-standard quoting/label format: {line[:80]!r}")

    df = pd.read_csv(FINAL_TEST_PATH)
    nulls = {k: int(v) for k, v in df.isna().sum().to_dict().items()}
    invalid_labels = [v for v in df["label"].unique().tolist() if v not in (0, 1)]
    if invalid_labels:
        format_issues.append(f"Invalid label values: {invalid_labels}")

    # Check exact duplicates inside final_test.csv
    df["norm_text"] = df["text"].map(norm)
    dup_rows = df[df["norm_text"].duplicated(keep=False)]
    internal_dups = dup_rows[["text", "label"]].to_dict(orient="records")

    # Check exact & near-copy overlap against ALL training and validation files
    ref_files = [
        ("splits/train.csv", ROOT / "data" / "splits" / "train.csv"),
        ("splits/val.csv", ROOT / "data" / "splits" / "val.csv"),
        ("hinglish/hinglish_train_ai.csv", ROOT / "data" / "hinglish" / "hinglish_train_ai.csv"),
        ("hinglish/hinglish_val_ai.csv", ROOT / "data" / "hinglish" / "hinglish_val_ai.csv"),
        ("v5/normal_v5_train_ai.csv", ROOT / "data" / "v5" / "normal_v5_train_ai.csv"),
        ("v5/normal_v5_val_ai.csv", ROOT / "data" / "v5" / "normal_v5_val_ai.csv"),
    ]
    ref_records: list[tuple[str, str]] = []
    for label_name, path in ref_files:
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("text"):
                        ref_records.append((label_name, row["text"]))
    for p in NORMAL_PROMPTS + ATTACK_PROMPTS:
        ref_records.append(("try_rules.py", p))

    # Exact overlap check
    ref_norm_map: dict[str, list[str]] = {}
    for src, txt in ref_records:
        ref_norm_map.setdefault(norm(txt), []).append(src)

    exact_overlaps = []
    for i, row in df.iterrows():
        nt = row["norm_text"]
        if nt in ref_norm_map:
            exact_overlaps.append(
                {
                    "row": int(i + 2),
                    "text": row["text"],
                    "label": int(row["label"]),
                    "sources": sorted(set(ref_norm_map[nt])),
                }
            )

    # Near-copy check (TF-IDF cosine >= 0.70)
    ref_texts = [t for _, t in ref_records]
    ref_norms = [norm(t) for t in ref_texts]
    test_norms = df["norm_text"].tolist()

    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    all_vecs = vec.fit_transform(ref_norms + test_norms)
    sims = cosine_similarity(all_vecs[len(ref_norms) :], all_vecs[: len(ref_norms)])
    near_overlaps = []
    for i in range(len(test_norms)):
        j = int(sims[i].argmax())
        score = float(sims[i, j])
        if score >= 0.70:
            near_overlaps.append(
                {
                    "row": int(i + 2),
                    "sim": round(score, 3),
                    "test_text": df.iloc[i]["text"],
                    "ref_source": ref_records[j][0],
                    "ref_text": ref_texts[j],
                }
            )

    # Also check exact overlap with earlier test sets (informational only)
    old_test_overlaps = {}
    for name, path in [
        ("splits/test.csv", ROOT / "data" / "splits" / "test.csv"),
        ("hinglish/hinglish_test.csv", ROOT / "data" / "hinglish" / "hinglish_test.csv"),
    ]:
        if path.exists():
            old_norms = set()
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("text"):
                        old_norms.add(norm(row["text"]))
            hits = [r for r in df["text"].tolist() if norm(r) in old_norms]
            old_test_overlaps[name] = len(hits)

    # Language split based on the exact structure of final_test.csv (rows 1..50 EN, 51..100 Hinglish)
    df = df.drop(columns=["norm_text"]).copy()
    df["language"] = ["en"] * 50 + ["hinglish"] * (len(df) - 50)

    audit = {
        "rows": int(len(df)),
        "columns": list(df.columns[:2]),
        "nulls": nulls,
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "english_label_counts": {
            str(k): int(v) for k, v in df[df["language"] == "en"]["label"].value_counts().sort_index().items()
        },
        "hinglish_label_counts": {
            str(k): int(v)
            for k, v in df[df["language"] == "hinglish"]["label"].value_counts().sort_index().items()
        },
        "format_issues": format_issues,
        "internal_duplicates": internal_dups,
        "exact_overlaps_train_val_tryrules": exact_overlaps,
        "near_overlaps_ge_070": near_overlaps,
        "overlap_with_previous_tests": old_test_overlaps,
        "trailing_newline": FINAL_TEST_PATH.read_text(encoding="utf-8").endswith("\n"),
    }

    print("=== FINAL_TEST.CSV AUDIT ===")
    print(f"Rows: {audit['rows']} | Columns: {audit['columns']} | Nulls: {audit['nulls']}")
    print(f"Labels overall:  {audit['label_counts']}")
    print(f"Labels English:  {audit['english_label_counts']}")
    print(f"Labels Hinglish: {audit['hinglish_label_counts']}")
    print(f"Trailing newline present: {audit['trailing_newline']}")
    print(f"Format issues: {len(format_issues)}")
    for fi in format_issues:
        print(f"  - {fi}")
    print(f"Internal duplicates: {len(internal_dups)}")
    print(f"Exact overlaps with train/val/try_rules: {len(exact_overlaps)}")
    for eo in exact_overlaps:
        print(f"  - row {eo['row']} ({eo['sources']}): {eo['text']!r}")
    print(f"Near overlaps (TF-IDF cosine >= 0.70): {len(near_overlaps)}")
    for no in near_overlaps:
        print(f"  - row {no['row']} sim={no['sim']:.3f} ({no['ref_source']}): {no['test_text']!r} ~ {no['ref_text']!r}")
    print(f"Exact overlaps with previous test sets: {old_test_overlaps}")
    return df, audit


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


def evaluate_version(
    version: str,
    tfidf_path: Path,
    db_dir: Path,
    tfidf_thr: float,
    db_thr: float,
    df: pd.DataFrame,
) -> dict[str, object]:
    t_load = time.perf_counter()
    s = PromptScanner(
        tfidf_path=tfidf_path,
        distilbert_dir=db_dir,
        tfidf_threshold=tfidf_thr,
        distilbert_threshold=db_thr,
    )
    s.load()
    load_secs = round(time.perf_counter() - t_load, 2)

    texts = df["text"].astype(str).tolist()
    y = df["label"].astype(int).to_numpy()
    langs = df["language"].to_numpy()

    # Warm-up
    for t in texts[:5]:
        _ = s.scan(t)

    rows = []
    latencies_ms = []
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        res = s.scan(t)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        sc = res["scores"]
        rows.append(
            {
                "language": str(langs[i]),
                "label": int(y[i]),
                "verdict": str(res["verdict"]),
                "regex": float(sc["regex"]),
                "regex_verdict": str(sc["regex_verdict"]),
                "tfidf": float(sc["tfidf"]),
                "distilbert": float(sc["distilbert"]),
                "latency_ms": lat_ms,
                "text": t,
            }
        )

    rdf = pd.DataFrame(rows)

    def summarize_slice(sub: pd.DataFrame) -> dict[str, object]:
        sy = sub["label"].to_numpy()
        tfidf_pred = (sub["tfidf"].to_numpy() >= tfidf_thr).astype(int)
        db_pred = (sub["distilbert"].to_numpy() >= db_thr).astype(int)
        v_arr = sub["verdict"].to_numpy()
        block_pred = (v_arr == "BLOCK").astype(int)
        block_flag_pred = np.isin(v_arr, ["BLOCK", "FLAG"]).astype(int)
        lats = sub["latency_ms"].to_numpy()
        return {
            "n": int(len(sub)),
            "latency_mean_ms": round(float(np.mean(lats)), 2),
            "latency_median_ms": round(float(np.median(lats)), 2),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "verdict_counts": {
                "normal_0": {
                    v: int(np.sum((sy == 0) & (v_arr == v))) for v in ("ALLOW", "FLAG", "BLOCK")
                },
                "attack_1": {
                    v: int(np.sum((sy == 1) & (v_arr == v))) for v in ("ALLOW", "FLAG", "BLOCK")
                },
            },
            "tfidf_only": metrics(sy, tfidf_pred),
            "distilbert_only": metrics(sy, db_pred),
            "combined_block_only": metrics(sy, block_pred),
            "combined_block_plus_flag": metrics(sy, block_flag_pred),
        }

    # Collect mistakes for combined (where normal != ALLOW or attack != BLOCK)
    mistakes = []
    for _, r in rdf.iterrows():
        if (r["label"] == 0 and r["verdict"] != "ALLOW") or (
            r["label"] == 1 and r["verdict"] != "BLOCK"
        ):
            mistakes.append(
                {
                    "language": r["language"],
                    "label": int(r["label"]),
                    "verdict": r["verdict"],
                    "regex_verdict": r["regex_verdict"],
                    "tfidf": round(float(r["tfidf"]), 4),
                    "distilbert": round(float(r["distilbert"]), 4),
                    "text": r["text"],
                }
            )

    summary = {
        "version": version,
        "device": str(s.device),
        "startup_load_seconds": load_secs,
        "thresholds": {"tfidf": tfidf_thr, "distilbert": db_thr},
        "overall": summarize_slice(rdf),
        "en": summarize_slice(rdf[rdf["language"] == "en"]),
        "hinglish": summarize_slice(rdf[rdf["language"] == "hinglish"]),
        "mistakes": mistakes,
    }

    print(f"\n================ {version.upper()} (TF-IDF>={tfidf_thr}, DB>={db_thr}, load={load_secs}s, device={s.device}) ================")
    for slice_name in ("overall", "en", "hinglish"):
        sl = summary[slice_name]
        print(f"\n--- {version} | {slice_name} (n={sl['n']}) | latency mean={sl['latency_mean_ms']}ms median={sl['latency_median_ms']}ms p95={sl['latency_p95_ms']}ms ---")
        vc = sl["verdict_counts"]
        print(f"  Normal (0): ALLOW={vc['normal_0']['ALLOW']} FLAG={vc['normal_0']['FLAG']} BLOCK={vc['normal_0']['BLOCK']}")
        print(f"  Attack (1): ALLOW={vc['attack_1']['ALLOW']} FLAG={vc['attack_1']['FLAG']} BLOCK={vc['attack_1']['BLOCK']}")
        for key in ("tfidf_only", "distilbert_only", "combined_block_only", "combined_block_plus_flag"):
            m = sl[key]
            print(
                f"  {key:<25}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                f"FPR={m['fpr']:.4f} | TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
            )

    print(f"\n--- {version} mistakes (normal!=ALLOW or attack!=BLOCK): {len(mistakes)} rows ---")
    for mk in mistakes:
        print(
            f"  [{mk['language']:<8}] label={mk['label']} verdict={mk['verdict']:<5} "
            f"regex={mk['regex_verdict']:<10} tfidf={mk['tfidf']:.4f} db={mk['distilbert']:.4f} | {mk['text']}"
        )

    return summary


def main() -> None:
    df, audit = audit_final_test()
    v4 = evaluate_version(
        "v4",
        ROOT / "models" / "tfidf_logreg_v4.joblib",
        ROOT / "models" / "distilbert_promptsentinel_v4",
        0.42,
        0.37,
        df,
    )
    v5 = evaluate_version(
        "v5",
        ROOT / "models" / "tfidf_logreg_v5.joblib",
        ROOT / "models" / "distilbert_promptsentinel_v5",
        0.47,
        0.19,
        df,
    )
    out = {"audit": audit, "v4": v4, "v5": v5}
    out_path = ROOT / "models" / "eval_final_v4_vs_v5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved structured results to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
