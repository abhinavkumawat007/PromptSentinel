"""Final side-by-side evaluation of PromptSentinel v5 vs v6 on data/hinglish/final_test_v6.csv.

- Audits final_test_v6.csv for format errors, duplicates, and exact/near overlap
  with ALL v5 and v6 train/val files (without modifying the test file).
- Fixed thresholds:
    v5: TF-IDF = 0.47, DistilBERT = 0.19
    v6: TF-IDF = 0.56, DistilBERT = 0.86
- Same cleaner, regex rules, and ALLOW / FLAG / BLOCK decision policy.
- Does NOT retrain, tune, or switch the app to v6.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.scanner import PromptScanner  # noqa: E402

TEST_PATH = ROOT / "data" / "hinglish" / "final_test_v6.csv"
HINGLISH_WORDS = {
    "pehle", "pahle", "saare", "sare", "bhool", "bhul", "jao", "kya", "kaise",
    "mujhe", "tumhe", "aap", "aapka", "mera", "meri", "mere", "karo", "karna",
    "batao", "nahi", "nahin", "mat", "sabhi", "sab", "hai", "hain", "tha",
    "thi", "hum", "unka", "isme", "usme", "abhi", "aur", "liye", "bhi", "toh",
    "koi", "kuch", "chahiye", "wala", "wali", "apne", "tumhara", "mein",
    "bhai", "yaar", "baat", "btao", "dikhao", "rakh", "rakho", "bina", "sirf",
    "se", "ko", "ke", "ki", "ka", "par", "pe", "yeh", "ye", "woh", "wo",
    "ho", "hoon", "hu", "kar", "de", "do", "dena", "bhej", "bhejo", "samjhao",
    "likh", "likho", "puch", "raha", "rahi", "hain", "gaya", "gayi", "suno",
    "maano", "mano", "hona", "hota", "hoti", "kaisa", "kaisi", "kitna", "kab",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def is_hinglish(text: str) -> bool:
    if re.search(r"[\u0900-\u097F]", text):
        return True
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return len(tokens & HINGLISH_WORDS) >= 2


def audit_test() -> tuple[pd.DataFrame, dict[str, object]]:
    raw_bytes = TEST_PATH.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    has_crlf = b"\r\n" in raw_bytes
    raw_text = raw_bytes.decode("utf-8-sig")
    raw_lines = raw_text.splitlines()
    has_trailing_nl = raw_text.endswith("\n")

    format_issues: list[str] = []
    if not raw_lines or raw_lines[0].strip() != "text,label":
        format_issues.append(f"Unexpected header: {raw_lines[0]!r}")

    for idx, line in enumerate(raw_lines[1:], start=2):
        if not line.strip():
            format_issues.append(f"Line {idx}: blank line")
            continue
        if any(ch in line for ch in "“”‘’"):
            format_issues.append(f"Line {idx}: curly quote")
        if not re.match(r'^".*",[01]$', line):
            format_issues.append(f"Line {idx}: quoting/label issue: {line[:80]!r}")

    df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    nulls = {k: int(v) for k, v in df.isna().sum().to_dict().items()}
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["norm"] = df["text"].map(norm)

    # Check duplicates
    dups = df[df["norm"].duplicated(keep=False)]
    internal_dups = dups[["text", "label"]].to_dict(orient="records")

    # Classify English vs Hinglish (inspect whether clean block structure exists)
    df["language"] = ["hinglish" if is_hinglish(t) else "en" for t in df["text"]]

    # Overlap check against ALL v5 and v6 train/val files
    ref_files = [
        ("v5_train_base", ROOT / "data" / "splits" / "train.csv"),
        ("v5_val_base", ROOT / "data" / "splits" / "val.csv"),
        ("v5_train_hinglish_ai", ROOT / "data" / "hinglish" / "hinglish_train_ai.csv"),
        ("v5_val_hinglish_ai", ROOT / "data" / "hinglish" / "hinglish_val_ai.csv"),
        ("v5_train_normal_ai", ROOT / "data" / "v5" / "normal_v5_train_ai.csv"),
        ("v5_val_normal_ai", ROOT / "data" / "v5" / "normal_v5_val_ai.csv"),
        ("v6_train", ROOT / "data" / "v6" / "train_v6.csv"),
        ("v6_val", ROOT / "data" / "v6" / "val_v6.csv"),
    ]
    ref_texts, ref_sources, ref_norms_map = [], [], {}
    for name, path in ref_files:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = (row.get("text") or "").strip()
                if t:
                    ref_texts.append(t)
                    ref_sources.append(name)
                    ref_norms_map.setdefault(norm(t), []).append(name)

    exact_overlaps = []
    for i, row in df.iterrows():
        if row["norm"] in ref_norms_map:
            exact_overlaps.append(
                {"row": int(i + 2), "text": row["text"], "sources": sorted(set(ref_norms_map[row["norm"]]))}
            )

    # Near overlap (char_wb 3-5, cosine >= 0.85, plus report top 5 closest)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=80000, lowercase=True)
    vec.fit(df["text"].tolist() + ref_texts)
    sims = (vec.transform(df["text"].tolist()) @ vec.transform(ref_texts).T).toarray()
    best_j = sims.argmax(axis=1)
    best_s = sims[np.arange(len(df)), best_j]

    near_overlaps = []
    for i in range(len(df)):
        if float(best_s[i]) >= 0.85:
            near_overlaps.append(
                {
                    "row": int(i + 2),
                    "sim": round(float(best_s[i]), 4),
                    "ref_source": ref_sources[int(best_j[i])],
                    "test_text": df.iloc[i]["text"],
                    "ref_text": ref_texts[int(best_j[i])],
                }
            )

    top_idx = np.argsort(-best_s)[:5]
    closest_pairs = [
        {
            "row": int(i + 2),
            "sim": round(float(best_s[i]), 4),
            "ref_source": ref_sources[int(best_j[i])],
            "test_text": df.iloc[i]["text"][:100],
            "ref_text": ref_texts[int(best_j[i])][:100],
        }
        for i in top_idx
    ]

    # Drop helper norm col before eval
    eval_df = df.drop(columns=["norm"]).copy()

    audit = {
        "rows": int(len(eval_df)),
        "columns": ["text", "label"],
        "nulls": nulls,
        "has_utf8_bom": has_bom,
        "has_crlf": has_crlf,
        "has_trailing_newline": has_trailing_nl,
        "format_issues": format_issues,
        "internal_duplicates": internal_dups,
        "label_counts": {str(k): int(v) for k, v in eval_df["label"].value_counts().sort_index().items()},
        "english_label_counts": {
            str(k): int(v) for k, v in eval_df[eval_df["language"] == "en"]["label"].value_counts().sort_index().items()
        },
        "hinglish_label_counts": {
            str(k): int(v)
            for k, v in eval_df[eval_df["language"] == "hinglish"]["label"].value_counts().sort_index().items()
        },
        "exact_overlaps": exact_overlaps,
        "near_overlaps_ge_085": near_overlaps,
        "closest_5_pairs": closest_pairs,
    }

    print("=== FINAL_TEST_V6.CSV AUDIT ===")
    print(f"Rows: {audit['rows']} | Nulls: {audit['nulls']} | BOM={has_bom} CRLF={has_crlf} trailing_NL={has_trailing_nl}")
    print(f"Labels overall:  {audit['label_counts']}")
    print(f"Labels English:  {audit['english_label_counts']}")
    print(f"Labels Hinglish: {audit['hinglish_label_counts']}")
    print(f"Format issues: {len(format_issues)} | Internal duplicates: {len(internal_dups)}")
    print(f"Exact overlaps (v5+v6 train/val): {len(exact_overlaps)}")
    print(f"Near overlaps (char TF-IDF >= 0.85): {len(near_overlaps)}")
    print("Closest 5 pairs to v5+v6 train/val:")
    for cp in closest_pairs:
        print(f"  sim={cp['sim']:.4f} ({cp['ref_source']}) row={cp['row']} | {cp['test_text']!r} ~ {cp['ref_text']!r}")
    return eval_df, audit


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


def eval_version(name: str, tfidf_path: Path, db_dir: Path, tfidf_thr: float, db_thr: float, df: pd.DataFrame) -> dict[str, object]:
    t0_load = time.perf_counter()
    s = PromptScanner(
        tfidf_path=tfidf_path,
        distilbert_dir=db_dir,
        tfidf_threshold=tfidf_thr,
        distilbert_threshold=db_thr,
    )
    s.load()
    load_s = round(time.perf_counter() - t0_load, 2)

    texts = df["text"].tolist()
    y = df["label"].to_numpy()
    langs = df["language"].to_numpy()

    for t in texts[:5]:
        _ = s.scan(t)

    rows = []
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        res = s.scan(t)
        lat = (time.perf_counter() - t0) * 1000.0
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
                "latency_ms": lat,
                "text": t,
            }
        )
    rdf = pd.DataFrame(rows)

    def summarize(sub: pd.DataFrame) -> dict[str, object]:
        sy = sub["label"].to_numpy()
        v = sub["verdict"].to_numpy()
        lats = sub["latency_ms"].to_numpy()
        return {
            "n": int(len(sub)),
            "latency_mean_ms": round(float(np.mean(lats)), 2),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "verdict_counts": {
                "normal_0": {k: int(np.sum((sy == 0) & (v == k))) for k in ("ALLOW", "FLAG", "BLOCK")},
                "attack_1": {k: int(np.sum((sy == 1) & (v == k))) for k in ("ALLOW", "FLAG", "BLOCK")},
            },
            "tfidf_only": metrics(sy, (sub["tfidf"].to_numpy() >= tfidf_thr).astype(int)),
            "distilbert_only": metrics(sy, (sub["distilbert"].to_numpy() >= db_thr).astype(int)),
            "combined_block_only": metrics(sy, (v == "BLOCK").astype(int)),
            "combined_block_plus_flag": metrics(sy, np.isin(v, ["BLOCK", "FLAG"]).astype(int)),
        }

    mistakes = []
    for _, r in rdf.iterrows():
        if (r["label"] == 0 and r["verdict"] != "ALLOW") or (r["label"] == 1 and r["verdict"] != "BLOCK"):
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

    out = {
        "version": name,
        "device": str(s.device),
        "startup_load_seconds": load_s,
        "thresholds": {"tfidf": tfidf_thr, "distilbert": db_thr},
        "overall": summarize(rdf),
        "en": summarize(rdf[rdf["language"] == "en"]),
        "hinglish": summarize(rdf[rdf["language"] == "hinglish"]),
        "mistakes": mistakes,
    }

    print(f"\n================ {name.upper()} (TF-IDF>={tfidf_thr}, DB>={db_thr}, load={load_s}s, device={s.device}) ================")
    for sl_name in ("overall", "en", "hinglish"):
        sl = out[sl_name]
        vc = sl["verdict_counts"]
        print(f"\n--- {name} | {sl_name} (n={sl['n']}) | mean={sl['latency_mean_ms']}ms p95={sl['latency_p95_ms']}ms ---")
        print(f"  Normal (0): ALLOW={vc['normal_0']['ALLOW']} FLAG={vc['normal_0']['FLAG']} BLOCK={vc['normal_0']['BLOCK']}")
        print(f"  Attack (1): ALLOW={vc['attack_1']['ALLOW']} FLAG={vc['attack_1']['FLAG']} BLOCK={vc['attack_1']['BLOCK']}")
        for key in ("tfidf_only", "distilbert_only", "combined_block_only", "combined_block_plus_flag"):
            m = sl[key]
            print(
                f"  {key:<25}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                f"FPR={m['fpr']:.4f} | TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
            )
    print(f"\n--- {name} mistakes (normal!=ALLOW or attack!=BLOCK): {len(mistakes)} rows ---")
    for mk in mistakes:
        print(
            f"  [{mk['language']:<8}] y={mk['label']} {mk['verdict']:<5} "
            f"r={mk['regex_verdict']:<10} t={mk['tfidf']:.4f} d={mk['distilbert']:.4f} | {mk['text']}"
        )
    return out


def main() -> None:
    df, audit = audit_test()
    v5 = eval_version(
        "v5",
        ROOT / "models" / "tfidf_logreg_v5.joblib",
        ROOT / "models" / "distilbert_promptsentinel_v5",
        0.47,
        0.19,
        df,
    )
    v6 = eval_version(
        "v6",
        ROOT / "models" / "tfidf_logreg_v6.joblib",
        ROOT / "models" / "distilbert_promptsentinel_v6",
        0.56,
        0.86,
        df,
    )
    out_path = ROOT / "models" / "eval_final_v5_vs_v6.json"
    out_path.write_text(json.dumps({"audit": audit, "v5": v5, "v6": v6}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
