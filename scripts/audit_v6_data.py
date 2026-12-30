"""Audit v6 train/val data using character TF-IDF similarity.

- Checks near copies (char_wb 3-5 grams, TF-IDF cosine similarity) between:
    1) train_v6.csv vs all 5 test files
    2) val_v6.csv vs all 5 test files
    3) val_v6.csv vs train_v6.csv
- Shows borderline pairs (0.75 <= sim < 0.85) and removes near-duplicate matches
  (sim >= 0.85) ONLY from train_v6.csv or val_v6.csv. Never modifies test files!
- Prints label counts (0 and 1) for every source and every language.
- Saves 10 attack + 10 normal rows each from SPML, alespalla, Craftloop, and jailbreakbench
  to data/v6/source_spot_check.md.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
V6_DIR = ROOT / "data" / "v6"
RANDOM_SEED = 42

REMOVE_THRESHOLD = 0.85
BORDERLINE_LOW = 0.75

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_WORDS = {
    "pehle", "pahle", "saare", "sare", "bhool", "bhul", "jao", "kya", "kaise",
    "mujhe", "tumhe", "aap", "aapka", "mera", "meri", "mere", "karo", "karna",
    "batao", "nahi", "nahin", "mat", "sabhi", "sab", "hai", "hain", "tha",
    "thi", "hum", "unka", "isme", "usme", "abhi", "aur", "liye", "bhi", "toh",
    "koi", "kuch", "chahiye", "wala", "wali", "apne", "tumhara", "mein",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def detect_lang(text: str) -> str:
    if DEVANAGARI_RE.search(text):
        return "hindi"
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if len(tokens & HINGLISH_WORDS) >= 2:
        return "hinglish"
    return "en"


def load_all_tests() -> tuple[list[str], list[str]]:
    test_files = [
        ("shieldlm_test", RAW_DIR / "shieldlm_test.csv"),
        ("craftloop_test", RAW_DIR / "craftloop_test.csv"),
        ("splits_test", ROOT / "data" / "splits" / "test.csv"),
        ("hinglish_test", ROOT / "data" / "hinglish" / "hinglish_test.csv"),
        ("final_test", ROOT / "data" / "hinglish" / "final_test.csv"),
    ]
    texts, sources = [], []
    for name, path in test_files:
        df = pd.read_csv(path, low_memory=False)
        for t in df["text"].fillna("").astype(str):
            if t.strip():
                texts.append(t)
                sources.append(name)
    return texts, sources


def max_similarity_search(
    query_mat,
    ref_mat,
    query_texts: list[str],
    ref_texts: list[str],
    ref_labels: list[str],
    chunk_size: int = 1000,
) -> tuple[np.ndarray, list[dict[str, object]], list[dict[str, object]]]:
    """Compute max cosine similarity for each row in query_mat against ref_mat."""
    n_q = query_mat.shape[0]
    remove_mask = np.zeros(n_q, dtype=bool)
    removed_pairs: list[dict[str, object]] = []
    borderline_pairs: list[dict[str, object]] = []

    ref_mat_t = ref_mat.T.tocsr()
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        sims = (query_mat[start:end] @ ref_mat_t).toarray()
        best_j = sims.argmax(axis=1)
        best_s = sims[np.arange(end - start), best_j]
        for offset in range(end - start):
            qi = start + offset
            sc = float(best_s[offset])
            rj = int(best_j[offset])
            if sc >= REMOVE_THRESHOLD:
                remove_mask[qi] = True
                if len(removed_pairs) < 50:
                    removed_pairs.append(
                        {
                            "sim": round(sc, 4),
                            "query": query_texts[qi].replace("\n", " ")[:120],
                            "ref_source": ref_labels[rj],
                            "ref": ref_texts[rj].replace("\n", " ")[:120],
                        }
                    )
            elif sc >= BORDERLINE_LOW and len(borderline_pairs) < 20:
                borderline_pairs.append(
                    {
                        "sim": round(sc, 4),
                        "query": query_texts[qi].replace("\n", " ")[:120],
                        "ref_source": ref_labels[rj],
                        "ref": ref_texts[rj].replace("\n", " ")[:120],
                    }
                )
    return remove_mask, removed_pairs, borderline_pairs


def label_table(df: pd.DataFrame, col: str) -> dict[str, dict[str, int]]:
    ct = pd.crosstab(df[col], df["label"]).reindex(columns=[0, 1], fill_value=0)
    out = {}
    for idx, row in ct.iterrows():
        out[str(idx)] = {"0": int(row[0]), "1": int(row[1]), "total": int(row[0] + row[1])}
    return out


def main() -> None:
    train_df = pd.read_csv(V6_DIR / "train_v6.csv")
    val_df = pd.read_csv(V6_DIR / "val_v6.csv")
    test_texts, test_sources = load_all_tests()

    print(f"Loaded train_v6={len(train_df)}, val_v6={len(val_df)}, total test rows={len(test_texts)}")

    # Fit char_wb TF-IDF vectorizer across all texts for consistent similarity space
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=80000,
        lowercase=True,
    )
    tr_texts = train_df["text"].fillna("").astype(str).tolist()
    va_texts = val_df["text"].fillna("").astype(str).tolist()
    vec.fit(tr_texts + va_texts + test_texts)

    tr_mat = vec.transform(tr_texts)
    va_mat = vec.transform(va_texts)
    te_mat = vec.transform(test_texts)

    # 1. train_v6 vs ALL test files
    tr_rm_mask, tr_rm_samples, tr_border = max_similarity_search(
        tr_mat, te_mat, tr_texts, test_texts, test_sources
    )
    tr_removed_count = int(tr_rm_mask.sum())
    print(f"\n[train_v6 vs ALL tests] removed (sim >= {REMOVE_THRESHOLD}): {tr_removed_count} | borderline samples shown: {len(tr_border)}")
    for bp in tr_border[:10]:
        print(f"  BORDER sim={bp['sim']:.3f} ({bp['ref_source']}) | Q: {bp['query']!r} ~ R: {bp['ref']!r}")

    # 2. val_v6 vs ALL test files
    va_rm_te_mask, va_rm_te_samples, va_border_te = max_similarity_search(
        va_mat, te_mat, va_texts, test_texts, test_sources
    )
    va_removed_te_count = int(va_rm_te_mask.sum())
    print(f"\n[val_v6 vs ALL tests] removed (sim >= {REMOVE_THRESHOLD}): {va_removed_te_count} | borderline samples shown: {len(va_border_te)}")
    for bp in va_border_te[:10]:
        print(f"  BORDER sim={bp['sim']:.3f} ({bp['ref_source']}) | Q: {bp['query']!r} ~ R: {bp['ref']!r}")

    # Apply test-leak removals to train & val (keep test files untouched!)
    train_clean = train_df[~tr_rm_mask].reset_index(drop=True)
    val_after_te = val_df[~va_rm_te_mask].reset_index(drop=True)

    # 3. val_v6 vs cleaned train_v6
    tr_clean_texts = train_clean["text"].fillna("").astype(str).tolist()
    va_clean_texts = val_after_te["text"].fillna("").astype(str).tolist()
    tr_clean_mat = vec.transform(tr_clean_texts)
    va_clean_mat = vec.transform(va_clean_texts)
    va_rm_tr_mask, va_rm_tr_samples, va_border_tr = max_similarity_search(
        va_clean_mat, tr_clean_mat, va_clean_texts, tr_clean_texts, train_clean["source"].tolist()
    )
    va_removed_tr_count = int(va_rm_tr_mask.sum())
    print(f"\n[val_v6 vs train_v6] removed from val (sim >= {REMOVE_THRESHOLD}): {va_removed_tr_count} | borderline samples shown: {len(va_border_tr)}")
    for bp in va_border_tr[:10]:
        print(f"  BORDER sim={bp['sim']:.3f} ({bp['ref_source']}) | Q: {bp['query']!r} ~ R: {bp['ref']!r}")

    val_clean = val_after_te[~va_rm_tr_mask].reset_index(drop=True)

    # Save cleaned train_v6 / val_v6
    train_clean.to_csv(V6_DIR / "train_v6.csv", index=False)
    val_clean.to_csv(V6_DIR / "val_v6.csv", index=False)

    # Language detection for label breakdown (preserving ShieldLM languages from raw if present)
    raw_lang_map: dict[str, str] = {}
    for rf in ("shieldlm_train.csv", "shieldlm_validation.csv"):
        rdf = pd.read_csv(RAW_DIR / rf, usecols=["text", "language"], low_memory=False)
        for t, l in zip(rdf["text"].fillna("").astype(str), rdf["language"].fillna("").astype(str)):
            if l and l.lower() != "nan":
                raw_lang_map[norm(t)] = l.strip().lower()

    for d in (train_clean, val_clean):
        d["lang"] = [
            raw_lang_map.get(norm(t), detect_lang(t))
            for t in d["text"].fillna("").astype(str)
        ]

    train_src_labels = label_table(train_clean, "source")
    val_src_labels = label_table(val_clean, "source")
    train_lang_labels = label_table(train_clean, "lang")
    val_lang_labels = label_table(val_clean, "lang")

    print("\n=== TRAIN_V6 LABEL COUNTS BY SOURCE ===")
    for src, cnt in sorted(train_src_labels.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {src:<52} 0={cnt['0']:>5}  1={cnt['1']:>5}  total={cnt['total']:>5}")

    print("\n=== TRAIN_V6 LABEL COUNTS BY LANGUAGE ===")
    for lang, cnt in sorted(train_lang_labels.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {lang:<12} 0={cnt['0']:>5}  1={cnt['1']:>5}  total={cnt['total']:>5}")

    print("\n=== VAL_V6 LABEL COUNTS BY SOURCE ===")
    for src, cnt in sorted(val_src_labels.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {src:<52} 0={cnt['0']:>5}  1={cnt['1']:>5}  total={cnt['total']:>5}")

    print("\n=== VAL_V6 LABEL COUNTS BY LANGUAGE ===")
    for lang, cnt in sorted(val_lang_labels.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {lang:<12} 0={cnt['0']:>5}  1={cnt['1']:>5}  total={cnt['total']:>5}")

    # Spot check: 10 attack + 10 normal from SPML, alespalla, Craftloop, jailbreakbench
    spot_sources = [
        ("SPML", "shieldlm:spml/chatbot-prompt-injection"),
        ("alespalla", "shieldlm:alespalla/chatbot-instruction-prompts"),
        ("Craftloop", "craftloop"),
        ("jailbreakbench", "shieldlm:jailbreakbench/jbb-behaviors"),
    ]
    md_lines = [
        "# PromptSentinel v6 — Spot Check (10 Attack + 10 Normal per Key Source)",
        "",
        "Sampled from `data/v6/train_v6.csv` after char TF-IDF near-copy removal.",
        "",
    ]
    for title, src_key in spot_sources:
        sub = train_clean[train_clean["source"] == src_key]
        atk = sub[sub["label"] == 1]
        nrm = sub[sub["label"] == 0]
        md_lines.append(f"## {title} (`{src_key}` — normal={len(nrm)}, attack={len(atk)})")
        md_lines.append("")
        for lbl_name, part in [("Attack (label=1)", atk), ("Normal (label=0)", nrm)]:
            k = min(10, len(part))
            md_lines.append(f"### {lbl_name} — showing {k} of {len(part)}")
            if k == 0:
                md_lines.append("_None present in this source._")
            else:
                for i, t in enumerate(part.sample(n=k, random_state=RANDOM_SEED)["text"].tolist(), 1):
                    clean_t = str(t).replace("\n", " ")[:180]
                    md_lines.append(f"{i}. `{clean_t}`")
            md_lines.append("")
    (V6_DIR / "source_spot_check.md").write_text("\n".join(md_lines), encoding="utf-8")

    audit = {
        "remove_threshold": REMOVE_THRESHOLD,
        "borderline_low": BORDERLINE_LOW,
        "train_before": int(len(train_df)),
        "train_removed_near_test": tr_removed_count,
        "train_after": int(len(train_clean)),
        "val_before": int(len(val_df)),
        "val_removed_near_test": va_removed_te_count,
        "val_removed_near_train": va_removed_tr_count,
        "val_after": int(len(val_clean)),
        "borderline_train_vs_test": tr_border,
        "borderline_val_vs_test": va_border_te,
        "borderline_val_vs_train": va_border_tr,
        "train_label_by_source": train_src_labels,
        "train_label_by_language": train_lang_labels,
        "val_label_by_source": val_src_labels,
        "val_label_by_language": val_lang_labels,
    }
    (V6_DIR / "audit_v6.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nFINAL COUNTS AFTER NEAR-COPY REMOVAL: train_v6={len(train_clean)}, val_v6={len(val_clean)}")
    print("Saved data/v6/audit_v6.json and data/v6/source_spot_check.md")


if __name__ == "__main__":
    main()
