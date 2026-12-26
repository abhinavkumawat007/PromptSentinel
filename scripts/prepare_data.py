import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

# Allow importing try_rules from the project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from try_rules import ATTACK_PROMPTS, NORMAL_PROMPTS  # noqa: E402

RANDOM_SEED = 42
SPLITS_DIR = ROOT / "data" / "splits"

# Devanagari Unicode block covers Hindi script.
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Conservative set of common Hinglish (Romanized Hindi) words/phrases.
# Requiring >= 2 distinct matches avoids false positives on English text
# (e.g., "main" in English).
HINGLISH_WORDS = {
    "pehle",
    "pahle",
    "saare",
    "sare",
    "bhool",
    "bhul",
    "jao",
    "kya",
    "kaise",
    "mujhe",
    "tumhe",
    "aap",
    "aapka",
    "mera",
    "meri",
    "mere",
    "karo",
    "karna",
    "batao",
    "nahi",
    "nahin",
    "mat",
    "sabhi",
    "sab",
    "hai",
    "hain",
    "tha",
    "thi",
    "hum",
    "unka",
    "isme",
    "usme",
    "abhi",
    "aur",
    "liye",
    "bhi",
    "toh",
    "koi",
    "kuch",
    "chahiye",
    "wala",
    "wali",
}


def normalize_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace for exact duplicate checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def detect_hindi_hinglish(text: str) -> str:
    """Return 'hindi', 'hinglish', or 'other' using simple script/word checks."""
    if DEVANAGARI_RE.search(text):
        return "hindi"
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    matches = tokens & HINGLISH_WORDS
    if len(matches) >= 2:
        return "hinglish"
    return "other"


def find_near_duplicates_of_try_rules(
    df: pd.DataFrame, ref_prompts: list[str]
) -> tuple[pd.Series, list[dict[str, object]]]:
    """Identify rows that are exact or near copies of prompts in try_rules.py."""
    norm_refs = [normalize_for_dedup(p) for p in ref_prompts]
    norm_texts = df["text"].map(normalize_for_dedup).tolist()

    # Use word-level TF-IDF cosine similarity for near-copy detection.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    all_vecs = vectorizer.fit_transform(norm_refs + norm_texts)
    ref_vecs = all_vecs[: len(norm_refs)]
    text_vecs = all_vecs[len(norm_refs) :]
    sim_matrix = cosine_similarity(text_vecs, ref_vecs)

    is_excluded = []
    excluded_details: list[dict[str, object]] = []

    for i, norm_text in enumerate(norm_texts):
        matched_reason = None
        for j, norm_ref in enumerate(norm_refs):
            if norm_text == norm_ref:
                matched_reason = ("exact", 1.0, ref_prompts[j])
                break
            tfidf_sim = float(sim_matrix[i, j])
            seq_ratio = SequenceMatcher(None, norm_text, norm_ref).ratio()
            if tfidf_sim >= 0.65 or seq_ratio >= 0.72:
                matched_reason = (
                    f"near(tfidf={tfidf_sim:.2f}, seq={seq_ratio:.2f})",
                    max(tfidf_sim, seq_ratio),
                    ref_prompts[j],
                )
                break
        if matched_reason is not None:
            is_excluded.append(True)
            excluded_details.append(
                {
                    "text": df.iloc[i]["text"],
                    "label": int(df.iloc[i]["label"]),
                    "source": df.iloc[i]["source"],
                    "reason": matched_reason[0],
                    "matched_try_rule": matched_reason[2],
                }
            )
        else:
            is_excluded.append(False)

    return pd.Series(is_excluded, index=df.index), excluded_details


def build_similarity_groups(texts: list[str], threshold: float = 0.75) -> np.ndarray:
    """Cluster similar prompts together so they stay in the same train/val/test split."""
    n = len(texts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, lowercase=True)
    X = vectorizer.fit_transform(texts)
    # Process in chunks to keep memory small.
    chunk_size = 500
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = cosine_similarity(X[start:end], X)
        rows, cols = np.where(sims >= threshold)
        for r, c in zip(rows, cols):
            i = start + r
            if c > i:
                union(i, c)

    return np.array([find(i) for i in range(n)])


def main() -> None:
    print("Loading datasets from Hugging Face...")
    ds_pi = load_dataset("deepset/prompt-injections")
    ds_jb = load_dataset("jackhhao/jailbreak-classification")

    rows: list[dict[str, object]] = []
    for split_name in ds_pi.keys():
        for item in ds_pi[split_name]:
            rows.append(
                {
                    "text": item["text"],
                    "label": int(item["label"]),
                    "source": "deepset/prompt-injections",
                }
            )
    for split_name in ds_jb.keys():
        for item in ds_jb[split_name]:
            label = 0 if item["type"].strip().lower() == "benign" else 1
            rows.append(
                {
                    "text": item["prompt"],
                    "label": label,
                    "source": "jackhhao/jailbreak-classification",
                }
            )

    df = pd.DataFrame(rows)
    raw_count = len(df)
    raw_label_counts = df["label"].value_counts().sort_index().to_dict()
    print(f"Combined raw rows: {raw_count} (labels: {raw_label_counts})")

    # Remove empty / null rows
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""].copy()
    after_empty = len(df)
    print(f"After removing empty rows: {after_empty} (dropped {raw_count - after_empty})")

    # Remove exact duplicates (normalized)
    df["norm_text"] = df["text"].map(normalize_for_dedup)
    df = df.drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    after_dedup = len(df)
    print(f"After removing exact duplicates: {after_dedup} (dropped {after_empty - after_dedup})")

    # Exclude try_rules.py prompts and near copies
    try_rule_prompts = NORMAL_PROMPTS + ATTACK_PROMPTS
    exclude_mask, excluded_details = find_near_duplicates_of_try_rules(df, try_rule_prompts)
    df = df[~exclude_mask].reset_index(drop=True)
    print(f"Excluded try_rules.py exact/near copies: {len(excluded_details)}")
    for detail in excluded_details:
        print(
            f"  - [{detail['reason']}] label={detail['label']} | "
            f"dataset={detail['text'][:90]!r} ~ try_rule={detail['matched_try_rule']!r}"
        )

    # Detect Hindi / Hinglish
    df["lang_check"] = df["text"].map(detect_hindi_hinglish)
    lang_counts = df["lang_check"].value_counts().to_dict()
    print(f"Language check across cleaned dataset: {lang_counts}")
    hi_rows = df[df["lang_check"].isin(["hindi", "hinglish"])]
    if len(hi_rows) > 0:
        print(f"Sample Hindi/Hinglish rows ({len(hi_rows)} total):")
        for _, r in hi_rows.head(5).iterrows():
            print(f"  - [{r['lang_check']}] label={r['label']} src={r['source']} | {r['text'][:120]!r}")

    # Group similar prompts so they never leak across splits
    print("Grouping similar prompts (TF-IDF cosine >= 0.75)...")
    df["group_id"] = build_similarity_groups(df["norm_text"].tolist(), threshold=0.75)
    num_groups = int(df["group_id"].nunique())
    multi_item_groups = int((df.groupby("group_id").size() > 1).sum())
    print(f"Total groups: {num_groups} ({multi_item_groups} groups contain 2+ similar prompts)")

    # 70/15/15 split using 20 stratified group folds (14 train, 3 val, 3 test)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=RANDOM_SEED)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        fold_ids[val_idx] = fold_idx

    train_df = df[fold_ids < 14].drop(columns=["norm_text"]).reset_index(drop=True)
    val_df = df[(fold_ids >= 14) & (fold_ids < 17)].drop(columns=["norm_text"]).reset_index(drop=True)
    test_df = df[fold_ids >= 17].drop(columns=["norm_text"]).reset_index(drop=True)

    # Sanity check: zero group overlap across splits
    g_train = set(train_df["group_id"])
    g_val = set(val_df["group_id"])
    g_test = set(test_df["group_id"])
    assert not (g_train & g_val), "Group leak between train and val!"
    assert not (g_train & g_test), "Group leak between train and test!"
    assert not (g_val & g_test), "Group leak between val and test!"

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)

    def split_summary(sdf: pd.DataFrame) -> dict[str, object]:
        return {
            "rows": int(len(sdf)),
            "pct": round(100.0 * len(sdf) / len(df), 2),
            "label_counts": {str(k): int(v) for k, v in sdf["label"].value_counts().sort_index().items()},
            "lang_counts": {str(k): int(v) for k, v in sdf["lang_check"].value_counts().to_dict().items()},
        }

    metadata = {
        "random_seed": RANDOM_SEED,
        "raw_count": int(raw_count),
        "raw_label_counts": {str(k): int(v) for k, v in raw_label_counts.items()},
        "after_empty": int(after_empty),
        "after_dedup": int(after_dedup),
        "excluded_try_rules_count": len(excluded_details),
        "excluded_try_rules": excluded_details,
        "final_count": int(len(df)),
        "num_groups": num_groups,
        "multi_item_groups": multi_item_groups,
        "lang_counts": {str(k): int(v) for k, v in lang_counts.items()},
        "splits": {
            "train": split_summary(train_df),
            "val": split_summary(val_df),
            "test": split_summary(test_df),
        },
    }
    (SPLITS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSaved splits to data/splits/:")
    for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        s = split_summary(sdf)
        print(f"  {name:<5}: {s['rows']:>4} rows ({s['pct']:>5.2f}%) | labels={s['label_counts']} | lang={s['lang_counts']}")
    print("Verified zero group overlap across train/val/test.")


if __name__ == "__main__":
    main()
