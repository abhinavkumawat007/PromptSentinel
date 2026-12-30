"""Prepare PromptSentinel v6 datasets from data/raw/ + existing train/val splits.

Does NOT train any model and does NOT modify any original files.
Outputs:
  - data/v6/train_v6.csv  (columns: text,label,source; balanced, up to 30,000 rows)
  - data/v6/val_v6.csv    (columns: text,label,source)
  - data/v6/metadata.json
  - data/v6/sample_30_per_source.md
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "v6"
RANDOM_SEED = 42
MAX_TRAIN_ROWS = 30_000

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


def detect_lang(text: str, provided_lang: str | None = None) -> str:
    if provided_lang and str(provided_lang).strip() and str(provided_lang).lower() != "nan":
        return str(provided_lang).strip().lower()
    if DEVANAGARI_RE.search(text):
        return "hindi"
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if len(tokens & HINGLISH_WORDS) >= 2:
        return "hinglish"
    return "en"


def is_trustairlab(src: str) -> bool:
    s = str(src).lower()
    return "trustailab" in s or "trustairlab" in s


def load_test_norm_sets() -> dict[str, set[str]]:
    test_files = {
        "shieldlm_test": (RAW_DIR / "shieldlm_test.csv", "text"),
        "craftloop_test": (RAW_DIR / "craftloop_test.csv", "text"),
        "splits_test": (ROOT / "data" / "splits" / "test.csv", "text"),
        "hinglish_test": (ROOT / "data" / "hinglish" / "hinglish_test.csv", "text"),
        "final_test": (ROOT / "data" / "hinglish" / "final_test.csv", "text"),
    }
    sets: dict[str, set[str]] = {}
    for name, (path, col) in test_files.items():
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            sets[name] = {norm(t) for t in df[col].fillna("").astype(str) if str(t).strip()}
        else:
            sets[name] = set()
    return sets


def load_existing_split(split: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    if split == "train":
        files = [
            (ROOT / "data" / "hinglish" / "hinglish_train_ai.csv", True),
            (ROOT / "data" / "v5" / "normal_v5_train_ai.csv", True),
            (ROOT / "data" / "splits" / "train.csv", False),
        ]
    else:
        files = [
            (ROOT / "data" / "hinglish" / "hinglish_val_ai.csv", True),
            (ROOT / "data" / "v5" / "normal_v5_val_ai.csv", True),
            (ROOT / "data" / "splits" / "val.csv", False),
        ]

    for path, is_priority_hinglish in files:
        df = pd.read_csv(path, low_memory=False)
        lang_col = df["language"] if "language" in df.columns else None
        out = pd.DataFrame(
            {
                "text": df["text"].fillna("").astype(str),
                "label": df["label"].astype(int),
                "source": df["source"].fillna(path.stem).astype(str),
                "lang": [
                    detect_lang(t, l if lang_col is not None else ("hinglish" if "hinglish_train" in path.name or "hinglish_val" in path.name else None))
                    for t, l in zip(df["text"].fillna("").astype(str), lang_col if lang_col is not None else [None] * len(df))
                ],
                "keep_all": bool(is_priority_hinglish or path.parent.name == "splits"),
            }
        )
        parts.append(out)

    return pd.concat(parts, ignore_index=True)


def load_shieldlm(path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path, low_memory=False)
    trust_mask = df["source"].fillna("").map(is_trustairlab)
    removed_trust = int(trust_mask.sum())
    df = df[~trust_mask].copy()
    out = pd.DataFrame(
        {
            "text": df["text"].fillna("").astype(str),
            "label": df["label_binary"].astype(int),
            "source": "shieldlm:" + df["source"].fillna("unknown").astype(str),
            "lang": [
                detect_lang(t, l)
                for t, l in zip(df["text"].fillna("").astype(str), df["language"].fillna("").astype(str))
            ],
            "keep_all": False,
        }
    )
    return out, removed_trust


def main() -> None:
    stats: dict[str, object] = {"random_seed": RANDOM_SEED, "removed": {}}

    # 1. Load test files strictly for leak removal (never used in train/val!)
    test_sets = load_test_norm_sets()
    all_test_norms: set[str] = set()
    for s in test_sets.values():
        all_test_norms |= s
    stats["test_file_counts"] = {k: len(v) for k, v in test_sets.items()}

    # 2. Load Craftloop train and reserve stratified 10% for validation
    cl_raw = pd.read_csv(RAW_DIR / "craftloop_train.csv", low_memory=False)
    cl_raw["text"] = cl_raw["text"].fillna("").astype(str)
    cl_raw["label"] = cl_raw["label"].astype(int)
    cl_tr_parts, cl_va_parts = [], []
    for _, grp in cl_raw.groupby("label", sort=True):
        shuffled = grp.sample(frac=1.0, random_state=RANDOM_SEED)
        n_val = max(1, int(round(len(shuffled) * 0.10)))
        cl_va_parts.append(shuffled.iloc[:n_val])
        cl_tr_parts.append(shuffled.iloc[n_val:])
    cl_tr = pd.concat(cl_tr_parts, ignore_index=True)
    cl_va = pd.concat(cl_va_parts, ignore_index=True)
    cl_tr_df = pd.DataFrame(
        {
            "text": cl_tr["text"].values,
            "label": cl_tr["label"].values,
            "source": "craftloop",
            "lang": [detect_lang(t) for t in cl_tr["text"].values],
            "keep_all": True,
        }
    )
    cl_va_df = pd.DataFrame(
        {
            "text": cl_va["text"].values,
            "label": cl_va["label"].values,
            "source": "craftloop",
            "lang": [detect_lang(t) for t in cl_va["text"].values],
            "keep_all": True,
        }
    )

    # 3. Load existing train/val + ShieldLM (excluding TrustAIRLab / trustailab)
    existing_tr = load_existing_split("train")
    existing_va = load_existing_split("val")
    slm_tr, removed_trust_tr = load_shieldlm(RAW_DIR / "shieldlm_train.csv")
    slm_va, removed_trust_va = load_shieldlm(RAW_DIR / "shieldlm_validation.csv")

    stats["removed"]["trustairlab_shieldlm_train"] = removed_trust_tr
    stats["removed"]["trustairlab_shieldlm_val"] = removed_trust_va

    # Concatenate with priority order: existing Hinglish/v5/splits -> Craftloop -> ShieldLM
    raw_train = pd.concat([existing_tr, cl_tr_df, slm_tr], ignore_index=True)
    raw_val = pd.concat([existing_va, cl_va_df, slm_va], ignore_index=True)

    # 4. Drop empty rows
    def drop_empty(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        mask = df["text"].str.strip() != ""
        return df[mask].copy().reset_index(drop=True), int((~mask).sum())

    raw_train, empty_tr = drop_empty(raw_train)
    raw_val, empty_va = drop_empty(raw_val)
    stats["removed"]["empty_train"] = empty_tr
    stats["removed"]["empty_val"] = empty_va

    # 5. Deduplicate within train and within val (normalized text, keep first = priority order)
    raw_train["norm"] = raw_train["text"].map(norm)
    raw_val["norm"] = raw_val["text"].map(norm)

    before_dup_tr = len(raw_train)
    raw_train = raw_train.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    stats["removed"]["duplicates_train"] = int(before_dup_tr - len(raw_train))

    before_dup_va = len(raw_val)
    raw_val = raw_val.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    stats["removed"]["duplicates_val"] = int(before_dup_va - len(raw_val))

    # 6. Remove from train & val anything matching ANY test file
    def remove_test_leaks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        per_file: dict[str, int] = {}
        for tname, tset in test_sets.items():
            per_file[tname] = int(df["norm"].isin(tset).sum())
        leak_mask = df["norm"].isin(all_test_norms)
        per_file["total_unique_removed"] = int(leak_mask.sum())
        return df[~leak_mask].copy().reset_index(drop=True), per_file

    raw_train, leaks_tr = remove_test_leaks(raw_train)
    raw_val, leaks_va = remove_test_leaks(raw_val)
    stats["removed"]["test_leaks_train"] = leaks_tr
    stats["removed"]["test_leaks_val"] = leaks_va

    # 7. Ensure zero overlap between train and val (drop matching rows from val)
    train_norms = set(raw_train["norm"])
    tr_val_overlap = raw_val["norm"].isin(train_norms)
    stats["removed"]["val_matching_train"] = int(tr_val_overlap.sum())
    raw_val = raw_val[~tr_val_overlap].copy().reset_index(drop=True)

    # 8. Build balanced training sample of up to 30,000 rows,
    # keeping ALL Craftloop and existing train rows (incl. all existing Hinglish).
    must_keep = raw_train[raw_train["keep_all"]].copy()
    pool = raw_train[~raw_train["keep_all"]].copy()

    rng = np.random.default_rng(RANDOM_SEED)
    keep_0 = int((must_keep["label"] == 0).sum())
    keep_1 = int((must_keep["label"] == 1).sum())

    pool_0 = pool[pool["label"] == 0]
    pool_1 = pool[pool["label"] == 1]

    # Target equal counts per class up to MAX_TRAIN_ROWS // 2 (15,000 per class)
    target_per_class = min(
        MAX_TRAIN_ROWS // 2,
        keep_0 + len(pool_0),
        keep_1 + len(pool_1),
    )
    need_0 = max(0, target_per_class - keep_0)
    need_1 = max(0, target_per_class - keep_1)

    sample_0 = pool_0.sample(n=need_0, random_state=RANDOM_SEED) if need_0 > 0 else pool_0.iloc[0:0]
    sample_1 = pool_1.sample(n=need_1, random_state=RANDOM_SEED) if need_1 > 0 else pool_1.iloc[0:0]

    train_final = (
        pd.concat([must_keep, sample_0, sample_1], ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    val_final = raw_val.reset_index(drop=True)

    stats["pool_before_balancing"] = {
        "train_total": int(len(raw_train)),
        "train_must_keep": int(len(must_keep)),
        "train_must_keep_labels": {str(k): int(v) for k, v in must_keep["label"].value_counts().sort_index().items()},
        "train_shieldlm_pool_labels": {str(k): int(v) for k, v in pool["label"].value_counts().sort_index().items()},
    }
    stats["train_final"] = {
        "rows": int(len(train_final)),
        "label_counts": {str(k): int(v) for k, v in train_final["label"].value_counts().sort_index().items()},
        "source_counts": {str(k): int(v) for k, v in train_final["source"].value_counts().items()},
        "lang_counts": {str(k): int(v) for k, v in train_final["lang"].value_counts().items()},
    }
    stats["val_final"] = {
        "rows": int(len(val_final)),
        "label_counts": {str(k): int(v) for k, v in val_final["label"].value_counts().sort_index().items()},
        "source_counts": {str(k): int(v) for k, v in val_final["source"].value_counts().items()},
        "lang_counts": {str(k): int(v) for k, v in val_final["lang"].value_counts().items()},
    }

    # Verify zero leak between final train, final val, and all test sets
    assert not (set(train_final["norm"]) & set(val_final["norm"])), "Leak between train and val!"
    assert not (set(train_final["norm"]) & all_test_norms), "Leak between train and test!"
    assert not (set(val_final["norm"]) & all_test_norms), "Leak between val and test!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_final[["text", "label", "source"]].to_csv(OUT_DIR / "train_v6.csv", index=False)
    val_final[["text", "label", "source"]].to_csv(OUT_DIR / "val_v6.csv", index=False)
    (OUT_DIR / "metadata.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Save 30 random rows per source (from train_final) for review
    sample_lines = ["# PromptSentinel v6 — Up to 30 Random Rows per Source (`train_v6.csv`)", ""]
    for src, grp in train_final.groupby("source", sort=True):
        k = min(30, len(grp))
        samp = grp.sample(n=k, random_state=RANDOM_SEED)
        sample_lines.append(f"## `{src}` (showing {k} of {len(grp)} rows)")
        sample_lines.append("")
        sample_lines.append("| label | lang | text |")
        sample_lines.append("| ---: | --- | --- |")
        for _, r in samp.iterrows():
            clean_t = str(r["text"]).replace("\n", " ").replace("|", "\\|")[:140]
            sample_lines.append(f"| {int(r['label'])} | {r['lang']} | {clean_t} |")
        sample_lines.append("")
    (OUT_DIR / "sample_30_per_source.md").write_text("\n".join(sample_lines), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"\nSaved:\n  - data/v6/train_v6.csv ({len(train_final)} rows)\n  - data/v6/val_v6.csv ({len(val_final)} rows)\n  - data/v6/metadata.json\n  - data/v6/sample_30_per_source.md")
    print("Verified zero overlap between train, val, and ALL test files.")


if __name__ == "__main__":
    main()
