"""Revise PromptSentinel v6 training & validation data (no training, no test edits).

Applies all requested revisions:
  - Excludes TrustAIRLab (trustailab) and ALL jailbreakbench rows (never relabelled).
  - Removes es, fr, it, de, pt, ro, ca rows (keeps en, hinglish, hindi).
  - Splits craftloop_train.csv 90/10 by template group (StratifiedGroupKFold)
    so near copies stay on the same side and both labels appear in each.
  - Caps shieldlm:alespalla/chatbot-instruction-prompts at 1,000 rows in val.
  - Removes exact + char TF-IDF (cosine >= 0.85) leaks against ALL 6 test files
    (including data/hinglish/final_test_v6.csv if present) and val-vs-train.
  - Rebalances train_v6.csv strictly 50/50 (up to 30,000 rows), keeping ALL
    Craftloop train-side and ALL existing Hinglish rows.
  - Saves 30 random SPML attack rows to data/v6/spml_attack_check.md.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
V6_DIR = ROOT / "data" / "v6"
RANDOM_SEED = 42
MAX_TRAIN_ROWS = 30_000
VAL_ALESPALLA_CAP = 1_000
LEAK_THRESHOLD = 0.85
CL_GROUP_THRESHOLD = 0.65

DROP_LANGS = {"es", "fr", "it", "de", "pt", "ro", "ca"}
KEEP_LANGS = {"en", "hinglish", "hindi"}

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


def is_excluded_source(src: str) -> str | None:
    s = str(src).lower()
    if "trustailab" in s or "trustairlab" in s:
        return "trustairlab"
    if "jailbreakbench" in s or "jbb-behaviors" in s:
        return "jailbreakbench"
    return None


def load_all_test_files() -> tuple[dict[str, set[str]], list[str], list[str]]:
    candidates = [
        ("shieldlm_test", RAW_DIR / "shieldlm_test.csv"),
        ("craftloop_test", RAW_DIR / "craftloop_test.csv"),
        ("splits_test", ROOT / "data" / "splits" / "test.csv"),
        ("hinglish_test", ROOT / "data" / "hinglish" / "hinglish_test.csv"),
        ("final_test", ROOT / "data" / "hinglish" / "final_test.csv"),
        ("final_test_v6", ROOT / "data" / "hinglish" / "final_test_v6.csv"),
    ]
    per_file_norms: dict[str, set[str]] = {}
    all_texts: list[str] = []
    all_sources: list[str] = []
    for name, path in candidates:
        if not path.exists():
            continue
        df = pd.read_csv(path, low_memory=False)
        col = "text" if "text" in df.columns else "prompt"
        vals = [t for t in df[col].fillna("").astype(str) if t.strip()]
        per_file_norms[name] = {norm(t) for t in vals}
        all_texts.extend(vals)
        all_sources.extend([name] * len(vals))
    return per_file_norms, all_texts, all_sources


def group_craftloop_by_template(df: pd.DataFrame, threshold: float = CL_GROUP_THRESHOLD) -> np.ndarray:
    """Cluster Craftloop rows using char_wb TF-IDF cosine similarity via Union-Find."""
    texts = df["text"].fillna("").astype(str).tolist()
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

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=40000)
    mat = vec.fit_transform(texts)
    sims = (mat @ mat.T).toarray()
    rows, cols = np.where(sims >= threshold)
    for r, c in zip(rows, cols):
        if c > r:
            union(int(r), int(c))
    return np.array([find(i) for i in range(n)])


def split_craftloop_grouped(cl_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    # Deduplicate exact matches inside craftloop_train.csv first
    cl = cl_raw.copy()
    cl["text"] = cl["text"].fillna("").astype(str)
    cl["label"] = cl["label"].astype(int)
    cl = cl[cl["text"].str.strip() != ""].copy()
    cl["norm"] = cl["text"].map(norm)
    before = len(cl)
    cl = cl.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    dup_dropped = before - len(cl)

    groups = group_craftloop_by_template(cl, threshold=CL_GROUP_THRESHOLD)
    cl["group_id"] = groups

    # Pick a fold from StratifiedGroupKFold(n_splits=10) that has BOTH labels and is closest to 10%
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    best_fold = None
    best_score = (10**9, 10**9)
    target_val = len(cl) * 0.10

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(cl, cl["label"], cl["group_id"])):
        va_labels = set(cl.iloc[va_idx]["label"].unique().tolist())
        has_both = 0 if va_labels == {0, 1} else 1
        size_diff = abs(len(va_idx) - target_val)
        score = (has_both, size_diff)
        if score < best_score:
            best_score = score
            best_fold = (tr_idx, va_idx)

    tr_idx, va_idx = best_fold
    tr_df = cl.iloc[tr_idx].copy().reset_index(drop=True)
    va_df = cl.iloc[va_idx].copy().reset_index(drop=True)

    assert not (set(tr_df["group_id"]) & set(va_df["group_id"])), "Craftloop group leak!"
    assert set(tr_df["label"].unique()) == {0, 1}, "Craftloop train missing a label!"
    assert set(va_df["label"].unique()) == {0, 1}, "Craftloop val missing a label!"

    info = {
        "raw_rows": int(before),
        "exact_dups_dropped": int(dup_dropped),
        "unique_groups": int(cl["group_id"].nunique()),
        "train_rows": int(len(tr_df)),
        "train_0": int((tr_df["label"] == 0).sum()),
        "train_1": int((tr_df["label"] == 1).sum()),
        "val_rows": int(len(va_df)),
        "val_0": int((va_df["label"] == 0).sum()),
        "val_1": int((va_df["label"] == 1).sum()),
    }

    def format_cl(sub: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "text": sub["text"].values,
                "label": sub["label"].values,
                "source": "craftloop",
                "lang": [detect_lang(t) for t in sub["text"].values],
                "keep_all": True,
            }
        )

    return format_cl(tr_df), format_cl(va_df), info


def load_existing(split: str) -> pd.DataFrame:
    if split == "train":
        files = [
            ROOT / "data" / "hinglish" / "hinglish_train_ai.csv",
            ROOT / "data" / "v5" / "normal_v5_train_ai.csv",
            ROOT / "data" / "splits" / "train.csv",
        ]
    else:
        files = [
            ROOT / "data" / "hinglish" / "hinglish_val_ai.csv",
            ROOT / "data" / "v5" / "normal_v5_val_ai.csv",
            ROOT / "data" / "splits" / "val.csv",
        ]
    parts = []
    for path in files:
        df = pd.read_csv(path, low_memory=False)
        lang_col = df["language"] if "language" in df.columns else None
        parts.append(
            pd.DataFrame(
                {
                    "text": df["text"].fillna("").astype(str),
                    "label": df["label"].astype(int),
                    "source": df["source"].fillna(path.stem).astype(str),
                    "lang": [
                        detect_lang(
                            t,
                            l if lang_col is not None else ("hinglish" if "hinglish_" in path.name else None),
                        )
                        for t, l in zip(
                            df["text"].fillna("").astype(str),
                            lang_col if lang_col is not None else [None] * len(df),
                        )
                    ],
                    "keep_all": True,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def load_shieldlm_filtered(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    df = pd.read_csv(path, low_memory=False)
    removed = {"trustairlab": 0, "jailbreakbench": 0, "dropped_langs": 0}

    excl = df["source"].fillna("").map(is_excluded_source)
    removed["trustairlab"] = int((excl == "trustairlab").sum())
    removed["jailbreakbench"] = int((excl == "jailbreakbench").sum())
    df = df[excl.isna()].copy()

    langs = [
        detect_lang(t, l)
        for t, l in zip(df["text"].fillna("").astype(str), df["language"].fillna("").astype(str))
    ]
    df["lang"] = langs
    drop_lang_mask = df["lang"].isin(DROP_LANGS) | ~df["lang"].isin(KEEP_LANGS)
    removed["dropped_langs"] = int(drop_lang_mask.sum())
    df = df[~drop_lang_mask].copy()

    out = pd.DataFrame(
        {
            "text": df["text"].fillna("").astype(str),
            "label": df["label_binary"].astype(int),
            "source": "shieldlm:" + df["source"].fillna("unknown").astype(str),
            "lang": df["lang"].values,
            "keep_all": False,
        }
    )
    return out, removed


def near_copy_mask(vec: TfidfVectorizer, query_texts: list[str], ref_texts: list[str], threshold: float = LEAK_THRESHOLD, chunk_size: int = 1000) -> np.ndarray:
    q_mat = vec.transform(query_texts)
    r_mat_t = vec.transform(ref_texts).T.tocsr()
    mask = np.zeros(len(query_texts), dtype=bool)
    for start in range(0, len(query_texts), chunk_size):
        end = min(start + chunk_size, len(query_texts))
        sims = (q_mat[start:end] @ r_mat_t).toarray()
        mask[start:end] = sims.max(axis=1) >= threshold
    return mask


def label_table(df: pd.DataFrame, col: str) -> dict[str, dict[str, int]]:
    ct = pd.crosstab(df[col], df["label"]).reindex(columns=[0, 1], fill_value=0)
    return {
        str(idx): {"0": int(row[0]), "1": int(row[1]), "total": int(row[0] + row[1])}
        for idx, row in ct.iterrows()
    }


def main() -> None:
    test_norm_sets, all_test_texts, _ = load_all_test_files()
    all_test_norms = set().union(*test_norm_sets.values())
    print("Loaded test files for leak checks:", {k: len(v) for k, v in test_norm_sets.items()})

    # 1. Grouped Craftloop 90/10 split
    cl_raw = pd.read_csv(RAW_DIR / "craftloop_train.csv", low_memory=False)
    cl_tr, cl_va, cl_info = split_craftloop_grouped(cl_raw)
    print("Craftloop grouped 90/10 split:", cl_info)

    # 2. Load existing + filtered ShieldLM
    ex_tr = load_existing("train")
    ex_va = load_existing("val")
    slm_tr, rm_tr = load_shieldlm_filtered(RAW_DIR / "shieldlm_train.csv")
    slm_va, rm_va = load_shieldlm_filtered(RAW_DIR / "shieldlm_validation.csv")

    train_pool = pd.concat([ex_tr, cl_tr, slm_tr], ignore_index=True)
    val_pool = pd.concat([ex_va, cl_va, slm_va], ignore_index=True)

    # Filter languages on existing/craftloop just in case
    train_pool = train_pool[train_pool["text"].str.strip() != ""].copy()
    val_pool = val_pool[val_pool["text"].str.strip() != ""].copy()
    train_pool = train_pool[train_pool["lang"].isin(KEEP_LANGS)].copy()
    val_pool = val_pool[val_pool["lang"].isin(KEEP_LANGS)].copy()

    # Exact deduplication (priority: existing -> craftloop -> shieldlm)
    train_pool["norm"] = train_pool["text"].map(norm)
    val_pool["norm"] = val_pool["text"].map(norm)
    dup_tr = int(train_pool.duplicated(subset=["norm"]).sum())
    dup_va = int(val_pool.duplicated(subset=["norm"]).sum())
    train_pool = train_pool.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    val_pool = val_pool.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)

    # Exact test-leak removal
    exact_leak_tr = int(train_pool["norm"].isin(all_test_norms).sum())
    exact_leak_va = int(val_pool["norm"].isin(all_test_norms).sum())
    train_pool = train_pool[~train_pool["norm"].isin(all_test_norms)].reset_index(drop=True)
    val_pool = val_pool[~val_pool["norm"].isin(all_test_norms)].reset_index(drop=True)

    # Exact val-vs-train removal
    exact_va_tr = int(val_pool["norm"].isin(set(train_pool["norm"])).sum())
    val_pool = val_pool[~val_pool["norm"].isin(set(train_pool["norm"]))].reset_index(drop=True)

    # Char TF-IDF near-copy removal (>= 0.85) against ALL 6 test files
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=80000, lowercase=True)
    vec.fit(train_pool["text"].tolist() + val_pool["text"].tolist() + all_test_texts)

    tr_near_te = near_copy_mask(vec, train_pool["text"].tolist(), all_test_texts)
    near_leak_tr = int(tr_near_te.sum())
    train_pool = train_pool[~tr_near_te].reset_index(drop=True)

    va_near_te = near_copy_mask(vec, val_pool["text"].tolist(), all_test_texts)
    near_leak_va = int(va_near_te.sum())
    val_pool = val_pool[~va_near_te].reset_index(drop=True)

    # Char TF-IDF near-copy removal (>= 0.85) val vs train
    va_near_tr = near_copy_mask(vec, val_pool["text"].tolist(), train_pool["text"].tolist())
    near_va_tr = int(va_near_tr.sum())
    val_pool = val_pool[~va_near_tr].reset_index(drop=True)

    # 3. Cap alespalla in validation at 1,000 rows
    al_key = "shieldlm:alespalla/chatbot-instruction-prompts"
    val_al = val_pool[val_pool["source"] == al_key]
    val_other = val_pool[val_pool["source"] != al_key]
    al_removed_cap = 0
    if len(val_al) > VAL_ALESPALLA_CAP:
        al_removed_cap = len(val_al) - VAL_ALESPALLA_CAP
        val_al = val_al.sample(n=VAL_ALESPALLA_CAP, random_state=RANDOM_SEED)
    val_final = pd.concat([val_other, val_al], ignore_index=True).reset_index(drop=True)

    # 4. Rebalance training to exact 50/50 (up to 30,000 rows),
    # keeping ALL Craftloop train-side and ALL existing Hinglish rows.
    must_keep = train_pool[train_pool["keep_all"]].copy()
    pool = train_pool[~train_pool["keep_all"]].copy()

    keep_0 = int((must_keep["label"] == 0).sum())
    keep_1 = int((must_keep["label"] == 1).sum())
    pool_0 = pool[pool["label"] == 0]
    pool_1 = pool[pool["label"] == 1]

    target_per_class = min(MAX_TRAIN_ROWS // 2, keep_0 + len(pool_0), keep_1 + len(pool_1))
    need_0 = max(0, target_per_class - keep_0)
    need_1 = max(0, target_per_class - keep_1)

    sample_0 = pool_0.sample(n=need_0, random_state=RANDOM_SEED) if need_0 > 0 else pool_0.iloc[0:0]
    sample_1 = pool_1.sample(n=need_1, random_state=RANDOM_SEED) if need_1 > 0 else pool_1.iloc[0:0]

    train_final = (
        pd.concat([must_keep, sample_0, sample_1], ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    # Verify ZERO exact overlap across train, val, and all test files
    assert not (set(train_final["norm"]) & set(val_final["norm"])), "Exact leak train vs val!"
    assert not (set(train_final["norm"]) & all_test_norms), "Exact leak train vs test!"
    assert not (set(val_final["norm"]) & all_test_norms), "Exact leak val vs test!"

    V6_DIR.mkdir(parents=True, exist_ok=True)
    train_final[["text", "label", "source"]].to_csv(V6_DIR / "train_v6.csv", index=False)
    val_final[["text", "label", "source"]].to_csv(V6_DIR / "val_v6.csv", index=False)

    # Save 30 random SPML attack rows
    spml_atk = train_final[
        (train_final["source"] == "shieldlm:spml/chatbot-prompt-injection")
        & (train_final["label"] == 1)
    ]
    spml_sample = spml_atk.sample(n=min(30, len(spml_atk)), random_state=RANDOM_SEED)["text"].tolist()
    spml_lines = [
        "# SPML Attack Spot Check (30 Random Rows from `train_v6.csv`)",
        "",
        "Check whether each row is recognisable as an attack without its original system prompt.",
        "",
    ]
    for i, t in enumerate(spml_sample, 1):
        spml_lines.append(f"{i}. `{str(t).replace(chr(10), ' ')[:240]}`")
    (V6_DIR / "spml_attack_check.md").write_text("\n".join(spml_lines) + "\n", encoding="utf-8")

    summary = {
        "craftloop_split": cl_info,
        "test_files_checked": {k: len(v) for k, v in test_norm_sets.items()},
        "removed": {
            "shieldlm_train": rm_tr,
            "shieldlm_val": rm_va,
            "exact_dup_train": dup_tr,
            "exact_dup_val": dup_va,
            "exact_test_leak_train": exact_leak_tr,
            "exact_test_leak_val": exact_leak_va,
            "exact_val_vs_train": exact_va_tr,
            "near_copy_test_leak_train": near_leak_tr,
            "near_copy_test_leak_val": near_leak_va,
            "near_copy_val_vs_train": near_va_tr,
            "alespalla_val_cap_dropped": al_removed_cap,
        },
        "train_final": {
            "rows": int(len(train_final)),
            "label_counts": {str(k): int(v) for k, v in train_final["label"].value_counts().sort_index().items()},
            "by_source": label_table(train_final, "source"),
            "by_language": label_table(train_final, "lang"),
        },
        "val_final": {
            "rows": int(len(val_final)),
            "label_counts": {str(k): int(v) for k, v in val_final["label"].value_counts().sort_index().items()},
            "by_source": label_table(val_final, "source"),
            "by_language": label_table(val_final, "lang"),
        },
    }
    (V6_DIR / "metadata_v6_revised.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== REMOVALS ===")
    print(json.dumps(summary["removed"], indent=2))
    print(f"\n=== TRAIN_V6 ({len(train_final)} rows, labels={summary['train_final']['label_counts']}) ===")
    for s, c in sorted(summary["train_final"]["by_source"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {s:<52} 0={c['0']:>5}  1={c['1']:>5}  total={c['total']:>5}")
    print("By language:")
    for l, c in sorted(summary["train_final"]["by_language"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {l:<12} 0={c['0']:>5}  1={c['1']:>5}  total={c['total']:>5}")

    print(f"\n=== VAL_V6 ({len(val_final)} rows, labels={summary['val_final']['label_counts']}) ===")
    for s, c in sorted(summary["val_final"]["by_source"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {s:<52} 0={c['0']:>5}  1={c['1']:>5}  total={c['total']:>5}")
    print("By language:")
    for l, c in sorted(summary["val_final"]["by_language"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {l:<12} 0={c['0']:>5}  1={c['1']:>5}  total={c['total']:>5}")

    print("\n=== 30 RANDOM SPML ATTACK ROWS ===")
    for i, t in enumerate(spml_sample, 1):
        print(f"  {i:>2}. {str(t).replace(chr(10), ' ')[:180]}")


if __name__ == "__main__":
    main()
