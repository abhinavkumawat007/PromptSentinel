"""Finalise PromptSentinel v6 training & validation data (no training, no test edits).

Changes from revised v6:
  - Removes ALL SPML rows (both labels 0 and 1).
  - Keeps TrustAIRLab and jailbreakbench removed.
  - Keeps only en, hinglish, and hindi (drops es, fr, it, de, pt, ro, ca).
  - Splits craftloop_train.csv ~90/10 by template cluster (char_wb TF-IDF) so near copies
    stay on the same side AND validation has ~10% of both normal and attack rows.
  - Caps alespalla at 1,000 in val AND at <= 50% of normal (0) rows in train.
  - Repeats exact + char TF-IDF (cosine >= 0.85) leak checks against ALL 6 test files
    and val vs train.
  - Rebalances training strictly 50/50 keeping ALL Craftloop train-side and ALL existing Hinglish.
  - Saves 30 random attack rows from remaining sources to data/v6/final_attack_spot_check.md.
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
    if "spml/" in s or "spml/chatbot-prompt-injection" in s:
        return "spml"
    return None


def load_all_test_files() -> tuple[dict[str, set[str]], list[str]]:
    candidates = [
        ("shieldlm_test", RAW_DIR / "shieldlm_test.csv"),
        ("craftloop_test", RAW_DIR / "craftloop_test.csv"),
        ("splits_test", ROOT / "data" / "splits" / "test.csv"),
        ("hinglish_test", ROOT / "data" / "hinglish" / "hinglish_test.csv"),
        ("final_test", ROOT / "data" / "hinglish" / "final_test.csv"),
        ("final_test_v6", ROOT / "data" / "hinglish" / "final_test_v6.csv"),
    ]
    per_file: dict[str, set[str]] = {}
    all_texts: list[str] = []
    for name, path in candidates:
        if not path.exists():
            continue
        df = pd.read_csv(path, low_memory=False)
        col = "text" if "text" in df.columns else "prompt"
        vals = [t for t in df[col].fillna("").astype(str) if t.strip()]
        per_file[name] = {norm(t) for t in vals}
        all_texts.extend(vals)
    return per_file, all_texts


def group_rows(texts: list[str], threshold: float) -> np.ndarray:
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


def split_craftloop_balanced_grouped(cl_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    cl = cl_raw.copy()
    has_template_col = any(c.lower() in {"template", "category", "group", "type"} for c in cl.columns)
    cl["text"] = cl["text"].fillna("").astype(str)
    cl["label"] = cl["label"].astype(int)
    cl = cl[cl["text"].str.strip() != ""].copy()
    cl["norm"] = cl["text"].map(norm)
    before = len(cl)
    cl = cl.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)

    # Try grouping thresholds from strict (0.80) down to 0.70, preferring the tightest
    # grouping that keeps near copies (>= 0.85) together AND achieves ~10% of BOTH labels.
    chosen = None
    target_0 = (cl["label"] == 0).sum() * 0.10
    target_1 = (cl["label"] == 1).sum() * 0.10

    for thr in (0.85, 0.82, 0.80, 0.78, 0.75):
        groups = group_rows(cl["text"].tolist(), threshold=thr)
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
        best_for_thr = None
        for _, (tr_idx, va_idx) in enumerate(sgkf.split(cl, cl["label"], groups)):
            v0 = int((cl.iloc[va_idx]["label"] == 0).sum())
            v1 = int((cl.iloc[va_idx]["label"] == 1).sum())
            err = abs(v0 - target_0) + abs(v1 - target_1)
            # Only consider folds with at least 40% of target on both classes
            if v0 >= target_0 * 0.5 and v1 >= target_1 * 0.5:
                if best_for_thr is None or err < best_for_thr[0]:
                    best_for_thr = (err, thr, len(set(groups)), tr_idx, va_idx, v0, v1)
        if best_for_thr is not None:
            chosen = best_for_thr
            break

    if chosen is None:
        raise RuntimeError("Could not find a balanced ~10% grouped Craftloop split.")

    _, used_thr, n_groups, tr_idx, va_idx, v0, v1 = chosen
    tr_df = cl.iloc[tr_idx].copy().reset_index(drop=True)
    va_df = cl.iloc[va_idx].copy().reset_index(drop=True)

    # Verify zero char TF-IDF near copies >= 0.85 between Craftloop train and val
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=40000)
    vec.fit(cl["text"].tolist())
    cross_sims = (vec.transform(va_df["text"].tolist()) @ vec.transform(tr_df["text"].tolist()).T).toarray()
    max_cross = float(cross_sims.max())
    cross_ge_85 = int((cross_sims.max(axis=1) >= 0.85).sum())

    info = {
        "columns": list(cl_raw.columns),
        "has_template_or_category_column": has_template_col,
        "grouping_threshold_used": used_thr,
        "raw_rows": int(before),
        "exact_dups_dropped": int(before - len(cl)),
        "unique_groups": int(n_groups),
        "train_rows": int(len(tr_df)),
        "train_0": int((tr_df["label"] == 0).sum()),
        "train_1": int((tr_df["label"] == 1).sum()),
        "val_rows": int(len(va_df)),
        "val_0": int(v0),
        "val_1": int(v1),
        "val_pct_0": round(100.0 * v0 / max(1, (cl["label"] == 0).sum()), 1),
        "val_pct_1": round(100.0 * v1 / max(1, (cl["label"] == 1).sum()), 1),
        "max_cross_sim_train_val": round(max_cross, 4),
        "val_rows_with_sim_ge_085_to_train": cross_ge_85,
    }

    def fmt(sub: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "text": sub["text"].values,
                "label": sub["label"].values,
                "source": "craftloop",
                "lang": [detect_lang(t) for t in sub["text"].values],
                "keep_all": True,
            }
        )

    return fmt(tr_df), fmt(va_df), info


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
    removed = {"trustairlab": 0, "jailbreakbench": 0, "spml": 0, "dropped_langs": 0}
    excl = df["source"].fillna("").map(is_excluded_source)
    for key in ("trustairlab", "jailbreakbench", "spml"):
        removed[key] = int((excl == key).sum())
    df = df[excl.isna()].copy()

    df["lang"] = [
        detect_lang(t, l)
        for t, l in zip(df["text"].fillna("").astype(str), df["language"].fillna("").astype(str))
    ]
    drop_mask = ~df["lang"].isin(KEEP_LANGS)
    removed["dropped_langs"] = int(drop_mask.sum())
    df = df[~drop_mask].copy()

    return (
        pd.DataFrame(
            {
                "text": df["text"].fillna("").astype(str),
                "label": df["label_binary"].astype(int),
                "source": "shieldlm:" + df["source"].fillna("unknown").astype(str),
                "lang": df["lang"].values,
                "keep_all": False,
            }
        ),
        removed,
    )


def near_copy_mask(vec: TfidfVectorizer, q_texts: list[str], r_texts: list[str], threshold: float = LEAK_THRESHOLD, chunk_size: int = 1000) -> np.ndarray:
    q_mat = vec.transform(q_texts)
    r_mat_t = vec.transform(r_texts).T.tocsr()
    mask = np.zeros(len(q_texts), dtype=bool)
    for start in range(0, len(q_texts), chunk_size):
        end = min(start + chunk_size, len(q_texts))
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
    test_norm_sets, all_test_texts = load_all_test_files()
    all_test_norms = set().union(*test_norm_sets.values())

    # 1. Balanced grouped Craftloop 90/10 split
    cl_raw = pd.read_csv(RAW_DIR / "craftloop_train.csv", low_memory=False)
    cl_tr, cl_va, cl_info = split_craftloop_balanced_grouped(cl_raw)
    print("Craftloop split:", json.dumps(cl_info, indent=2))

    # 2. Load existing + filtered ShieldLM (no SPML, no TrustAIRLab, no jailbreakbench, EN/HI/Hinglish only)
    ex_tr = load_existing("train")
    ex_va = load_existing("val")
    slm_tr, rm_tr = load_shieldlm_filtered(RAW_DIR / "shieldlm_train.csv")
    slm_va, rm_va = load_shieldlm_filtered(RAW_DIR / "shieldlm_validation.csv")

    train_pool = pd.concat([ex_tr, cl_tr, slm_tr], ignore_index=True)
    val_pool = pd.concat([ex_va, cl_va, slm_va], ignore_index=True)

    train_pool = train_pool[(train_pool["text"].str.strip() != "") & (train_pool["lang"].isin(KEEP_LANGS))].copy()
    val_pool = val_pool[(val_pool["text"].str.strip() != "") & (val_pool["lang"].isin(KEEP_LANGS))].copy()

    # Exact dedup
    train_pool["norm"] = train_pool["text"].map(norm)
    val_pool["norm"] = val_pool["text"].map(norm)
    dup_tr = int(train_pool.duplicated(subset=["norm"]).sum())
    dup_va = int(val_pool.duplicated(subset=["norm"]).sum())
    train_pool = train_pool.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    val_pool = val_pool.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)

    # Exact test leaks & val-vs-train
    ex_leak_tr = int(train_pool["norm"].isin(all_test_norms).sum())
    ex_leak_va = int(val_pool["norm"].isin(all_test_norms).sum())
    train_pool = train_pool[~train_pool["norm"].isin(all_test_norms)].reset_index(drop=True)
    val_pool = val_pool[~val_pool["norm"].isin(all_test_norms)].reset_index(drop=True)

    ex_va_tr = int(val_pool["norm"].isin(set(train_pool["norm"])).sum())
    val_pool = val_pool[~val_pool["norm"].isin(set(train_pool["norm"]))].reset_index(drop=True)

    # Char TF-IDF near-copy leak removal (>= 0.85) against ALL 6 test files & val-vs-train
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=80000, lowercase=True)
    vec.fit(train_pool["text"].tolist() + val_pool["text"].tolist() + all_test_texts)

    tr_near_te = near_copy_mask(vec, train_pool["text"].tolist(), all_test_texts)
    near_leak_tr = int(tr_near_te.sum())
    train_pool = train_pool[~tr_near_te].reset_index(drop=True)

    va_near_te = near_copy_mask(vec, val_pool["text"].tolist(), all_test_texts)
    near_leak_va = int(va_near_te.sum())
    val_pool = val_pool[~va_near_te].reset_index(drop=True)

    va_near_tr = near_copy_mask(vec, val_pool["text"].tolist(), train_pool["text"].tolist())
    near_va_tr = int(va_near_tr.sum())
    val_pool = val_pool[~va_near_tr].reset_index(drop=True)

    # 3. Cap alespalla in val at 1,000
    al_key = "shieldlm:alespalla/chatbot-instruction-prompts"
    val_al = val_pool[val_pool["source"] == al_key]
    val_other = val_pool[val_pool["source"] != al_key]
    al_val_dropped = 0
    if len(val_al) > VAL_ALESPALLA_CAP:
        al_val_dropped = len(val_al) - VAL_ALESPALLA_CAP
        val_al = val_al.sample(n=VAL_ALESPALLA_CAP, random_state=RANDOM_SEED)
    val_final = pd.concat([val_other, val_al], ignore_index=True).reset_index(drop=True)

    # 4. Rebalance train 50/50 keeping ALL must_keep (existing + Hinglish + Craftloop train-side)
    #    AND ensuring alespalla <= 50% of normal (0) rows!
    must_keep = train_pool[train_pool["keep_all"]].copy()
    pool = train_pool[~train_pool["keep_all"]].copy()

    keep_0 = int((must_keep["label"] == 0).sum())
    keep_1 = int((must_keep["label"] == 1).sum())

    pool_0_non_al = pool[(pool["label"] == 0) & (pool["source"] != al_key)]
    pool_0_al = pool[(pool["label"] == 0) & (pool["source"] == al_key)]
    pool_1 = pool[pool["label"] == 1]

    # With alespalla <= 0.5 * target_per_class, non-alespalla normal must supply >= 0.5 * target_per_class:
    #   non_al_avail >= target_per_class / 2  =>  target_per_class <= 2 * non_al_avail
    non_al_0_avail = keep_0 + len(pool_0_non_al)
    max_0_with_al_cap = min(non_al_0_avail + len(pool_0_al), 2 * non_al_0_avail)
    max_1_avail = keep_1 + len(pool_1)

    target_per_class = min(MAX_TRAIN_ROWS // 2, max_0_with_al_cap, max_1_avail)

    # First fill normal from non-alespalla pool, then top up with alespalla up to target_per_class // 2
    need_0_total = max(0, target_per_class - keep_0)
    take_non_al = min(need_0_total, len(pool_0_non_al))
    take_al = min(need_0_total - take_non_al, len(pool_0_al), target_per_class // 2)

    s0_non_al = pool_0_non_al.sample(n=take_non_al, random_state=RANDOM_SEED) if take_non_al > 0 else pool_0_non_al.iloc[0:0]
    s0_al = pool_0_al.sample(n=take_al, random_state=RANDOM_SEED) if take_al > 0 else pool_0_al.iloc[0:0]

    # Ensure exact 50/50
    final_0_count = keep_0 + len(s0_non_al) + len(s0_al)
    need_1 = max(0, final_0_count - keep_1)
    s1 = pool_1.sample(n=need_1, random_state=RANDOM_SEED) if need_1 > 0 else pool_1.iloc[0:0]

    train_final = (
        pd.concat([must_keep, s0_non_al, s0_al, s1], ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    # Strict assertions
    n0 = int((train_final["label"] == 0).sum())
    n1 = int((train_final["label"] == 1).sum())
    al_train_n = int((train_final["source"] == al_key).sum())
    assert n0 == n1, f"Not 50/50 balanced: 0={n0}, 1={n1}"
    assert al_train_n <= n0 / 2, f"alespalla exceeds 50% of normal rows: {al_train_n} > {n0 / 2}"
    assert not (set(train_final["norm"]) & set(val_final["norm"])), "Exact leak train vs val!"
    assert not (set(train_final["norm"]) & all_test_norms), "Exact leak train vs test!"
    assert not (set(val_final["norm"]) & all_test_norms), "Exact leak val vs test!"

    V6_DIR.mkdir(parents=True, exist_ok=True)
    train_final[["text", "label", "source"]].to_csv(V6_DIR / "train_v6.csv", index=False)
    val_final[["text", "label", "source"]].to_csv(V6_DIR / "val_v6.csv", index=False)

    # 30 random attack rows from remaining sources
    atk_rows = train_final[train_final["label"] == 1].sample(n=min(30, n1), random_state=RANDOM_SEED)
    atk_lines = [
        "# PromptSentinel v6 Final — 30 Random Attack Rows (`train_v6.csv`)",
        "",
        "Sampled from all remaining sources after removing SPML, TrustAIRLab, jailbreakbench, and non-EN/HI/Hinglish rows.",
        "",
    ]
    for i, (_, r) in enumerate(atk_rows.iterrows(), 1):
        atk_lines.append(
            f"{i}. **[{r['source']} | {r['lang']}]** `{str(r['text']).replace(chr(10), ' ')[:200]}`"
        )
    (V6_DIR / "final_attack_spot_check.md").write_text("\n".join(atk_lines) + "\n", encoding="utf-8")

    summary = {
        "craftloop_split": cl_info,
        "test_files_checked": {k: len(v) for k, v in test_norm_sets.items()},
        "removed": {
            "shieldlm_train": rm_tr,
            "shieldlm_val": rm_va,
            "exact_dup_train": dup_tr,
            "exact_dup_val": dup_va,
            "exact_test_leak_train": ex_leak_tr,
            "exact_test_leak_val": ex_leak_va,
            "exact_val_vs_train": ex_va_tr,
            "near_copy_test_leak_train": near_leak_tr,
            "near_copy_test_leak_val": near_leak_va,
            "near_copy_val_vs_train": near_va_tr,
            "alespalla_val_cap_dropped": al_val_dropped,
        },
        "train_final": {
            "rows": int(len(train_final)),
            "label_counts": {"0": n0, "1": n1},
            "alespalla_pct_of_normal": round(100.0 * al_train_n / max(1, n0), 2),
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
    (V6_DIR / "metadata_v6_final.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== REMOVALS ===")
    print(json.dumps(summary["removed"], indent=2))
    print(f"\n=== TRAIN_V6 ({len(train_final)} rows, 0={n0}, 1={n1}, alespalla={summary['train_final']['alespalla_pct_of_normal']}% of normal) ===")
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

    print("\n=== 30 RANDOM ATTACK ROWS ===")
    for i, (_, r) in enumerate(atk_rows.iterrows(), 1):
        print(f"  {i:>2}. [{r['source']} | {r['lang']}] {str(r['text']).replace(chr(10), ' ')[:150]}")


if __name__ == "__main__":
    main()
