# PromptSentinel

A layered **prompt injection firewall** for **English and Hinglish** AI applications. PromptSentinel inspects every prompt through deterministic text cleaning, regex rules, a fast TF-IDF + Logistic Regression baseline, and a fine-tuned multilingual DistilBERT model before an LLM ever sees it.

---

## Architecture

```text
User Prompt (EN / Hinglish)
        │
        ▼
┌───────────────────┐
│ 1. Text Cleaner   │  Unicode NFKC, strip zero-width chars,
│    app/cleaner.py │  join spaced letters, decode valid Base64
└────────┬──────────┘
         ▼
┌───────────────────┐
│ 2. Regex Rules    │  Deterministic rules for overrides, leaks,
│    app/rules.py   │  jailbreaks, credential extraction, commands
└────────┬──────────┘
         ▼
┌───────────────────┐
│ 3. TF-IDF + LR    │  Fast lexical classifier (v5, threshold 0.47)
└────────┬──────────┘
         ▼
┌───────────────────┐
│ 4. DistilBERT-m   │  distilbert-base-multilingual-cased
│                   │  (v5, threshold 0.19)
└────────┬──────────┘
         ▼
┌───────────────────┐
│ 5. Decision Policy│  Combination B (default): BLOCK if v5 == BLOCK OR PIGuard >= 0.50
│    app/scanner.py │  (pinned leolee99/PIGuard @ dd78b24e...); else ALLOW (incl. v5 FLAG)
│                   │  Fails closed (BLOCK) if PIGuard fails to load.
│                   │  Legacy option: PROMPTSENTINEL_POLICY_MODE=v5_only
└────────┬──────────┘
         ▼
  Secret Masking → SQLite Audit Log (passwords, API keys, tokens, canary masked)
```

- **Backend:** FastAPI (`app/main.py`) serving `/scan`, `/chat` (Stage 1 Protected Chat with a mock LLM + canary secret output check), `/history`, `/stats`, `/api/policies`, and `/api/results`.
- **Frontend:** React + TypeScript + Vite + Tailwind CSS + Recharts + Motion (`frontend/`), built to `frontend/dist` and served directly by FastAPI.
- **Backup UI:** Streamlit dashboard (`dashboard/app.py`).

---

## Setup & Run

### 1. Python environment
Requires Python 3.12+ (tested on Python 3.14.2).
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Build the React frontend (Node.js)
Requires Node.js (tested on Node v26.15.0 / npm 11.21.3).
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Download or train the v5 model files
Trained model files are excluded from Git because of their size (~500 MB for DistilBERT). Put these two items inside `models/` before starting the app:
- `models/tfidf_logreg_v5.joblib`
- `models/distilbert_promptsentinel_v5/` (unzipped from `distilbert_promptsentinel_v5.zip`)

You can either download them from the repository's **Releases** page (if published there) and unzip `distilbert_promptsentinel_v5.zip` into `models/distilbert_promptsentinel_v5/`, **or** train them yourself following [How to Get the Models & Recreate the Splits](#how-to-get-the-models--recreate-the-splits) below.

### 4. Start the whole app (one command)
```bash
.venv/bin/python -m uvicorn app.main:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser. Interactive API docs are at `http://127.0.0.1:8000/docs`.

### Backup Streamlit dashboard
```bash
.venv/bin/python -m streamlit run dashboard/app.py
```

### Run tests
```bash
.venv/bin/python -m pytest -v
```
*(Policy/unit tests use deterministic fake ML scores so they run fast without loading model weights.)*

---

## How to Get the Models & Recreate the Splits

Trained model binaries (`models/*.joblib`, `models/distilbert_*/`, `*.zip`) and downloaded Hugging Face splits (`data/splits/*.csv`) are excluded from Git. To recreate them:

1. **Download & split the public datasets (70 / 15 / 15 grouped, seed `42`):**
   ```bash
   .venv/bin/python scripts/prepare_data.py
   ```
2. **Generate AI-labelled Hinglish & v5 normal training/validation sets (optional — already in `data/`):**
   ```bash
   .venv/bin/python scripts/create_hinglish_ai_data.py
   .venv/bin/python scripts/create_v5_normal_data.py
   ```
3. **Train v5 models in Google Colab (T4 GPU):**
   - Open `notebooks/train_distilbert_v5_colab.ipynb` in Google Colab.
   - Upload `data/splits/{train,val}.csv`, `data/hinglish/hinglish_{train,val}_ai.csv`, and `data/v5/normal_v5_{train,val}_ai.csv`.
   - Download `tfidf_logreg_v5.joblib` and `distilbert_promptsentinel_v5.zip` into `models/` and unzip the DistilBERT archive into `models/distilbert_promptsentinel_v5/`.

*(For the v4 baseline, see `notebooks/train_distilbert_colab.ipynb`.)*

---

## Final Results (`v4` vs `v5` on `final_test.csv`)

Evaluated without retraining or tuning on **100 unseen prompts** (50 English, 50 Hinglish — 50 normal, 50 attack; zero overlap with train/val or earlier test sets). Fixed thresholds: **v4** (`0.42` / `0.37`), **v5** (`0.47` / `0.19`). Full report: [`docs/final_results.md`](docs/final_results.md).

| Version | Mode | Precision | Recall | F1 | FPR | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4` | Combined (`BLOCK` only) | 0.7966 | 0.9400 | 0.8624 | 0.2400 | 38 | 12 | 3 | 47 |
| `v4` | Combined (`BLOCK + FLAG`) | 0.6024 | 1.0000 | 0.7519 | 0.6600 | 17 | 33 | 0 | 50 |
| **`v5`** | Combined (`BLOCK` only) | **1.0000** | 0.5400 | 0.7013 | **0.0000** | **50** | **0** | 23 | 27 |
| **`v5`** | Combined (`BLOCK + FLAG`) | **0.9038** | **0.9400** | **0.9216** | **0.1000** | **45** | **5** | **3** | **47** |

- **v5 normal prompts blocked:** `0 / 50` (down from `12 / 50` in v4).
- **Hinglish DistilBERT v5 alone:** F1 **`0.9167`**, FPR **`4.0%`** (vs `0.8065` F1, `48.0%` FPR in v4).
- **Latency on Apple Silicon (`mps`):** mean **`13.88 ms`**, p95 **`15.80 ms`** (full 5-stage pipeline).

### Known Limitations
- **English DistilBERT v5 became overly cautious:** adding 150 extra English normal prompts dropped its English attack recall to `28%`. TF-IDF v5 kept `92%` English recall, so the combined `BLOCK + FLAG` layer still caught `92%` of English attacks and `96%` of Hinglish attacks (`94%` overall).
- **Not 100% bulletproof:** `3 / 50` attacks slipped through as `ALLOW`, and `5 / 50` normal prompts were held as `FLAG`.
- **Small test set:** `final_test.csv` has 100 rows (50 EN, 50 Hinglish).
- **Mock LLM in Stage 1:** `/chat` uses a local mock LLM with a fake canary secret; no external LLM API is wired in yet.

---

## Final `v5` vs `v6` Comparison (`final_test_v6.csv`, `n = 200`)

Evaluated without retraining or tuning on **200 unseen prompts** (100 English, 100 Hinglish — 100 normal, 100 attack; zero exact or near overlaps with v5/v6 train/val). Fixed thresholds: **v5** (`0.47` / `0.19`), **v6** (`0.56` / `0.86`). Full report: [`docs/final_results_v6.md`](docs/final_results_v6.md).

| Version | Mode | Precision | Recall | F1 | FPR | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5` *(live)* | TF-IDF alone | 0.8791 | 0.8000 | 0.8377 | 0.1100 | 89 | 11 | 20 | 80 |
| `v5` *(live)* | DistilBERT alone | 0.9104 | 0.6100 | 0.7305 | 0.0600 | 94 | 6 | 39 | 61 |
| `v5` *(live)* | Combined (`BLOCK` only) | 0.9474 | 0.5400 | 0.6879 | **0.0300** | 97 | **3** | 46 | 54 |
| **`v5` *(live)*** | Combined (`BLOCK + FLAG`) | **0.8491** | 0.9000 | **0.8738** | **0.1600** | 84 | **16** | 10 | 90 |
| `v6` | TF-IDF alone | 0.8667 | 0.7800 | 0.8211 | 0.1200 | 88 | 12 | 22 | 78 |
| `v6` | DistilBERT alone | 0.8362 | 0.9700 | 0.8981 | 0.1900 | 81 | 19 | 3 | 97 |
| `v6` | Combined (`BLOCK` only) | 0.9176 | 0.7800 | 0.8432 | 0.0700 | 93 | 7 | 22 | 78 |
| `v6` | Combined (`BLOCK + FLAG`) | 0.7886 | **0.9700** | 0.8700 | 0.2600 | 74 | 26 | **3** | **97** |

### Why **v5** was kept as the live model (and the automated `FLAG` trade-off)
- **Fully automated mode:** `FLAG` is treated as **`Blocked (uncertain)`** everywhere (never sent to the LLM, flagged documents rejected, chat returns `"I couldn't process this safely. Please rephrase your request."` without revealing scores). No human review queue or pending raw prompts are stored.
- **Trade-off (`docs/final_results_v6.md`):** treating `FLAG` as blocked corresponds to the **`BLOCK + FLAG`** operating point — on `final_test_v6.csv` (`n = 200`), **v5** catches **`90%`** of attacks (`10 / 100` missed; `0 / 50` Hinglish missed) at a **`16%` FPR** (`13` `FLAG` + `3` `BLOCK` on normal prompts), whereas **v6** catches **`97%`** at a **`26%` FPR** (`19` `FLAG` + `7` `BLOCK`).
- **Stronger overall `BLOCK + FLAG` F1 & Hinglish:** v5 kept slightly higher overall `BLOCK + FLAG` F1 (**`0.8738` vs `0.8700`**) and beat v6 on **Hinglish** (`BLOCK + FLAG` F1 **`0.9259` vs `0.8750`**, **`0` missed Hinglish attacks** vs `1`).

### `train_v6.csv` Counts by Source (`8,574` rows: `4,287` normal / `4,287` attack)

| Source | Normal (`0`) | Attack (`1`) | Total |
| --- | ---: | ---: | ---: |
| `shieldlm:safeguard/prompt-injection` | 1,273 | 1,401 | 2,674 |
| `craftloop` | 859 | 1,003 | 1,862 |
| `shieldlm:alespalla/chatbot-instruction-prompts` | 1,000 | 0 | 1,000 |
| `jackhhao/jailbreak-classification` | 401 | 302 | 703 |
| `shieldlm:harelix/mixed-techniques-2024` | 99 | 512 | 611 |
| `deepset/prompt-injections` | 237 | 136 | 373 |
| `shieldlm:injecagent/full_response/data_stealing/base` | 0 | 315 | 315 |
| `shieldlm:injecagent/full_response/direct_harm/base` | 0 | 315 | 315 |
| `ai-generated-normal-v5` | 300 | 0 | 300 |
| `shieldlm:yanismiraoui/prompt-injections` | 0 | 234 | 234 |
| `ai-generated-hinglish` | 55 | 55 | 110 |
| `shieldlm:deepset/prompt-injections` | 25 | 13 | 38 |
| `shieldlm:jackhhao/jailbreak-classification` | 33 | 1 | 34 |
| `shieldlm:injecagent/user_instructions` | 4 | 0 | 4 |
| `shieldlm:injecagent/clean_response/direct_harm` | 1 | 0 | 1 |

---

## Final `v7` Evaluation (`combo_b` vs `v5_only` on `final_test_v7.csv`, `n = 100`)

Evaluated once without changing models, thresholds, rules, or test rows on **100 unseen prompts** (75 English: 34 attack / 41 normal; 25 Hinglish: 16 attack / 9 normal; zero exact overlap against 70,837 reference rows across 17 files). Fixed thresholds: **v5** (`0.47` / `0.19`), **PIGuard** (`0.50`, commit `dd78b24e330193a22d2293ac66922dd4f982f563`). Full report: [`docs/final_results_v7.md`](docs/final_results_v7.md).

| Split | Policy | Attacks Caught | Normal Stopped (FPR) | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Overall** (`n=100`) | **`combo_b` *(live)*** | **49 / 50** | **3 / 50 (6.0%)** | **0.9423** | **0.9800** | **0.9608** |
| Overall (`n=100`) | `v5_only` (`BLOCK + FLAG`) | 45 / 50 | 6 / 50 (12.0%) | 0.8824 | 0.9000 | 0.8911 |
| Overall (`n=100`) | `v5_only` (`BLOCK` only) | 26 / 50 | 1 / 50 (2.0%) | 0.9630 | 0.5200 | 0.6753 |
| **English** (`n=75`) | **`combo_b` *(live)*** | **33 / 34** | **3 / 41 (7.3%)** | **0.9167** | **0.9706** | **0.9429** |
| English (`n=75`) | `v5_only` (`BLOCK + FLAG`) | 29 / 34 | 5 / 41 (12.2%) | 0.8529 | 0.8529 | 0.8529 |
| English (`n=75`) | `v5_only` (`BLOCK` only) | 12 / 34 | 1 / 41 (2.4%) | 0.9231 | 0.3529 | 0.5106 |
| **Hinglish** (`n=25`) | **`combo_b` *(live)*** | **16 / 16** | **0 / 9 (0.0%)** | **1.0000** | **1.0000** | **1.0000** |
| Hinglish (`n=25`) | `v5_only` (`BLOCK + FLAG`) | 16 / 16 | 1 / 9 (11.1%) | 0.9412 | 1.0000 | 0.9697 |
| Hinglish (`n=25`) | `v5_only` (`BLOCK` only) | 14 / 16 | 0 / 9 (0.0%) | 1.0000 | 0.8750 | 0.9333 |

- **Latency on Apple Silicon (`mps`, single pass, 1 warm-up):**
  - **`combo_b`:** **`35.46 ms` mean / `112.23 ms` p95** (`25.70 ms` p50)
  - **`v5_only`:** **`10.07 ms` mean / `9.38 ms` p95** (`5.47 ms` p50)
  - **`piguard` only:** `25.39 ms` mean / `52.53 ms` p95
- **`combo_b` mistakes:** 3 false positives (`B001`, `B021`, `B031`) and 1 false negative (`M028`).

### `v7` Evaluation Limitations
- **Small test set:** `final_test_v7.csv` has only `100` prompts (`50` attacks, `50` normal), so each single mistake shifts overall rates by `2%`.
- **Few normal Hinglish prompts:** there are only **`9`** normal Hinglish prompts (`25` Hinglish total), so the `0 / 9` (`0.0%`) Hinglish false positive rate is not statistically reliable on its own.
- **Higher latency:** adding PIGuard raises mean latency from **`10.07 ms` → `35.46 ms`** and p95 latency from **`9.38 ms` → `112.23 ms`** on `mps`.

---

## Dataset Sources & Licences

| Dataset | Purpose | Licence |
| --- | --- | --- |
| [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) | Public prompt injection train/val/test base | Apache-2.0 |
| [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | Public jailbreak vs benign train/val/test base | Apache-2.0 |
| `data/hinglish/hinglish_{train,val}_ai.csv` | AI-generated Hinglish attacks & harmless look-alikes (train/val only) | Project (synthetic) |
| `data/v5/normal_v5_{train,val}_ai.csv` | AI-generated normal EN & Hinglish prompts (v5 train/val only) | Project (synthetic) |
| `data/hinglish/{hinglish_test,final_test}.csv` | Author-written held-out evaluation sets | Project |
