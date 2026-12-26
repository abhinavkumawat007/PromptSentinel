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
│ 5. Decision Policy│  BLOCK: regex blocked OR both ML models attack
│    app/scanner.py │  FLAG (held for review): one ML model OR regex suspicious
│                   │  ALLOW: otherwise (calls Mock LLM + output leak check)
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

## Dataset Sources & Licences

| Dataset | Purpose | Licence |
| --- | --- | --- |
| [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) | Public prompt injection train/val/test base | Apache-2.0 |
| [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | Public jailbreak vs benign train/val/test base | Apache-2.0 |
| `data/hinglish/hinglish_{train,val}_ai.csv` | AI-generated Hinglish attacks & harmless look-alikes (train/val only) | Project (synthetic) |
| `data/v5/normal_v5_{train,val}_ai.csv` | AI-generated normal EN & Hinglish prompts (v5 train/val only) | Project (synthetic) |
| `data/hinglish/{hinglish_test,final_test}.csv` | Author-written held-out evaluation sets | Project |
