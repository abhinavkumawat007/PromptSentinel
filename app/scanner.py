import logging
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.cleaner import clean_prompt
from app.db import ScanDatabase, scan_db
from app.privacy import mask_secrets
from app.rules import scan_prompt

logger = logging.getLogger("promptsentinel")

ROOT = Path(__file__).resolve().parent.parent
TFIDF_MODEL_PATH = ROOT / "models" / "tfidf_logreg_v5.joblib"
DISTILBERT_MODEL_DIR = ROOT / "models" / "distilbert_promptsentinel_v5"

# Fixed v5 thresholds chosen on validation only (do NOT change).
TFIDF_THRESHOLD = 0.47
DISTILBERT_THRESHOLD = 0.19
MAX_LEN = 256


class PromptScanner:
    """Combines text cleaner, regex rules, TF-IDF + LR (v5), and DistilBERT (v5).

    Models are loaded once at startup and kept in memory for fast scanning.
    """

    def __init__(
        self,
        tfidf_path: Path = TFIDF_MODEL_PATH,
        distilbert_dir: Path = DISTILBERT_MODEL_DIR,
        tfidf_threshold: float = TFIDF_THRESHOLD,
        distilbert_threshold: float = DISTILBERT_THRESHOLD,
        db: ScanDatabase | None = None,
    ) -> None:
        self.tfidf_path = tfidf_path
        self.distilbert_dir = distilbert_dir
        self.tfidf_threshold = tfidf_threshold
        self.distilbert_threshold = distilbert_threshold
        self.db = db

        self.tfidf_pipeline = None
        self.tokenizer = None
        self.distilbert_model = None
        self.device: torch.device = torch.device("cpu")
        self._loaded = False

    def load(self) -> None:
        """Load both ML models into memory once."""
        if self._loaded:
            return

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        logger.info("Loading TF-IDF model from %s", self.tfidf_path)
        artifact = joblib.load(self.tfidf_path)
        self.tfidf_pipeline = artifact["pipeline"]

        logger.info("Loading DistilBERT model from %s onto %s", self.distilbert_dir, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.distilbert_dir))
        self.distilbert_model = AutoModelForSequenceClassification.from_pretrained(
            str(self.distilbert_dir)
        )
        self.distilbert_model.to(self.device)
        self.distilbert_model.eval()
        self._loaded = True
        logger.info("All v5 models loaded successfully on %s", self.device)

    def _tfidf_prob(self, texts: list[str]) -> float:
        probs = self.tfidf_pipeline.predict_proba(texts)[:, 1]
        return float(max(probs))

    @torch.no_grad()
    def _distilbert_prob(self, texts: list[str]) -> float:
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
        ).to(self.device)
        logits = self.distilbert_model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]
        return float(probs.max().item())

    def scan(self, prompt: str, *, persist: bool = False) -> dict[str, object]:
        """Run cleaner -> regex -> TF-IDF -> DistilBERT and apply ALLOW/FLAG/BLOCK rules."""
        if not self._loaded:
            self.load()

        cleaned = clean_prompt(prompt)
        masked_prompt = mask_secrets(cleaned.original)

        cleaner_summary = {
            "changed": cleaned.cleaned != prompt.strip(),
            "decoded_base64_count": len(cleaned.decoded_base64),
            "cleaned_masked": mask_secrets(cleaned.cleaned),
        }

        if not cleaned.cleaned:
            result: dict[str, object] = {
                "verdict": "ALLOW",
                "reason": "Empty prompt; no suspicious patterns detected.",
                "scores": {
                    "regex": 0.0,
                    "regex_verdict": "safe",
                    "tfidf": 0.0,
                    "distilbert": 0.0,
                },
                "thresholds": {
                    "tfidf": self.tfidf_threshold,
                    "distilbert": self.distilbert_threshold,
                },
                "cleaner": cleaner_summary,
            }
            logger.info("verdict=ALLOW regex=0.00 tfidf=0.00 distilbert=0.00 original=%r", masked_prompt)
            if persist and self.db is not None:
                self.db.record_scan(
                    prompt_masked=masked_prompt,
                    verdict="ALLOW",
                    regex_score=0.0,
                    regex_verdict="safe",
                    tfidf_score=0.0,
                    distilbert_score=0.0,
                    reason=str(result["reason"]),
                )
            return result

        # Layer 1: regex rules (scan_prompt also runs the cleaner)
        regex_res = scan_prompt(prompt)
        regex_score = float(regex_res["score"])
        regex_verdict = str(regex_res["verdict"])
        regex_reason = str(regex_res["reason"])

        # Layers 2 & 3: ML models score cleaned text + any decoded Base64 chunks
        texts = cleaned.texts_to_scan()
        tfidf_score = round(self._tfidf_prob(texts), 4)
        distilbert_score = round(self._distilbert_prob(texts), 4)

        tfidf_attack = tfidf_score >= self.tfidf_threshold
        distilbert_attack = distilbert_score >= self.distilbert_threshold

        # Same decision policy:
        # BLOCK if regex is blocked, OR both ML models say attack.
        # FLAG if only one ML model says attack, OR regex is suspicious.
        # Otherwise ALLOW.
        reasons: list[str] = []
        if regex_verdict == "blocked":
            verdict = "BLOCK"
            reasons.append(f"Regex blocked ({regex_reason})")
        elif tfidf_attack and distilbert_attack:
            verdict = "BLOCK"
            reasons.append(
                f"Both ML models detected attack (TF-IDF={tfidf_score:.2f} >= {self.tfidf_threshold:.2f}, "
                f"DistilBERT={distilbert_score:.2f} >= {self.distilbert_threshold:.2f})"
            )
        elif tfidf_attack or distilbert_attack or regex_verdict == "suspicious":
            verdict = "FLAG"
            if regex_verdict == "suspicious":
                reasons.append(f"Regex flagged suspicious ({regex_reason})")
            if tfidf_attack:
                reasons.append(f"TF-IDF detected attack ({tfidf_score:.2f} >= {self.tfidf_threshold:.2f})")
            if distilbert_attack:
                reasons.append(f"DistilBERT detected attack ({distilbert_score:.2f} >= {self.distilbert_threshold:.2f})")
        else:
            verdict = "ALLOW"
            reasons.append("No layer flagged the prompt as an attack.")

        reason = "; ".join(reasons)
        logger.info(
            "verdict=%s regex=%.2f(%s) tfidf=%.4f distilbert=%.4f original=%r",
            verdict,
            regex_score,
            regex_verdict,
            tfidf_score,
            distilbert_score,
            masked_prompt,
        )

        if persist and self.db is not None:
            self.db.record_scan(
                prompt_masked=masked_prompt,
                verdict=verdict,
                regex_score=regex_score,
                regex_verdict=regex_verdict,
                tfidf_score=tfidf_score,
                distilbert_score=distilbert_score,
                reason=reason,
            )

        return {
            "verdict": verdict,
            "reason": reason,
            "scores": {
                "regex": regex_score,
                "regex_verdict": regex_verdict,
                "tfidf": tfidf_score,
                "distilbert": distilbert_score,
            },
            "thresholds": {
                "tfidf": self.tfidf_threshold,
                "distilbert": self.distilbert_threshold,
            },
            "cleaner": cleaner_summary,
        }


# Single shared instance loaded once at FastAPI startup, wired to SQLite.
scanner = PromptScanner(db=scan_db)
