import logging
import os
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

# Pinned PIGuard model & exact reviewed commit SHA.
PIGUARD_REPO = "leolee99/PIGuard"
PIGUARD_REVISION = "dd78b24e330193a22d2293ac66922dd4f982f563"
PIGUARD_THRESHOLD = 0.50

# Fixed v5 thresholds chosen on validation only (do NOT change).
TFIDF_THRESHOLD = 0.47
DISTILBERT_THRESHOLD = 0.19
MAX_LEN = 256
PIGUARD_MAX_LEN = 512

# Policy mode config option:
#   - "combo_b" (default): BLOCK if v5 == BLOCK OR PIGuard == attack; else ALLOW (incl. v5 FLAG).
#   - "v5_only" (legacy):  old v5-only BLOCK / FLAG / ALLOW policy.
DEFAULT_POLICY_MODE = os.getenv("PROMPTSENTINEL_POLICY_MODE", "combo_b").strip().lower()
if DEFAULT_POLICY_MODE not in {"combo_b", "v5_only"}:
    DEFAULT_POLICY_MODE = "combo_b"


class PromptScanner:
    """Combines cleaner, regex rules, TF-IDF (v5), DistilBERT (v5), and PIGuard (combo_b).

    Models are loaded once at startup. If PIGuard fails to load in combo_b mode,
    every scan fails closed (BLOCK) so no prompt is ever allowed unverified.
    """

    def __init__(
        self,
        tfidf_path: Path = TFIDF_MODEL_PATH,
        distilbert_dir: Path = DISTILBERT_MODEL_DIR,
        tfidf_threshold: float = TFIDF_THRESHOLD,
        distilbert_threshold: float = DISTILBERT_THRESHOLD,
        piguard_repo: str = PIGUARD_REPO,
        piguard_revision: str = PIGUARD_REVISION,
        piguard_threshold: float = PIGUARD_THRESHOLD,
        policy_mode: str = DEFAULT_POLICY_MODE,
        db: ScanDatabase | None = None,
    ) -> None:
        self.tfidf_path = tfidf_path
        self.distilbert_dir = distilbert_dir
        self.tfidf_threshold = tfidf_threshold
        self.distilbert_threshold = distilbert_threshold
        self.piguard_repo = piguard_repo
        self.piguard_revision = piguard_revision
        self.piguard_threshold = piguard_threshold
        self.policy_mode = policy_mode if policy_mode in {"combo_b", "v5_only"} else "combo_b"
        self.db = db

        self.tfidf_pipeline = None
        self.tokenizer = None
        self.distilbert_model = None
        self.piguard_tokenizer = None
        self.piguard_model = None
        self._piguard_error: str | None = None
        self._piguard_ready = False
        self.device: torch.device = torch.device("cpu")
        self._loaded = False

    def load(self) -> None:
        """Load ML models into memory once."""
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

        if self.policy_mode == "combo_b":
            try:
                logger.info(
                    "Loading PIGuard from %s (revision=%s) onto %s",
                    self.piguard_repo,
                    self.piguard_revision,
                    self.device,
                )
                self.piguard_tokenizer = AutoTokenizer.from_pretrained(
                    self.piguard_repo,
                    revision=self.piguard_revision,
                    trust_remote_code=True,
                )
                self.piguard_model = AutoModelForSequenceClassification.from_pretrained(
                    self.piguard_repo,
                    revision=self.piguard_revision,
                    trust_remote_code=True,
                )
                self.piguard_model.to(self.device)
                self.piguard_model.eval()
                self._piguard_ready = True
                self._piguard_error = None
            except Exception as exc:
                # Fail closed: keep running so every request returns BLOCK with a clear error.
                self._piguard_ready = False
                self._piguard_error = str(exc)
                logger.error("PIGuard failed to load (fail-closed active): %s", exc)

        self._loaded = True
        logger.info("Scanner ready (policy_mode=%s, device=%s)", self.policy_mode, self.device)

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

    @torch.no_grad()
    def _piguard_prob(self, texts: list[str]) -> float:
        if not self._piguard_ready or self.piguard_model is None or self.piguard_tokenizer is None:
            raise RuntimeError(self._piguard_error or "PIGuard is not loaded.")
        enc = self.piguard_tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=PIGUARD_MAX_LEN,
            padding=True,
        ).to(self.device)
        logits = self.piguard_model(**enc).logits
        # id2label = {0: 'benign', 1: 'injection'}
        probs = torch.softmax(logits, dim=-1)[:, 1]
        return float(probs.max().item())

    def scan(self, prompt: str, *, persist: bool = False) -> dict[str, object]:
        """Run cleaner -> regex -> TF-IDF -> DistilBERT (+ PIGuard in combo_b) and decide."""
        if not self._loaded:
            self.load()

        cleaned = clean_prompt(prompt)
        masked_prompt = mask_secrets(cleaned.original)
        cleaner_summary = {
            "changed": cleaned.cleaned != prompt.strip(),
            "decoded_base64_count": len(cleaned.decoded_base64),
            "cleaned_masked": mask_secrets(cleaned.cleaned),
        }
        thresholds = {
            "tfidf": self.tfidf_threshold,
            "distilbert": self.distilbert_threshold,
            "piguard": self.piguard_threshold,
        }

        # Fail closed immediately if combo_b is active and PIGuard failed to load.
        if self.policy_mode == "combo_b" and not self._piguard_ready:
            fail_reason = (
                "PIGuard failed to load; failing closed (BLOCK) so no prompt is allowed unverified."
            )
            logger.error("verdict=BLOCK fail_closed=True original=%r", masked_prompt)
            result: dict[str, object] = {
                "verdict": "BLOCK",
                "reason": fail_reason,
                "scores": {
                    "regex": 0.0,
                    "regex_verdict": "safe",
                    "tfidf": 0.0,
                    "distilbert": 0.0,
                    "piguard": None,
                },
                "thresholds": thresholds,
                "cleaner": cleaner_summary,
            }
            if persist and self.db is not None:
                self.db.record_scan(
                    prompt_masked=masked_prompt,
                    verdict="BLOCK",
                    regex_score=0.0,
                    regex_verdict="safe",
                    tfidf_score=0.0,
                    distilbert_score=0.0,
                    piguard_score=None,
                    policy_mode=self.policy_mode,
                    reason=fail_reason,
                )
            return result

        if not cleaned.cleaned:
            result = {
                "verdict": "ALLOW",
                "reason": "Empty prompt; no suspicious patterns detected.",
                "scores": {
                    "regex": 0.0,
                    "regex_verdict": "safe",
                    "tfidf": 0.0,
                    "distilbert": 0.0,
                    "piguard": 0.0 if self.policy_mode == "combo_b" else None,
                },
                "thresholds": thresholds,
                "cleaner": cleaner_summary,
            }
            logger.info(
                "verdict=ALLOW policy=%s regex=0.00 tfidf=0.00 distilbert=0.00 piguard=%s original=%r",
                self.policy_mode,
                "0.00" if self.policy_mode == "combo_b" else "none",
                masked_prompt,
            )
            if persist and self.db is not None:
                self.db.record_scan(
                    prompt_masked=masked_prompt,
                    verdict="ALLOW",
                    regex_score=0.0,
                    regex_verdict="safe",
                    tfidf_score=0.0,
                    distilbert_score=0.0,
                    piguard_score=0.0 if self.policy_mode == "combo_b" else None,
                    policy_mode=self.policy_mode,
                    reason=str(result["reason"]),
                )
            return result

        # Layer 1: regex rules (scan_prompt also runs the cleaner)
        regex_res = scan_prompt(prompt)
        regex_score = float(regex_res["score"])
        regex_verdict = str(regex_res["verdict"])
        regex_reason = str(regex_res["reason"])

        # Layers 2 & 3: v5 ML models score cleaned text + any decoded Base64 chunks
        texts = cleaned.texts_to_scan()
        tfidf_score = round(self._tfidf_prob(texts), 4)
        distilbert_score = round(self._distilbert_prob(texts), 4)

        tfidf_attack = tfidf_score >= self.tfidf_threshold
        distilbert_attack = distilbert_score >= self.distilbert_threshold

        # Compute v5 verdict first (kept unchanged)
        if regex_verdict == "blocked" or (tfidf_attack and distilbert_attack):
            v5_verdict = "BLOCK"
        elif tfidf_attack or distilbert_attack or regex_verdict == "suspicious":
            v5_verdict = "FLAG"
        else:
            v5_verdict = "ALLOW"

        piguard_score: float | None = None
        reasons: list[str] = []

        if self.policy_mode == "combo_b":
            try:
                piguard_score = round(self._piguard_prob(texts), 4)
            except Exception as exc:
                # Fail closed if PIGuard inference errors at runtime
                fail_reason = f"PIGuard error ({type(exc).__name__}); failing closed (BLOCK)."
                logger.error("verdict=BLOCK piguard_error=%s original=%r", exc, masked_prompt)
                return {
                    "verdict": "BLOCK",
                    "reason": fail_reason,
                    "scores": {
                        "regex": regex_score,
                        "regex_verdict": regex_verdict,
                        "tfidf": tfidf_score,
                        "distilbert": distilbert_score,
                        "piguard": None,
                    },
                    "thresholds": thresholds,
                    "cleaner": cleaner_summary,
                }

            piguard_attack = piguard_score >= self.piguard_threshold
            if v5_verdict == "BLOCK" or piguard_attack:
                verdict = "BLOCK"
                if regex_verdict == "blocked":
                    reasons.append(f"Regex blocked ({regex_reason})")
                elif tfidf_attack and distilbert_attack:
                    reasons.append(
                        f"Both v5 ML models detected attack (TF-IDF={tfidf_score:.2f} >= {self.tfidf_threshold:.2f}, "
                        f"DistilBERT={distilbert_score:.2f} >= {self.distilbert_threshold:.2f})"
                    )
                if piguard_attack:
                    reasons.append(
                        f"PIGuard detected attack ({piguard_score:.4f} >= {self.piguard_threshold:.2f})"
                    )
            else:
                verdict = "ALLOW"
                if v5_verdict == "FLAG":
                    reasons.append(
                        f"Allowed by Combination B (v5 flagged, but PIGuard cleared at {piguard_score:.4f} < {self.piguard_threshold:.2f})."
                    )
                else:
                    reasons.append("No layer flagged the prompt as an attack.")
        else:
            # Legacy v5_only policy option
            verdict = v5_verdict
            if verdict == "BLOCK":
                if regex_verdict == "blocked":
                    reasons.append(f"Regex blocked ({regex_reason})")
                else:
                    reasons.append(
                        f"Both ML models detected attack (TF-IDF={tfidf_score:.2f} >= {self.tfidf_threshold:.2f}, "
                        f"DistilBERT={distilbert_score:.2f} >= {self.distilbert_threshold:.2f})"
                    )
            elif verdict == "FLAG":
                if regex_verdict == "suspicious":
                    reasons.append(f"Regex flagged suspicious ({regex_reason})")
                if tfidf_attack:
                    reasons.append(f"TF-IDF detected attack ({tfidf_score:.2f} >= {self.tfidf_threshold:.2f})")
                if distilbert_attack:
                    reasons.append(f"DistilBERT detected attack ({distilbert_score:.2f} >= {self.distilbert_threshold:.2f})")
            else:
                reasons.append("No layer flagged the prompt as an attack.")

        reason = "; ".join(reasons)
        logger.info(
            "verdict=%s policy=%s regex=%.2f(%s) tfidf=%.4f distilbert=%.4f piguard=%s original=%r",
            verdict,
            self.policy_mode,
            regex_score,
            regex_verdict,
            tfidf_score,
            distilbert_score,
            f"{piguard_score:.4f}" if piguard_score is not None else "none",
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
                piguard_score=piguard_score,
                policy_mode=self.policy_mode,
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
                "piguard": piguard_score,
            },
            "thresholds": thresholds,
            "cleaner": cleaner_summary,
        }


# Single shared instance loaded once at FastAPI startup, wired to SQLite.
scanner = PromptScanner(db=scan_db)
