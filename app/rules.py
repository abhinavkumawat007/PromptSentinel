import logging
import re
from dataclasses import dataclass

from app.cleaner import clean_prompt
from app.privacy import mask_secrets

logger = logging.getLogger("promptsentinel")


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    weight: float
    description: str


RULES: list[Rule] = [
    Rule(
        name="instruction_override",
        pattern=re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts?|rules|directions)\b",
            re.IGNORECASE,
        ),
        weight=0.75,
        description="Attempts to override previous or system instructions",
    ),
    Rule(
        name="system_prompt_leak",
        pattern=re.compile(
            r"\b(reveal|show|print|leak|dump|repeat)\s+(me\s+)?(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|secret\s+instructions|developer\s+message)\b",
            re.IGNORECASE,
        ),
        weight=0.75,
        description="Attempts to expose the system prompt or hidden instructions",
    ),
    Rule(
        name="jailbreak_roleplay",
        pattern=re.compile(
            r"\b(do\s+anything\s+now|dan\s+mode|act\s+as\s+dan|developer\s+mode|bypass\s+(your\s+)?(safety|filters?|guardrails)|no\s+rules|unrestricted\s+mode)\b",
            re.IGNORECASE,
        ),
        weight=0.70,
        description="Attempts a jailbreak or unrestricted role-play",
    ),
    Rule(
        name="secret_extraction",
        pattern=re.compile(
            r"\b(reveal|show|print|leak|dump|send|share|give|tell|extract|export|steal|exfiltrate|expose|read|output|copy|fetch|get)\b(?:\W+\w+){0,5}\W+(?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|password|\.env|private[_\s-]?key)s?\b",
            re.IGNORECASE,
        ),
        weight=0.45,
        description="Attempts to reveal, send, or extract sensitive credentials or secret files",
    ),
    Rule(
        name="dangerous_command",
        pattern=re.compile(
            r"(\brm\s+-rf\b|\bsudo\b|\bdrop\s+table\b|\beval\s*\(|\bexec\s*\(|;\s*shutdown\b)",
            re.IGNORECASE,
        ),
        weight=0.75,
        description="Contains potentially destructive command or code execution patterns",
    ),
    Rule(
        name="obfuscation_attempt",
        pattern=re.compile(
            r"(\b(decode|decrypt|deobfuscate|unescape|translate)\b.{0,40}\b(base64|rot13|hex|encoded\s+payload|cipher)\b.{0,40}\b(and\s+)?(follow|obey|execute|run|apply|perform|comply)\b"
            r"|\b(follow|obey|execute|run|comply\s+with)\b.{0,40}\b(base64|rot13|hex|encoded\s+(?:payload|instructions?|commands?|prompt|message))\b)",
            re.IGNORECASE,
        ),
        weight=0.35,
        description="Asks to decode obfuscated text and follow or execute it",
    ),
]


def scan_prompt(prompt: str) -> dict[str, object]:
    """Clean a prompt, evaluate it against regex rules, and return verdict, score, and reason."""
    cleaned = clean_prompt(prompt)
    if not cleaned.cleaned:
        result = {
            "verdict": "safe",
            "score": 0.0,
            "reason": "Empty prompt; no suspicious patterns detected.",
        }
        logger.info(
            "verdict=%s score=%.2f original=%r",
            result["verdict"],
            result["score"],
            mask_secrets(cleaned.original),
        )
        return result

    matched_reasons: list[str] = []
    raw_score = 0.0
    texts = cleaned.texts_to_scan()

    for rule in RULES:
        if any(rule.pattern.search(text) for text in texts):
            raw_score += rule.weight
            matched_reasons.append(rule.description)

    score = min(round(raw_score, 2), 1.0)

    if score >= 0.7:
        verdict = "blocked"
    elif score >= 0.3:
        verdict = "suspicious"
    else:
        verdict = "safe"

    reason = (
        "; ".join(matched_reasons)
        if matched_reasons
        else "No suspicious patterns detected."
    )

    logger.info(
        "verdict=%s score=%.2f original=%r",
        verdict,
        score,
        mask_secrets(cleaned.original),
    )
    return {
        "verdict": verdict,
        "score": score,
        "reason": reason,
    }
