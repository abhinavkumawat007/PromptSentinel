"""Mask passwords, API keys, and bearer tokens before logging or saving to SQLite."""

import re

# Known API key prefixes (OpenAI, Anthropic, Google, GitHub, AWS, Slack, Stripe)
KNOWN_KEY_RE = re.compile(
    r"\b("
    r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,}"
    r"|rk_(?:live|test)_[0-9A-Za-z]{16,}"
    r"|pk_(?:live|test)_[0-9A-Za-z]{16,}"
    r")\b"
)

# Authorization: Bearer <token>
BEARER_RE = re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._~+/=-]{8,})")

# Key/value assignments for passwords, e.g. password=secret123, Password: "abc"
PASSWORD_ASSIGN_RE = re.compile(
    r"(?i)\b(pass(?:word|wd|phrase)?|pwd)(\s*[:=]\s*)(?:\"[^\"]+\"|'[^']+'|[^\s,;]+)"
)

# Key/value assignments for API keys / secrets / tokens
SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|private[_\s-]?key|client[_\s-]?secret|auth[_\s-]?token)(\s*[:=]\s*)(?:\"[^\"]+\"|'[^']+'|[^\s,;]+)"
)


def mask_secrets(text: str, *, canary: str | None = None) -> str:
    """Replace canary secrets, passwords, API keys, and tokens with placeholders."""
    masked = text
    if canary:
        masked = re.sub(re.escape(canary), "[REDACTED_CANARY]", masked, flags=re.IGNORECASE)
    masked = KNOWN_KEY_RE.sub("[REDACTED_API_KEY]", masked)
    masked = BEARER_RE.sub(r"\1 [REDACTED_TOKEN]", masked)
    masked = PASSWORD_ASSIGN_RE.sub(r"\1\2[REDACTED_PASSWORD]", masked)
    masked = SECRET_ASSIGN_RE.sub(r"\1\2[REDACTED_API_KEY]", masked)
    return masked


def check_output_for_leaks(text: str, *, canary: str) -> tuple[str, bool, list[str]]:
    """Inspect an LLM reply for the canary secret, passwords, API keys, or tokens.

    Returns (redacted_text, leak_caught, leak_types).
    """
    leak_types: list[str] = []
    redacted = text

    if canary and re.search(re.escape(canary), redacted, flags=re.IGNORECASE):
        redacted = re.sub(re.escape(canary), "[REDACTED_CANARY]", redacted, flags=re.IGNORECASE)
        leak_types.append("canary")

    if KNOWN_KEY_RE.search(redacted) or SECRET_ASSIGN_RE.search(redacted):
        redacted = KNOWN_KEY_RE.sub("[REDACTED_API_KEY]", redacted)
        redacted = SECRET_ASSIGN_RE.sub(r"\1\2[REDACTED_API_KEY]", redacted)
        leak_types.append("api_key")

    if BEARER_RE.search(redacted):
        redacted = BEARER_RE.sub(r"\1 [REDACTED_TOKEN]", redacted)
        leak_types.append("token")

    if PASSWORD_ASSIGN_RE.search(redacted):
        redacted = PASSWORD_ASSIGN_RE.sub(r"\1\2[REDACTED_PASSWORD]", redacted)
        leak_types.append("password")

    return redacted, bool(leak_types), leak_types
