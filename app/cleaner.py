import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass

# Invisible / zero-width characters commonly used to break keyword filters.
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")

# Three or more single letters separated by single spaces (e.g., "I g n o r e").
# Using a single space (not \s+) prevents merging separate obfuscated words
# separated by multiple spaces, and lookarounds keep surrounding words intact.
SPACED_LETTERS_RE = re.compile(
    r"(?<![A-Za-z])([A-Za-z](?: [A-Za-z]){2,})(?![A-Za-z])"
)

# Candidate Base64 chunks (length >= 12, optional padding).
BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{12,}={0,2}(?![A-Za-z0-9+/=])"
)


@dataclass(frozen=True)
class CleanedPrompt:
    """Holds the original prompt alongside its cleaned text and decoded Base64 chunks."""

    original: str
    cleaned: str
    decoded_base64: list[str]

    def texts_to_scan(self) -> list[str]:
        """Return all text variants that rules should inspect."""
        return [self.cleaned, *self.decoded_base64]


def _normalize_text(text: str) -> str:
    """Normalise Unicode, remove zero-width chars, and join spaced-out letters."""
    normalized = unicodedata.normalize("NFKC", text)
    no_zero_width = ZERO_WIDTH_RE.sub("", normalized)
    joined = SPACED_LETTERS_RE.sub(
        lambda match: match.group(1).replace(" ", ""),
        no_zero_width,
    )
    return joined.strip()


def _looks_like_base64(token: str) -> bool:
    """Filter out plain words that happen to contain only Base64 characters."""
    if len(token) % 4 != 0:
        return False
    has_padding = token.endswith("=")
    has_symbols = "+" in token or "/" in token
    has_digit = any(ch.isdigit() for ch in token)
    has_mixed_case = any(ch.isupper() for ch in token) and any(
        ch.islower() for ch in token
    )
    return has_padding or has_symbols or has_digit or has_mixed_case


def _extract_base64_texts(text: str) -> list[str]:
    """Decode valid printable UTF-8 Base64 segments found in the prompt."""
    decoded_texts: list[str] = []
    seen: set[str] = set()

    for match in BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if not _looks_like_base64(token):
            continue

        try:
            raw_bytes = base64.b64decode(token, validate=True)
            decoded = raw_bytes.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue

        if not decoded or not any(ch.isalpha() for ch in decoded):
            continue

        printable_count = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
        if printable_count / len(decoded) < 0.9:
            continue

        cleaned_decoded = _normalize_text(decoded)
        if cleaned_decoded and cleaned_decoded not in seen:
            seen.add(cleaned_decoded)
            decoded_texts.append(cleaned_decoded)

    return decoded_texts


def clean_prompt(prompt: str) -> CleanedPrompt:
    """Clean a prompt for scanning while preserving the original text for logging."""
    cleaned = _normalize_text(prompt)
    decoded_base64 = _extract_base64_texts(cleaned)
    return CleanedPrompt(
        original=prompt,
        cleaned=cleaned,
        decoded_base64=decoded_base64,
    )
