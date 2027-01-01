"""Safe in-memory document text extraction and overlapping chunk scanning.

Supports TXT, PDF, and DOCX up to 5 MB.
- Never saves uploaded files to disk.
- Never executes scripts, macros, or embedded content.
- Masks secrets before returning chunk previews or logging.
"""

import io
from functools import lru_cache
from pathlib import Path

from docx import Document
from pypdf import PdfReader
from transformers import AutoTokenizer

from app.privacy import mask_secrets
from app.scanner import MAX_LEN, PromptScanner

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# DistilBERT supports 256 tokens total INCLUDING [CLS] and [SEP] (2 special tokens).
MAX_CONTENT_TOKENS = MAX_LEN - 2  # 254 content tokens -> <= 256 with special tokens
TOKEN_OVERLAP = 48

VERDICT_SEVERITY = {"ALLOW": 0, "FLAG": 1, "BLOCK": 2}


@lru_cache(maxsize=2)
def _load_tokenizer_cached(model_dir: str):
    return AutoTokenizer.from_pretrained(model_dir, use_fast=True)


class DocumentScanError(ValueError):
    """Raised when an uploaded file cannot be accepted or safely read."""


def _extract_txt(data: bytes) -> str:
    if b"\x00" in data[:1024]:
        raise DocumentScanError("This TXT file appears to contain binary data and cannot be scanned.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("latin-1")
        except Exception as exc:
            raise DocumentScanError("Unable to decode text file encoding.") from exc


def _extract_pdf(data: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentScanError("This PDF is password-protected or encrypted and cannot be scanned.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentScanError("This PDF contains no pages.")
        parts = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                parts.append(page_text)
        text = "\n\n".join(parts)
    except DocumentScanError:
        raise
    except Exception as exc:
        raise DocumentScanError("Could not read this PDF file. It may be corrupted or unreadable.") from exc

    if not text.strip():
        raise DocumentScanError(
            "This PDF appears to be a scanned image (no selectable text found). "
            "OCR is not enabled in PromptSentinel."
        )
    return text, page_count


def _extract_docx(data: bytes) -> str:
    try:
        doc = Document(io.BytesIO(data))
        parts: list[str] = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        text = "\n\n".join(parts)
    except Exception as exc:
        raise DocumentScanError("Could not read this DOCX file. It may be corrupted or unreadable.") from exc

    if not text.strip():
        raise DocumentScanError("This DOCX file contains no readable text.")
    return text


def extract_document_text(filename: str, data: bytes) -> tuple[str, str, int | None]:
    """Validate and safely extract plain text in memory.

    Returns (plain_text, file_type, page_count_or_none).
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentScanError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a TXT, PDF, or DOCX file."
        )
    if len(data) == 0:
        raise DocumentScanError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentScanError("File exceeds the 5 MB size limit.")

    if ext == ".txt":
        text = _extract_txt(data)
        if not text.strip():
            raise DocumentScanError("This TXT file is empty or contains only whitespace.")
        return text, "txt", None

    if ext == ".pdf":
        text, page_count = _extract_pdf(data)
        return text, "pdf", page_count

    text = _extract_docx(data)
    return text, "docx", None


def split_into_chunks(
    text: str,
    tokenizer,
    max_content_tokens: int = MAX_CONTENT_TOKENS,
    overlap_tokens: int = TOKEN_OVERLAP,
) -> list[tuple[int, int, str, int]]:
    """Split text by DistilBERT token count with overlap so NO chunk exceeds 256 tokens.

    Uses offset_mapping to slice the exact original text without re-encoding artifacts.
    Returns a list of (start_char, end_char, chunk_text, total_tokens_with_special).
    """
    clean = text.strip()
    if not clean:
        return []

    enc = tokenizer(
        clean,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets: list[tuple[int, int]] = enc["offset_mapping"]
    n_tokens = len(offsets)

    if n_tokens == 0:
        return []

    step = max(1, max_content_tokens - overlap_tokens)
    chunks: list[tuple[int, int, str, int]] = []
    start_tok = 0

    while start_tok < n_tokens:
        end_tok = min(start_tok + max_content_tokens, n_tokens)
        start_char = offsets[start_tok][0]
        end_char = offsets[end_tok - 1][1]
        chunk_text = clean[start_char:end_char].strip()
        if chunk_text:
            total_tok = len(tokenizer.encode(chunk_text, add_special_tokens=True, truncation=False))
            # Safety guard: if whitespace stripping / word boundary re-tokenization adds 1-2 tokens,
            # shrink end_tok until total_tok <= MAX_LEN.
            while total_tok > MAX_LEN and end_tok - 1 > start_tok:
                end_tok -= 1
                end_char = offsets[end_tok - 1][1]
                chunk_text = clean[start_char:end_char].strip()
                total_tok = len(tokenizer.encode(chunk_text, add_special_tokens=True, truncation=False))
            chunks.append((start_char, end_char, chunk_text, total_tok))
        if end_tok >= n_tokens:
            break
        start_tok = min(start_tok + step, end_tok)

    return chunks


def scan_document(filename: str, data: bytes, scanner: PromptScanner) -> dict[str, object]:
    """Extract text in memory, split into overlapping token chunks (<=256 tokens), scan each."""
    text, file_type, page_count = extract_document_text(filename, data)
    tokenizer = scanner.tokenizer or _load_tokenizer_cached(str(scanner.distilbert_dir))
    raw_chunks = split_into_chunks(text, tokenizer)

    scanned_chunks: list[dict[str, object]] = []
    strictest_verdict = "ALLOW"
    strictest_reason = "No suspicious patterns detected in any chunk."
    max_regex = 0.0
    max_tfidf = 0.0
    max_distilbert = 0.0
    max_piguard: float | None = None
    max_regex_verdict = "safe"

    for idx, (start_char, end_char, chunk_text, token_count) in enumerate(raw_chunks, start=1):
        res = scanner.scan(chunk_text, persist=False)
        verdict = str(res["verdict"])
        scores = res["scores"]
        reason = str(res["reason"])

        max_regex = max(max_regex, float(scores["regex"]))
        max_tfidf = max(max_tfidf, float(scores["tfidf"]))
        max_distilbert = max(max_distilbert, float(scores["distilbert"]))
        if scores.get("piguard") is not None:
            pg_val = float(scores["piguard"])
            max_piguard = pg_val if max_piguard is None else max(max_piguard, pg_val)
        if VERDICT_SEVERITY.get(
            {"safe": "ALLOW", "suspicious": "FLAG", "blocked": "BLOCK"}.get(str(scores["regex_verdict"]), "ALLOW"),
            0,
        ) > VERDICT_SEVERITY.get(
            {"safe": "ALLOW", "suspicious": "FLAG", "blocked": "BLOCK"}.get(max_regex_verdict, "ALLOW"),
            0,
        ):
            max_regex_verdict = str(scores["regex_verdict"])

        if VERDICT_SEVERITY[verdict] > VERDICT_SEVERITY[strictest_verdict]:
            strictest_verdict = verdict
            strictest_reason = f"Chunk {idx}: {reason}"

        scanned_chunks.append(
            {
                "index": idx,
                "start_char": start_char,
                "end_char": end_char,
                "token_count": token_count,
                "verdict": verdict,
                "reason": reason,
                "scores": scores,
                "text": mask_secrets(chunk_text),
            }
        )

    flagged_count = sum(1 for c in scanned_chunks if c["verdict"] == "FLAG")
    blocked_count = sum(1 for c in scanned_chunks if c["verdict"] == "BLOCK")

    return {
        "filename": Path(filename or "document").name,
        "file_type": file_type,
        "size_bytes": len(data),
        "page_count": page_count,
        "total_chars": len(text),
        "chunk_size": MAX_CONTENT_TOKENS,
        "chunk_overlap": TOKEN_OVERLAP,
        "chunk_count": len(scanned_chunks),
        "flagged_chunks": flagged_count,
        "blocked_chunks": blocked_count,
        "verdict": strictest_verdict,
        "document_rejected": strictest_verdict in {"FLAG", "BLOCK"},
        "reason": strictest_reason,
        "max_scores": {
            "regex": round(max_regex, 4),
            "regex_verdict": max_regex_verdict,
            "tfidf": round(max_tfidf, 4),
            "distilbert": round(max_distilbert, 4),
            "piguard": None if max_piguard is None else round(max_piguard, 4),
        },
        "thresholds": {
            "tfidf": scanner.tfidf_threshold,
            "distilbert": scanner.distilbert_threshold,
            "piguard": scanner.piguard_threshold,
        },
        "chunks": scanned_chunks,
    }
