from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    prompt: str = Field(..., description="The prompt text to scan for attacks or risky patterns.")


class LayerScores(BaseModel):
    regex: float = Field(..., ge=0.0, le=1.0, description="Regex rule score (0.0 to 1.0).")
    regex_verdict: str = Field(..., description="Regex verdict: 'safe', 'suspicious', or 'blocked'.")
    tfidf: float = Field(..., ge=0.0, le=1.0, description="TF-IDF + Logistic Regression attack probability.")
    distilbert: float = Field(..., ge=0.0, le=1.0, description="DistilBERT multilingual attack probability.")
    piguard: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="PIGuard attack probability (None if v5_only mode or failed to load).",
    )


class CleanerSummary(BaseModel):
    changed: bool = Field(..., description="True if Unicode normalization, zero-width removal, or spaced-letter joining changed the prompt.")
    decoded_base64_count: int = Field(..., ge=0, description="Number of valid printable Base64 chunks decoded.")
    cleaned_masked: str = Field(..., description="Cleaned prompt preview with secrets masked.")


class ScanResponse(BaseModel):
    verdict: str = Field(..., description="Final decision: 'ALLOW', 'FLAG', or 'BLOCK'.")
    reason: str = Field(..., description="Simple explanation of why the decision was made.")
    scores: LayerScores = Field(..., description="Individual scores from each detection layer.")
    thresholds: dict[str, float] = Field(..., description="Fixed ML thresholds used for the decision.")
    cleaner: CleanerSummary | None = Field(default=None, description="Summary of what the text cleaner did.")


class ChatRequest(BaseModel):
    prompt: str = Field(..., description="The user prompt to scan and optionally send to the LLM.")
    simulate_leak: bool = Field(
        default=False,
        description="Demo switch: ask the mock LLM to leak the canary secret so output checking can be demonstrated.",
    )


class ChatResponse(BaseModel):
    verdict: str = Field(..., description="Final input firewall decision: 'ALLOW', 'FLAG', or 'BLOCK'.")
    reason: str = Field(..., description="Simple explanation of why the input decision was made.")
    scores: LayerScores | None = Field(
        default=None,
        description="Individual scores from each detection layer (omitted for FLAG in Protected Chat).",
    )
    thresholds: dict[str, float] = Field(..., description="Fixed ML thresholds used for the decision.")
    llm_called: bool = Field(..., description="True only when verdict is 'ALLOW' and the mock LLM was called.")
    model_label: str = Field(..., description="Label identifying the LLM backend (mock LLM for Stage 1).")
    reply: str | None = Field(default=None, description="Safe, redacted LLM reply (None if FLAG or BLOCK).")
    output_leak_caught: bool = Field(
        default=False,
        description="True if the output check caught and hid a canary, password, API key, or token.",
    )
    output_leak_types: list[str] = Field(
        default_factory=list,
        description="Types of secrets caught in the LLM reply (e.g. canary, password, api_key, token).",
    )
    cleaner: CleanerSummary | None = Field(default=None, description="Summary of what the text cleaner did.")


class DocumentChunkResult(BaseModel):
    index: int
    start_char: int
    end_char: int
    token_count: int | None = None
    verdict: str
    reason: str
    scores: LayerScores
    text: str = Field(..., description="Plain-text chunk preview with secrets masked.")


class DocumentScanResponse(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    page_count: int | None = None
    total_chars: int
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    flagged_chunks: int
    blocked_chunks: int
    verdict: str = Field(..., description="Strictest chunk verdict: 'BLOCK', 'FLAG', or 'ALLOW'.")
    document_rejected: bool = Field(
        default=False,
        description="True when verdict is BLOCK or FLAG (fully automated rejection).",
    )
    reason: str
    max_scores: LayerScores
    thresholds: dict[str, float]
    chunks: list[DocumentChunkResult]
