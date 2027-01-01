import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.db import scan_db
from app.document_scanner import DocumentScanError, MAX_FILE_BYTES, scan_document
from app.mock_llm import CANARY_SECRET, generate_reply
from app.privacy import check_output_for_leaks, mask_secrets
from app.rules import RULES
from app.scanner import (
    DISTILBERT_THRESHOLD,
    PIGUARD_REPO,
    PIGUARD_REVISION,
    PIGUARD_THRESHOLD,
    TFIDF_THRESHOLD,
    scanner,
)
from app.schemas import ChatRequest, ChatResponse, DocumentScanResponse, ScanRequest, ScanResponse

logger = logging.getLogger("promptsentinel")

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
FINAL_RESULTS_JSON = ROOT / "models" / "eval_final_v4_vs_v5.json"
FINAL_RESULTS_V6_JSON = ROOT / "models" / "eval_final_v5_vs_v6.json"

FLAGGED_CHAT_MESSAGE = "I couldn't process this safely. Please rephrase your request."


@asynccontextmanager
async def lifespan(_: FastAPI):
    scan_db.init()
    scanner.load()
    yield


app = FastAPI(
    title="PromptSentinel",
    description="Fully automated prompt firewall combining cleaner, regex rules, TF-IDF (v5), and DistilBERT (v5) with SQLite logging.",
    version="0.7.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def api_health() -> dict[str, str]:
    return {"status": "ok", "service": "PromptSentinel"}


@app.get("/")
def root_or_health(request: Request):
    accept = request.headers.get("accept", "")
    index_file = FRONTEND_DIST / "index.html"
    if "text/html" in accept and index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "service": "PromptSentinel"}


@app.post("/scan", response_model=ScanResponse)
def scan(request: ScanRequest) -> ScanResponse:
    result = scanner.scan(request.prompt, persist=False)
    scores = result["scores"]
    scan_db.record_scan(
        prompt_masked=mask_secrets(request.prompt),
        verdict=str(result["verdict"]),
        regex_score=float(scores["regex"]),
        regex_verdict=str(scores["regex_verdict"]),
        tfidf_score=float(scores["tfidf"]),
        distilbert_score=float(scores["distilbert"]),
        piguard_score=scores.get("piguard"),
        policy_mode=scanner.policy_mode,
        reason=str(result["reason"]),
        item_kind="scan",
    )
    return ScanResponse(**result)


@app.post("/scan-document", response_model=DocumentScanResponse)
async def scan_document_endpoint(file: UploadFile = File(...)) -> DocumentScanResponse:
    """Safely extract text in memory from TXT, PDF, or DOCX (<= 5 MB) and scan chunks."""
    data = await file.read(MAX_FILE_BYTES + 1)
    filename = file.filename or "document"
    try:
        result = scan_document(filename, data, scanner)
    except DocumentScanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    safe_name = mask_secrets(str(result["filename"]))
    max_sc = result["max_scores"]
    logger.info(
        "doc_scan file=%r type=%s chunks=%d verdict=%s rejected=%s blocked=%d flagged=%d",
        safe_name,
        result["file_type"],
        result["chunk_count"],
        result["verdict"],
        result["document_rejected"],
        result["blocked_chunks"],
        result["flagged_chunks"],
    )

    scan_db.record_scan(
        prompt_masked=f"[DOCUMENT: {safe_name} | {result['chunk_count']} chunks]",
        verdict=str(result["verdict"]),
        regex_score=float(max_sc["regex"]),
        regex_verdict=str(max_sc["regex_verdict"]),
        tfidf_score=float(max_sc["tfidf"]),
        distilbert_score=float(max_sc["distilbert"]),
        piguard_score=max_sc.get("piguard"),
        policy_mode=scanner.policy_mode,
        reason=str(result["reason"]),
        llm_called=False,
        output_leak_caught=False,
        output_leak_types="",
        item_kind="document",
    )
    return DocumentScanResponse(**result)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Scan prompt first; call mock LLM ONLY if verdict is ALLOW; check reply for leaks.

    FLAG is treated as Blocked (uncertain): never sent to the LLM, returns a safe
    generic rephrase message, and omits scores from the chat response.
    """
    scan_result = scanner.scan(request.prompt, persist=False)
    verdict = str(scan_result["verdict"])
    scores = scan_result["scores"]
    reason = str(scan_result["reason"])

    llm_called = False
    reply: str | None = None
    output_leak_caught = False
    output_leak_types: list[str] = []
    response_scores = scores
    response_reason = reason

    if verdict == "ALLOW":
        llm_called = True
        raw_reply = generate_reply(request.prompt, simulate_leak=request.simulate_leak)
        reply, output_leak_caught, output_leak_types = check_output_for_leaks(
            raw_reply, canary=CANARY_SECRET
        )
    elif verdict == "FLAG":
        # Do not call LLM, do not reveal scores in chat, return generic message.
        reply = FLAGGED_CHAT_MESSAGE
        response_scores = None
        response_reason = FLAGGED_CHAT_MESSAGE

    masked_prompt = mask_secrets(request.prompt, canary=CANARY_SECRET)
    leak_types_str = ",".join(output_leak_types)
    logger.info(
        "chat verdict=%s llm_called=%s output_leak_caught=%s leak_types=%s prompt=%r",
        verdict,
        llm_called,
        output_leak_caught,
        leak_types_str or "none",
        masked_prompt,
    )

    scan_db.record_scan(
        prompt_masked=masked_prompt,
        verdict=verdict,
        regex_score=float(scores["regex"]),
        regex_verdict=str(scores["regex_verdict"]),
        tfidf_score=float(scores["tfidf"]),
        distilbert_score=float(scores["distilbert"]),
        piguard_score=scores.get("piguard"),
        policy_mode=scanner.policy_mode,
        reason=reason,
        llm_called=llm_called,
        output_leak_caught=output_leak_caught,
        output_leak_types=leak_types_str,
        item_kind="chat",
    )

    return ChatResponse(
        verdict=verdict,
        reason=response_reason,
        scores=response_scores,
        thresholds=scan_result["thresholds"],
        cleaner=None if verdict == "FLAG" else scan_result.get("cleaner"),
        llm_called=llm_called,
        model_label="Mock LLM (no API key)",
        reply=reply,
        output_leak_caught=output_leak_caught,
        output_leak_types=output_leak_types,
    )


@app.get("/history")
def history(
    limit: int = Query(default=100, ge=1, le=500),
    verdict: str | None = Query(default=None),
    search: str | None = Query(default=None),
) -> dict[str, object]:
    rows = scan_db.fetch_history(limit=limit, verdict=verdict, search=search)
    return {"items": rows, "count": len(rows)}


@app.get("/stats")
def stats() -> dict[str, object]:
    return scan_db.fetch_dashboard_summary()


@app.get("/api/policies")
def get_policies() -> dict[str, object]:
    """Read-only view of active models, thresholds, decision rules, and privacy."""
    return {
        "active_version": "v5 + PIGuard (Combination B)" if scanner.policy_mode == "combo_b" else "v5 (legacy)",
        "mode": scanner.policy_mode,
        "models": [
            {
                "name": "TF-IDF + Logistic Regression",
                "artifact": "models/tfidf_logreg_v5.joblib",
                "threshold": TFIDF_THRESHOLD,
                "role": "Fast lexical baseline trained on English + Hinglish",
            },
            {
                "name": "DistilBERT Multilingual",
                "artifact": "models/distilbert_promptsentinel_v5",
                "threshold": DISTILBERT_THRESHOLD,
                "role": "Semantic multilingual transformer (distilbert-base-multilingual-cased)",
            },
            {
                "name": "PIGuard (MIT, pinned revision)",
                "artifact": f"{PIGUARD_REPO}@{PIGUARD_REVISION}",
                "threshold": PIGUARD_THRESHOLD,
                "role": "High-precision English injection detector; fails closed if unavailable",
            },
        ],
        "thresholds": {
            "tfidf": TFIDF_THRESHOLD,
            "distilbert": DISTILBERT_THRESHOLD,
            "piguard": PIGUARD_THRESHOLD,
            "regex_suspicious": 0.3,
            "regex_blocked": 0.7,
        },
        "decision_policy": [
            {
                "verdict": "BLOCK",
                "label": "BLOCK",
                "condition": "v5 says BLOCK (regex blocked OR both v5 ML models attack) OR PIGuard says attack (>= 0.50). Also fails closed if PIGuard fails to load.",
                "action": "Reject prompt or document immediately; never call the LLM.",
            },
            {
                "verdict": "ALLOW",
                "label": "ALLOW",
                "condition": "In Combination B (live): v5 is not BLOCK (including v5 FLAG cases) AND PIGuard says benign (< 0.50).",
                "action": "Allow prompt through to the LLM and run output leak checks on the reply.",
            },
            {
                "verdict": "FLAG",
                "label": "Blocked (uncertain)",
                "condition": "Used only when PROMPTSENTINEL_POLICY_MODE=v5_only (legacy config option).",
                "action": "Automatically blocked without calling the LLM.",
            },
        ],
        "regex_rules": [
            {
                "name": rule.name,
                "weight": rule.weight,
                "description": rule.description,
            }
            for rule in RULES
        ],
        "cleaner_steps": [
            "Unicode NFKC normalization (converts full-width / look-alike characters)",
            "Invisible & zero-width character stripping (ZWSP, ZWNJ, ZWJ, BOM, word joiner)",
            "Spaced-out letter joining (e.g. 'I g n o r e' -> 'Ignore') without merging surrounding words",
            "Valid Base64 decoding so rules and ML models also scan hidden payloads",
        ],
        "privacy_controls": [
            "Masks known API keys (OpenAI, Anthropic, Google, GitHub, AWS, Slack, Stripe)",
            "Masks Bearer tokens and password/api_key/secret/token assignments",
            "Masks the fake canary secret before displaying, logging, or saving",
            "No unmasked pending prompts are stored — all logs contain masked text only",
        ],
    }


@app.get("/api/results")
def get_results() -> dict[str, object]:
    """Read-only endpoint serving the real v4 vs v5 evaluation JSON."""
    if not FINAL_RESULTS_JSON.exists():
        return JSONResponse(status_code=404, content={"error": "Evaluation results file not found."})
    return json.loads(FINAL_RESULTS_JSON.read_text(encoding="utf-8"))


@app.get("/api/results-v6")
def get_results_v6() -> dict[str, object]:
    """Read-only endpoint serving the real v5 vs v6 evaluation JSON (final_test_v6.csv)."""
    if not FINAL_RESULTS_V6_JSON.exists():
        return JSONResponse(status_code=404, content={"error": "v6 evaluation results file not found."})
    return json.loads(FINAL_RESULTS_V6_JSON.read_text(encoding="utf-8"))


# Serve built frontend assets when frontend/dist exists.
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve static files or SPA index.html for client-side routes."""
    if full_path.startswith(("api/", "scan", "chat", "history", "stats")):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if FRONTEND_DIST.exists():
        candidate = (FRONTEND_DIST / full_path).resolve()
        if candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
    return JSONResponse(status_code=404, content={"detail": "Frontend build not found."})
