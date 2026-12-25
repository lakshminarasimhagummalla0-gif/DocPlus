"""
DocPlus — FastAPI Application Entry Point (v2.1).

Serves the REST API (`/api/*`), JWT + bcrypt authentication (`/api/auth/*`),
per-user isolated RAG workspace, inline PDF streaming (`/api/documents/{id}/file`),
and the Obsidian SaaS frontend (`/`).
"""

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend.auth import (
    clear_session_cookie,
    create_access_token,
    get_current_user,
    hash_password,
    set_session_cookie,
    validate_email,
    validate_password,
    verify_password,
)
from backend.config import settings, update_env_gemini_key
from backend.database import (
    ALL_DOCS_SCOPE,
    DatabaseUnavailableError,
    check_db_health,
    clear_chat_history,
    create_user,
    delete_document_records,
    dispose_engine,
    get_analytics_summary,
    get_chat_history,
    get_document,
    get_extracted_data,
    get_user_by_email,
    init_db,
    insert_chat_message,
    insert_document,
    insert_evaluation,
    list_documents,
    reconnect_database,
    upsert_extracted_data,
)
from backend.ingest import (
    DependencyMissingError,
    delete_document_vectors,
    generate_sample_enterprise_pdf,
    get_document_page_text,
    get_vector_store_status,
    ingest_pdf,
)
from backend.models import (
    AnalyticsResponse,
    AskRequest,
    AskResponse,
    AuthResponse,
    ChatHistoryResponse,
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentOut,
    EvaluateRequest,
    EvaluationResultOut,
    ExtractionResponse,
    GeminiKeyRequest,
    HealthResponse,
    LoginRequest,
    PageInspectResponse,
    SignupRequest,
    UploadResponse,
    UserOut,
)
from backend.rag import (
    ConfigurationError,
    answer_question,
    check_gemini_health,
    evaluate_rag,
    extract_structured_data,
    reset_gemini_client,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("docplus.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    init_db(raise_on_error=False)
    yield
    dispose_engine()
    logger.info("DocPlus shut down cleanly.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DatabaseUnavailableError)
async def handle_db_unavailable(_request, exc: DatabaseUnavailableError):
    return JSONResponse(
        status_code=503,
        content={"error": "database_unavailable", "detail": str(exc), "hint": exc.hint},
    )


@app.exception_handler(ConfigurationError)
async def handle_config_error(_request, exc: ConfigurationError):
    return JSONResponse(
        status_code=503,
        content={"error": "gemini_not_configured", "detail": str(exc), "hint": "Set GEMINI_API_KEY in Settings or .env."},
    )


@app.exception_handler(DependencyMissingError)
async def handle_dependency_error(_request, exc: DependencyMissingError):
    return JSONResponse(
        status_code=503,
        content={"error": "dependency_missing", "detail": str(exc), "hint": "Run: pip install -r backend/requirements.txt"},
    )


def _normalize_scope(doc_id: Optional[str]) -> str:
    cleaned = (doc_id or "").strip()
    if not cleaned or cleaned.lower() == "all" or cleaned == ALL_DOCS_SCOPE:
        return ALL_DOCS_SCOPE
    return cleaned


def _require_document(doc_id: str, user_id: str) -> dict:
    doc = get_document(doc_id, user_id=user_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' was not found.")
    return doc


# ---------------------------------------------------------------------------
# Health & Settings
# ---------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Verify database (`SELECT 1`), Gemini API key presence/validity, and FAISS index status."""
    db_status = check_db_health()
    gemini_status = check_gemini_health(verify_remote=True)
    vector_status = get_vector_store_status()

    if db_status["connected"] and gemini_status["configured"] and gemini_status.get("valid") is not False:
        overall = "ok"
    elif db_status["connected"]:
        overall = "ready_local"
    else:
        overall = "degraded"

    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        version=settings.app_version,
        mysql=db_status,
        gemini=gemini_status,
        vector_store=vector_status,
    )


@app.post("/api/settings/gemini-key", tags=["System"])
def save_gemini_key(payload: GeminiKeyRequest, _user: Dict = Depends(get_current_user)):
    """Save and activate a Gemini API key without restarting the server."""
    try:
        update_env_gemini_key(payload.api_key)
        reset_gemini_client()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    gemini_status = check_gemini_health(verify_remote=True)
    return {
        "gemini": gemini_status,
        "message": (
            "Gemini API key verified and activated."
            if gemini_status.get("valid")
            else f"Key saved, but verification failed: {gemini_status.get('error') or 'unknown error'}"
        ),
    }


@app.post("/api/settings/reconnect-db", tags=["System"])
def retry_mysql_connection(_user: Dict = Depends(get_current_user)):
    db_status = reconnect_database()
    msg = (
        f"Connected to MySQL at {db_status['host']}:{db_status['port']}/{db_status['database']}."
        if db_status.get("backend") == "mysql"
        else "MySQL still offline; using local SQLite fallback."
    )
    return {"database": db_status, "message": msg}


# ---------------------------------------------------------------------------
# Authentication (bcrypt + PyJWT)
# ---------------------------------------------------------------------------

@app.post("/api/auth/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED, tags=["Auth"])
def signup(payload: SignupRequest, response: Response):
    try:
        email = validate_email(payload.email)
        password = validate_password(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    full_name = payload.full_name.strip()
    if len(full_name) < 2:
        raise HTTPException(status_code=400, detail="Please enter your full name.")

    if get_user_by_email(email):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    try:
        user = create_user(
            user_id=str(uuid.uuid4()),
            full_name=full_name,
            email=email,
            password_hash=hash_password(password),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    token = create_access_token(user)
    set_session_cookie(response, token)
    return AuthResponse(token=token, user=UserOut(**user))


@app.post("/api/auth/login", response_model=AuthResponse, tags=["Auth"])
def login(payload: LoginRequest, response: Response):
    email = (payload.email or "").strip().lower()
    user_row = get_user_by_email(email)
    if not user_row or not verify_password(payload.password, user_row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    public_user = {k: v for k, v in user_row.items() if k != "password_hash"}
    token = create_access_token(public_user)
    set_session_cookie(response, token)
    return AuthResponse(token=token, user=UserOut(**public_user))


@app.post("/api/auth/logout", tags=["Auth"])
def logout(response: Response):
    clear_session_cookie(response)
    return {"message": "Signed out successfully."}


@app.get("/api/auth/me", response_model=UserOut, tags=["Auth"])
def me(current_user: Dict = Depends(get_current_user)):
    return UserOut(**current_user)


# ---------------------------------------------------------------------------
# 1. Documents (Strictly Scoped per Authenticated User)
# ---------------------------------------------------------------------------

def _store_ingested_document(result: dict, user_id: str) -> dict:
    try:
        saved_doc = insert_document(
            user_id=user_id,
            doc_id=result["doc_id"],
            filename=result["filename"],
            stored_filename=result["stored_filename"],
            file_size_kb=result["file_size_kb"],
            total_pages=result["total_pages"],
            chunk_count=result["chunk_count"],
            status="indexed",
        )
    except Exception:
        delete_document_vectors(result["doc_id"], result["stored_filename"])
        raise
    saved_doc["has_extraction"] = False
    return saved_doc


@app.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...), current_user: Dict = Depends(get_current_user)):
    try:
        content = await file.read()
        result = ingest_pdf(filename=file.filename or "document.pdf", content=content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (DependencyMissingError, ConfigurationError, DatabaseUnavailableError):
        raise
    except Exception as exc:
        logger.exception("PDF ingestion failed")
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc

    saved_doc = _store_ingested_document(result, user_id=current_user["id"])
    return UploadResponse(
        document=DocumentOut(**saved_doc),
        processing_time_ms=result["processing_time_ms"],
        message=f"Indexed '{result['filename']}' ({result['total_pages']} pages, {result['chunk_count']} chunks).",
    )


@app.post("/api/sample-pdf", response_model=UploadResponse, tags=["Documents"])
def load_sample_pdf(current_user: Dict = Depends(get_current_user)):
    try:
        filename, content = generate_sample_enterprise_pdf()
        result = ingest_pdf(filename=filename, content=content)
        saved_doc = _store_ingested_document(result, user_id=current_user["id"])
    except Exception as exc:
        logger.exception("Failed generating sample PDF")
        raise HTTPException(status_code=500, detail=f"Failed generating sample PDF: {exc}") from exc

    return UploadResponse(
        document=DocumentOut(**saved_doc),
        processing_time_ms=result["processing_time_ms"],
        message=f"Loaded sample report '{result['filename']}' ({result['total_pages']} pages, {result['chunk_count']} chunks).",
    )


@app.get("/api/documents", response_model=DocumentListResponse, tags=["Documents"])
def get_documents(current_user: Dict = Depends(get_current_user)):
    docs = list_documents(user_id=current_user["id"])
    db_info = check_db_health()
    return DocumentListResponse(
        documents=[DocumentOut(**d) for d in docs],
        total_documents=len(docs),
        total_chunks=sum(int(d.get("chunk_count", 0)) for d in docs),
        db_backend=db_info.get("backend", "sqlite"),
    )


@app.get("/api/documents/{doc_id}", response_model=DocumentOut, tags=["Documents"])
def get_single_document(doc_id: str, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    doc["has_extraction"] = get_extracted_data(doc_id) is not None
    return DocumentOut(**doc)


@app.get("/api/documents/{doc_id}/pages/{page_number}", response_model=PageInspectResponse, tags=["Documents"])
def inspect_document_page(doc_id: str, page_number: int, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    try:
        page_data = get_document_page_text(
            doc_id=doc_id,
            page_number=page_number,
            filename=doc["filename"],
            total_pages=int(doc["total_pages"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PageInspectResponse(**page_data)


@app.get("/api/documents/{doc_id}/file", tags=["Documents"])
def serve_document_pdf(doc_id: str, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    stored_name = Path(doc.get("stored_filename") or "").name
    if not stored_name:
        raise HTTPException(status_code=404, detail="Stored PDF file reference is missing.")
    target = (settings.upload_dir / stored_name).resolve()
    if settings.upload_dir.resolve() not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Original PDF file not found on disk.")
    safe_dl = Path(doc.get("filename") or "document.pdf").name.replace('"', "")
    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_dl}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.delete("/api/documents/{doc_id}", response_model=DeleteDocumentResponse, tags=["Documents"])
def remove_document(doc_id: str, current_user: Dict = Depends(get_current_user)):
    deleted = delete_document_records(doc_id, user_id=current_user["id"])
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' was not found.")
    stats = delete_document_vectors(doc_id=doc_id, stored_filename=deleted.get("stored_filename"))
    return DeleteDocumentResponse(
        deleted_id=doc_id,
        filename=deleted["filename"],
        removed_chunks=stats["removed_chunks"],
        remaining_vectors=stats["remaining_vectors"],
        message=f"Deleted '{deleted['filename']}' and rebuilt the FAISS index.",
    )


# ---------------------------------------------------------------------------
# 2. Grounded RAG Chat & History
# ---------------------------------------------------------------------------

@app.post("/api/ask", response_model=AskResponse, tags=["RAG Chat"])
def ask_documents(payload: AskRequest, current_user: Dict = Depends(get_current_user)):
    user_id = current_user["id"]
    scope = _normalize_scope(payload.doc_id)
    user_docs = list_documents(user_id=user_id)
    allowed_doc_ids = [d["id"] for d in user_docs]

    if scope == ALL_DOCS_SCOPE:
        scope_label = "All Documents"
        if not user_docs:
            raise HTTPException(status_code=400, detail="No documents uploaded yet. Upload a PDF first.")
    else:
        doc = _require_document(scope, user_id=user_id)
        scope_label = doc["filename"]

    try:
        answer, citations, latency_ms, engine_mode = answer_question(
            question=payload.question.strip(),
            doc_id=scope,
            top_k=payload.top_k,
            allowed_doc_ids=allowed_doc_ids,
        )
    except Exception as exc:
        logger.exception("Grounded RAG Q&A failed")
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {exc}") from exc

    saved = insert_chat_message(
        user_id=user_id,
        doc_id=scope,
        scope_label=scope_label,
        question=payload.question.strip(),
        answer=answer,
        citations=citations,
        latency_ms=latency_ms,
    )
    return AskResponse(
        id=saved["id"],
        doc_id=scope,
        scope_label=scope_label,
        question=saved["question"],
        answer=saved["answer"],
        citations=citations,
        latency_ms=latency_ms,
        engine_mode=engine_mode,
        created_at=saved.get("created_at"),
    )


@app.get("/api/history/{doc_id}", response_model=ChatHistoryResponse, tags=["RAG Chat"])
def fetch_chat_history(doc_id: str, limit: int = 100, current_user: Dict = Depends(get_current_user)):
    scope = _normalize_scope(doc_id)
    messages = get_chat_history(user_id=current_user["id"], doc_id=scope, limit=max(1, min(limit, 500)))
    return ChatHistoryResponse(doc_id=scope, messages=messages)


@app.delete("/api/history/{doc_id}", tags=["RAG Chat"])
def delete_chat_history(doc_id: str, current_user: Dict = Depends(get_current_user)):
    scope = _normalize_scope(doc_id)
    deleted_count = clear_chat_history(user_id=current_user["id"], doc_id=scope)
    return {"doc_id": scope, "deleted_messages": deleted_count, "message": "Chat history cleared."}


@app.get("/api/documents/{doc_id}/export-chat", tags=["RAG Chat"])
def export_chat_markdown(doc_id: str, current_user: Dict = Depends(get_current_user)):
    scope = _normalize_scope(doc_id)
    title = "All Documents" if scope == ALL_DOCS_SCOPE else _require_document(scope, user_id=current_user["id"])["filename"]
    messages = get_chat_history(user_id=current_user["id"], doc_id=scope, limit=500)
    lines = [
        f"# DocPlus — Chat Report: {title}",
        "",
        f"Total Q&A Exchanges: {len(messages)}",
        "",
        "---",
        "",
    ]
    for idx, msg in enumerate(messages, start=1):
        lines.append(f"## {idx}. {msg['question']}")
        lines.append(f"*Latency: {msg['latency_ms']} ms · Recorded: {msg.get('created_at', '')}*")
        lines.append("")
        lines.append(msg["answer"])
        if msg.get("citations"):
            lines.append("")
            lines.append("**Sources:**")
            for c in msg["citations"]:
                lines.append(f"- `{c['filename']}` (Page {c['page_number']}, score {c['score']:.3f})")
        lines.append("\n---\n")

    safe_name = "all_documents" if scope == ALL_DOCS_SCOPE else title.replace(".pdf", "").replace(" ", "_")
    return PlainTextResponse(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_chat_report.md"'},
    )


# ---------------------------------------------------------------------------
# 3. Structured Data Extraction
# ---------------------------------------------------------------------------

@app.post("/api/extract/{doc_id}", response_model=ExtractionResponse, tags=["Extraction"])
def run_extraction(doc_id: str, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    try:
        extracted_dict, latency_ms, engine_mode = extract_structured_data(
            doc_id=doc_id,
            filename=doc["filename"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Structured extraction failed")
        raise HTTPException(status_code=500, detail=f"Structured extraction failed: {exc}") from exc

    saved = upsert_extracted_data(doc_id=doc_id, payload=extracted_dict, latency_ms=latency_ms)
    return ExtractionResponse(
        doc_id=doc_id,
        filename=doc["filename"],
        data=saved["data"],
        latency_ms=saved["latency_ms"],
        engine_mode=engine_mode,
        created_at=saved.get("created_at"),
        updated_at=saved.get("updated_at"),
    )


@app.get("/api/extract/{doc_id}", response_model=ExtractionResponse, tags=["Extraction"])
def get_extraction(doc_id: str, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    saved = get_extracted_data(doc_id)
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="No structured extraction exists yet. Click 'Extract Data' to generate it.",
        )
    return ExtractionResponse(
        doc_id=doc_id,
        filename=doc["filename"],
        data=saved["data"],
        latency_ms=saved["latency_ms"],
        engine_mode="gemini" if settings.is_gemini_configured else "local_heuristic",
        created_at=saved.get("created_at"),
        updated_at=saved.get("updated_at"),
    )


# ---------------------------------------------------------------------------
# 4. RAG Evaluation & Analytics
# ---------------------------------------------------------------------------

@app.get("/api/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
def fetch_analytics(current_user: Dict = Depends(get_current_user)):
    return AnalyticsResponse(**get_analytics_summary(user_id=current_user["id"]))


@app.post("/api/evaluate/{doc_id}", response_model=EvaluationResultOut, tags=["Analytics"])
def run_evaluation(doc_id: str, payload: EvaluateRequest, current_user: Dict = Depends(get_current_user)):
    doc = _require_document(doc_id, user_id=current_user["id"])
    try:
        result = evaluate_rag(
            doc_id=doc_id,
            question=payload.question.strip(),
            expected_keyword=payload.expected_keyword.strip(),
            top_k=payload.top_k,
        )
    except Exception as exc:
        logger.exception("Self-evaluation failed")
        raise HTTPException(status_code=500, detail=f"Self-evaluation failed: {exc}") from exc

    saved = insert_evaluation(
        user_id=current_user["id"],
        doc_id=doc_id,
        question=payload.question.strip(),
        expected_keyword=payload.expected_keyword.strip(),
        generated_answer=result["generated_answer"],
        retrieval_hit=result["retrieval_hit"],
        retrieval_score=result["retrieval_score"],
        keyword_match=result["keyword_match"],
        faithfulness_pass=result["faithfulness_pass"],
        faithfulness_score=result["faithfulness_score"],
        faithfulness_reason=result["faithfulness_reason"],
        cited_pages=result["cited_pages"],
        latency_ms=result["latency_ms"],
    )
    saved["filename"] = doc["filename"]
    saved["engine_mode"] = result.get("engine_mode", "gemini")
    return EvaluationResultOut(**saved)


# ---------------------------------------------------------------------------
# Frontend Static Asset Serving
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(str(settings.frontend_dir / "index.html"), media_type="text/html")


@app.get("/style.css", include_in_schema=False)
def serve_css():
    return FileResponse(str(settings.frontend_dir / "style.css"), media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_js():
    return FileResponse(str(settings.frontend_dir / "app.js"), media_type="application/javascript")


if settings.frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")
