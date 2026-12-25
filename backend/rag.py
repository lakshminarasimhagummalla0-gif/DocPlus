"""
RAG Engine, Grounded Gemini Q&A, Structured JSON Extraction, and Self-Evaluation for DocPlus.

- Uses lazy `genai.Client(api_key=settings.get_gemini_api_key())` so key updates
  and production OS env vars are picked up cleanly without stale clients.
- Validates Gemini connectivity safely in `check_gemini_health()` (never exposes key).
- Gracefully falls back to real local FAISS extractive retrieval + heuristic parser
  when `GEMINI_API_KEY` is absent or temporarily unreachable.
"""

import hashlib
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.config import settings
from backend.database import ALL_DOCS_SCOPE
from backend.ingest import get_document_text_with_pages, search_chunks
from backend.models import FaithfulnessJudge, StructuredExtraction

logger = logging.getLogger("docplus.rag")

_client_lock = threading.Lock()
_genai_client = None
_cached_api_key = ""

_health_cache_lock = threading.Lock()
_health_cache: Dict[str, Any] = {"fingerprint": "", "checked_at": 0.0, "valid": None, "error": None}
_HEALTH_CACHE_TTL_SEC = 60.0

_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "and",
    "or", "but", "if", "this", "that", "these", "those", "it", "its", "they",
    "their", "there", "has", "have", "had", "do", "does", "did", "can", "could",
    "should", "would", "will", "shall", "not", "no", "also", "about", "into",
    "what", "which", "who", "whom", "when", "where", "why", "how", "all", "any",
    "give", "list", "show", "tell", "find", "me", "please", "document", "pdf",
}


class ConfigurationError(RuntimeError):
    """Raised when Gemini is explicitly required but missing."""


def reset_gemini_client() -> None:
    """Clear cached client and health cache after GEMINI_API_KEY changes."""
    global _genai_client, _cached_api_key
    with _client_lock:
        _genai_client = None
        _cached_api_key = ""
    with _health_cache_lock:
        _health_cache.update({"fingerprint": "", "checked_at": 0.0, "valid": None, "error": None})


def _get_gemini_client():
    """Lazily initialize `google.genai.Client` using the active cleaned API key."""
    global _genai_client, _cached_api_key
    api_key = settings.get_gemini_api_key()
    if not api_key:
        raise ConfigurationError("GEMINI_API_KEY is not configured.")
    with _client_lock:
        if _genai_client is None or _cached_api_key != api_key:
            from google import genai  # type: ignore

            _genai_client = genai.Client(api_key=api_key)
            _cached_api_key = api_key
    return _genai_client


def _get_genai_types():
    from google.genai import types  # type: ignore

    return types


def check_gemini_health(verify_remote: bool = True) -> Dict[str, Any]:
    """
    Verify Gemini API key presence and (when configured) perform a cached
    lightweight remote check without ever returning or logging the key itself.
    """
    api_key = settings.get_gemini_api_key()
    if not api_key:
        return {
            "configured": False,
            "valid": False,
            "model": settings.gemini_model,
            "mode": "local_extractive",
            "error": "GEMINI_API_KEY is not set or still uses a placeholder value.",
        }

    if not verify_remote:
        return {
            "configured": True,
            "valid": None,
            "model": settings.gemini_model,
            "mode": "gemini",
            "error": None,
        }

    fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    now = time.monotonic()
    with _health_cache_lock:
        if (
            _health_cache["fingerprint"] == fingerprint
            and (now - _health_cache["checked_at"]) < _HEALTH_CACHE_TTL_SEC
        ):
            return {
                "configured": True,
                "valid": _health_cache["valid"],
                "model": settings.gemini_model,
                "mode": "gemini" if _health_cache["valid"] else "local_extractive",
                "error": _health_cache["error"],
            }

    try:
        client = _get_gemini_client()
        # Lightweight metadata read verifying the API key is accepted by Google.
        pager = client.models.list()
        next(iter(pager), None)
        valid = True
        err_msg = None
    except Exception as exc:
        valid = False
        raw_err = str(exc) or exc.__class__.__name__
        # Scrub key if an SDK error ever echoes it back.
        if api_key in raw_err:
            raw_err = raw_err.replace(api_key, "[REDACTED]")
        err_msg = raw_err.splitlines()[0][:200]
        logger.warning("Gemini key health check failed: %s", err_msg)

    with _health_cache_lock:
        _health_cache.update(
            {"fingerprint": fingerprint, "checked_at": now, "valid": valid, "error": err_msg}
        )

    return {
        "configured": True,
        "valid": valid,
        "model": settings.gemini_model,
        "mode": "gemini" if valid else "local_extractive",
        "error": err_msg,
    }


def _build_citations(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = (chunk.get("text") or "").strip()
        snippet = text if len(text) <= 520 else text[:517].rstrip() + "..."
        citations.append(
            {
                "citation_id": idx,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "page_number": int(chunk["page_number"]),
                "score": float(chunk["score"]),
                "snippet": snippet,
            }
        )
    return citations


def _format_context_block(chunks: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[SOURCE {idx} | File: {chunk['filename']} | Page: {chunk['page_number']} | "
            f"Similarity: {chunk['score']:.4f}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _tokenize_significant(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) > 2 and t not in _STOPWORDS]


def _local_extractive_answer(question: str, chunks: List[Dict[str, Any]], multi_doc: bool) -> str:
    q_tokens = set(_tokenize_significant(question))
    candidates: List[Tuple[float, str, str, int]] = []
    seen: Set[str] = set()

    for chunk in chunks:
        chunk_score = float(chunk.get("score", 0.0))
        page = int(chunk.get("page_number", 1))
        filename = str(chunk.get("filename", "document.pdf"))
        for part in re.split(r"(?<=[.!?])\s+|\n+", chunk.get("text", "")):
            sent = re.sub(r"\s+", " ", part).strip()
            if len(sent) < 24:
                continue
            key = sent.lower()[:90]
            if key in seen:
                continue
            seen.add(key)
            s_tokens = set(_tokenize_significant(sent))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            candidates.append(((overlap * 0.65) + (max(0.0, chunk_score) * 0.35), sent, filename, page))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top = candidates[:5]

    if not top:
        first = chunks[0]
        cite = f"({first['filename']}, Page {first['page_number']})" if multi_doc else f"(Page {first['page_number']})"
        return f"Relevant excerpt found {cite}:\n\n- {first['text'][:380].strip()}"

    bullets = [
        f"- {sent} " + (f"({filename}, Page {page})" if multi_doc else f"(Page {page})")
        for _score, sent, filename, page in top
    ]
    return (
        "### Relevant Document Findings\n"
        + "\n".join(bullets)
        + "\n\n*Mode: Local Extractive FAISS — configure `GEMINI_API_KEY` for full Gemini 2.5 Flash synthesis.*"
    )


def _generate_grounded_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    multi_doc: bool,
) -> Tuple[str, str]:
    if not settings.is_gemini_configured:
        return _local_extractive_answer(question, chunks, multi_doc), "local_extractive"

    try:
        client = _get_gemini_client()
        types = _get_genai_types()

        citation_rule = (
            "Cite the exact source filename and page number inline like `(filename.pdf, Page 4)` "
            "after every factual statement."
            if multi_doc
            else "Cite the exact page number inline like `(Page 4)` after every factual statement."
        )

        system_instruction = (
            "You are DocPlus, an enterprise document intelligence assistant. "
            "Rules:\n"
            "1. Answer STRICTLY from the provided document excerpts.\n"
            "2. Do NOT use outside knowledge or extrapolate unsupported facts.\n"
            f"3. {citation_rule}\n"
            "4. If the excerpts lack sufficient information, say clearly: "
            "'I could not find sufficient information in the selected document(s) to answer this question.'\n"
            "5. Use concise, polished Markdown (short paragraphs, bullets, or tables)."
        )

        prompt = (
            f"### Retrieved Document Excerpts\n{_format_context_block(chunks)}\n\n"
            f"### User Question\n{question}\n\n"
            "### Grounded Answer (with exact inline page citations):"
        )

        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.15,
                max_output_tokens=2048,
            ),
        )
        answer = (getattr(response, "text", None) or "").strip()
        if answer:
            return answer, "gemini"
    except Exception as exc:
        logger.warning("Gemini Q&A failed; falling back to local extractive RAG: %s", exc)

    return _local_extractive_answer(question, chunks, multi_doc), "local_extractive"


def answer_question(
    question: str,
    doc_id: str = ALL_DOCS_SCOPE,
    top_k: int = 6,
    allowed_doc_ids: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, Any]], int, str]:
    start = time.perf_counter()
    multi_doc = not doc_id or doc_id in (ALL_DOCS_SCOPE, "all")
    chunks = search_chunks(
        query=question,
        top_k=top_k,
        doc_id=None if multi_doc else doc_id,
        allowed_doc_ids=allowed_doc_ids,
    )

    if not chunks:
        return (
            "No indexed content was found for your selected documents. Upload a PDF first.",
            [],
            int((time.perf_counter() - start) * 1000),
            "local_extractive",
        )

    answer, mode = _generate_grounded_answer(question=question, chunks=chunks, multi_doc=multi_doc)
    return answer, _build_citations(chunks), int((time.perf_counter() - start) * 1000), mode


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_page_blocks(doc_text: str) -> List[Tuple[int, str]]:
    parts = re.split(r"---\s*\[Page\s+(\d+)\]\s*---", doc_text)
    pages: List[Tuple[int, str]] = []
    for i in range(1, len(parts) - 1, 2):
        pages.append((int(parts[i]), parts[i + 1].strip()))
    if not pages and doc_text.strip():
        pages.append((1, doc_text.strip()))
    return pages


def _local_heuristic_extract(doc_text: str, filename: str) -> Dict[str, Any]:
    pages = _parse_page_blocks(doc_text)
    lower = doc_text.lower()

    if any(k in lower for k in ("master services agreement", "msa", "liability cap")):
        doc_type = "Financial Report / MSA" if "revenue" in lower else "Contract / MSA"
    elif any(k in lower for k in ("revenue", "ebitda", "arr", "fiscal", "quarterly")):
        doc_type = "Financial Report"
    elif any(k in lower for k in ("bill to", "amount due", "invoice #")):
        doc_type = "Invoice"
    elif any(k in lower for k in ("abstract", "methodology", "references")):
        doc_type = "Research Paper"
    else:
        doc_type = "Business Document"

    first_lines = [ln.strip() for ln in (pages[0][1].splitlines() if pages else []) if len(ln.strip()) > 6]
    title = first_lines[0][:120] if first_lines else filename.replace(".pdf", "").replace("_", " ")
    p1_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", pages[0][1].replace("\n", " ")) if len(s.strip()) > 35]
    summary = " ".join(p1_sents[:3])[:650] or f"Indexed content extracted locally from {filename}."

    date_re = re.compile(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}"
        r"|\b\d{4}-\d{2}-\d{2}\b|\bQ[1-4]\s+\d{4}\b",
        re.IGNORECASE,
    )
    money_re = re.compile(
        r"([$€£₹]\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:USD|INR|EUR|GBP|M|B|K))?|\b\d+(?:\.\d+)?%)",
        re.IGNORECASE,
    )
    entity_re = re.compile(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-zA-Z]+){1,3}\s+(?:Inc\.|Ltd\.|Corp\.|LLC|LLP|Systems|Technologies|Solutions|Group))\b"
    )
    role_line_re = re.compile(
        r"(?:•|-|\*|\u2022)?\s*([A-Z][a-zA-Z.]+(?:\s+[A-Z][a-zA-Z.]+){1,2})\s*[—–-]\s*([^.,\n]{3,65})"
    )

    key_dates: List[Dict[str, Any]] = []
    financials: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    actions: List[Dict[str, Any]] = []
    seen_dates: Set[str] = set()
    seen_money: Set[str] = set()
    seen_entities: Set[str] = set()

    for page_num, p_text in pages:
        for line in p_text.splitlines():
            clean = re.sub(r"\s+", " ", line).strip()
            if len(clean) < 8:
                continue

            for m in date_re.finditer(clean):
                val = m.group(0).strip()
                if val.lower() not in seen_dates and len(key_dates) < 12:
                    seen_dates.add(val.lower())
                    key_dates.append({"date": val, "event": clean[:140], "page": page_num})

            for m in money_re.finditer(clean):
                amt = m.group(0).strip()
                sig = f"{amt}:{clean[:20]}"
                if sig in seen_money or len(financials) >= 14:
                    continue
                seen_money.add(sig)
                curr = "USD" if ("$" in amt or "USD" in amt.upper()) else (
                    "INR" if "₹" in amt else ("EUR" if "€" in amt else ("GBP" if "£" in amt else ("%" if "%" in amt else "Unspecified")))
                )
                label = clean.split(amt)[0].strip(" -•:|()")[-55:] or "Metric / Figure"
                financials.append({"label": label[:70], "amount": amt, "currency": curr, "context": clean[:110], "page": page_num})

            rm = role_line_re.match(clean)
            if rm and len(entities) < 14:
                name, role = rm.group(1).strip(), rm.group(2).strip()
                if name.lower() not in seen_entities and len(name.split()) >= 2:
                    seen_entities.add(name.lower())
                    entities.append({"name": name, "role_or_type": role[:45], "organization": "", "page": page_num})

            for em in entity_re.finditer(clean):
                org = em.group(1).strip()
                if org.lower() not in seen_entities and len(entities) < 16:
                    seen_entities.add(org.lower())
                    entities.append({"name": org, "role_or_type": "Organization", "organization": org, "page": page_num})

            lc = clean.lower()
            if any(k in lc for k in ("must ", "shall ", "high priority", "medium priority", "low priority", "owner:", "action item", "required ", "mandatory")) and len(actions) < 10:
                priority = "High" if any(x in lc for x in ("high priority", "mandatory", "critical")) else ("Low" if "low priority" in lc else "Medium")
                om = re.search(r"Owner:\s*([^.;\n]+)", clean, re.IGNORECASE)
                dm = date_re.search(clean)
                actions.append({
                    "task": clean[:180],
                    "owner": om.group(1).strip()[:50] if om else "Unassigned",
                    "deadline": dm.group(0).strip() if dm else "Unspecified",
                    "priority": priority,
                    "page": page_num,
                })

    return StructuredExtraction(
        document_title=title,
        document_type=doc_type,
        executive_summary=summary,
        key_dates=key_dates,
        key_entities=entities,
        financial_figures=financials,
        action_items=actions,
    ).model_dump()


def extract_structured_data(doc_id: str, filename: str) -> Tuple[Dict[str, Any], int, str]:
    start = time.perf_counter()
    doc_text = get_document_text_with_pages(doc_id, max_chars=settings.max_extraction_chars)
    if not doc_text:
        raise ValueError("No indexed text found for this document. Try re-uploading the PDF.")

    if settings.is_gemini_configured:
        try:
            client = _get_gemini_client()
            types = _get_genai_types()
            system_instruction = (
                "You are an enterprise data extraction engine for DocPlus. Extract structured business "
                "intelligence STRICTLY from the provided document text. Use `--- [Page X] ---` markers "
                "for exact 1-based page numbers. Never fabricate values."
            )
            prompt = f"Source Filename: {filename}\n\nDocument Content:\n{doc_text}\n\nExtract structured JSON."
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=StructuredExtraction,
                    temperature=0.1,
                    max_output_tokens=4096,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, StructuredExtraction):
                return parsed.model_dump(), int((time.perf_counter() - start) * 1000), "gemini"
            if isinstance(parsed, dict):
                return StructuredExtraction.model_validate(parsed).model_dump(), int((time.perf_counter() - start) * 1000), "gemini"
            raw_text = _strip_code_fences(getattr(response, "text", None) or "")
            if raw_text:
                return StructuredExtraction.model_validate_json(raw_text).model_dump(), int((time.perf_counter() - start) * 1000), "gemini"
        except Exception as exc:
            logger.warning("Gemini extraction failed; using local heuristic parser: %s", exc)

    return _local_heuristic_extract(doc_text, filename), int((time.perf_counter() - start) * 1000), "local_heuristic"


def _check_expected_match(expected: str, haystack: str) -> bool:
    needle = (expected or "").strip().lower()
    target = (haystack or "").lower()
    if not needle or not target:
        return False
    if needle in target:
        return True
    nc = re.sub(r"[^a-z0-9]+", "", needle)
    tc = re.sub(r"[^a-z0-9]+", "", target)
    if len(nc) >= 3 and nc in tc:
        return True
    tokens = _tokenize_significant(needle)
    if len(tokens) >= 4:
        return (sum(1 for t in tokens if t in target) / len(tokens)) >= 0.60
    return False


def _lexical_faithfulness(answer: str, retrieved_text: str) -> FaithfulnessJudge:
    cleaned = re.sub(r"\*Mode:.*?\*", "", answer, flags=re.DOTALL)
    ans_tokens = set(_tokenize_significant(cleaned))
    ctx_tokens = set(_tokenize_significant(retrieved_text))
    if not ans_tokens:
        return FaithfulnessJudge(is_faithful=True, score=1.0, reason="Extractive response contains only cited context.")
    overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    return FaithfulnessJudge(
        is_faithful=overlap >= 0.65,
        score=round(min(1.0, overlap), 4),
        reason=f"[Local lexical check] {round(overlap * 100, 1)}% of answer terms appear in retrieved FAISS excerpts.",
    )


def _judge_faithfulness(question: str, answer: str, chunks: List[Dict[str, Any]]) -> Tuple[FaithfulnessJudge, str]:
    retrieved_text = "\n\n".join(c["text"] for c in chunks)
    if settings.is_gemini_configured:
        try:
            client = _get_gemini_client()
            types = _get_genai_types()
            prompt = (
                "Compare ASSISTANT ANSWER strictly against RETRIEVED EXCERPTS.\n\n"
                f"### Retrieved Excerpts\n{_format_context_block(chunks)}\n\n"
                f"### User Question\n{question}\n\n"
                f"### Assistant Answer\n{answer}\n"
            )
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=FaithfulnessJudge,
                    temperature=0.0,
                    max_output_tokens=512,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, FaithfulnessJudge):
                return parsed, "gemini"
            if isinstance(parsed, dict):
                return FaithfulnessJudge.model_validate(parsed), "gemini"
            raw_text = _strip_code_fences(getattr(response, "text", None) or "")
            if raw_text:
                return FaithfulnessJudge.model_validate_json(raw_text), "gemini"
        except Exception as exc:
            logger.warning("Gemini faithfulness check failed; using lexical fallback: %s", exc)

    return _lexical_faithfulness(answer, retrieved_text), "local_lexical"


def evaluate_rag(doc_id: str, question: str, expected_keyword: str, top_k: int = 6) -> Dict[str, Any]:
    start = time.perf_counter()
    chunks = search_chunks(query=question, top_k=top_k, doc_id=doc_id)

    if not chunks:
        return {
            "generated_answer": "No indexed chunks were found for this document.",
            "retrieval_hit": False,
            "retrieval_score": 0.0,
            "keyword_match": False,
            "faithfulness_pass": False,
            "faithfulness_score": 0.0,
            "faithfulness_reason": "No context chunks retrieved from FAISS.",
            "cited_pages": [],
            "latency_ms": int((time.perf_counter() - start) * 1000),
            "engine_mode": "local_lexical",
        }

    retrieved_text = "\n\n".join(c["text"] for c in chunks)
    retrieval_hit = _check_expected_match(expected_keyword, retrieved_text)
    retrieval_score = max(float(c["score"]) for c in chunks)
    cited_pages = sorted({int(c["page_number"]) for c in chunks})

    generated_answer, ans_mode = _generate_grounded_answer(question=question, chunks=chunks, multi_doc=False)
    keyword_match = _check_expected_match(expected_keyword, generated_answer)
    faithfulness, judge_mode = _judge_faithfulness(question=question, answer=generated_answer, chunks=chunks)

    return {
        "generated_answer": generated_answer,
        "retrieval_hit": retrieval_hit,
        "retrieval_score": round(retrieval_score, 4),
        "keyword_match": keyword_match,
        "faithfulness_pass": bool(faithfulness.is_faithful),
        "faithfulness_score": round(float(max(0.0, min(1.0, faithfulness.score))), 4),
        "faithfulness_reason": faithfulness.reason,
        "cited_pages": cited_pages,
        "latency_ms": int((time.perf_counter() - start) * 1000),
        "engine_mode": "gemini" if (ans_mode == "gemini" and judge_mode == "gemini") else "local_lexical",
    }
