"""
PDF Ingestion, Overlapping Chunker, Embedding, FAISS Vector Store,
Page Inspector, and Sample Enterprise PDF Generator for DocPlus.
"""

import io
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader

from backend.config import settings
from backend.database import ALL_DOCS_SCOPE

logger = logging.getLogger("docplus.ingest")

_model_lock = threading.Lock()
_index_lock = threading.RLock()

_embedding_model = None
_embedding_backend = "none"  # "sentence-transformers" | "local-hash-384" | "none"
_embedding_model_error: Optional[str] = None

_faiss_index = None
_chunks_meta: List[Dict[str, Any]] = []
_embeddings_matrix: Optional[np.ndarray] = None
_store_loaded = False

INDEX_PATH = settings.faiss_dir / "index.faiss"
META_PATH = settings.faiss_dir / "chunks_meta.json"
EMBEDDINGS_PATH = settings.faiss_dir / "embeddings.npy"
BACKEND_META_PATH = settings.faiss_dir / "store_info.json"

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_FALLBACK_DIM = 384


class DependencyMissingError(RuntimeError):
    """Raised when `faiss-cpu` is not installed."""


def sanitize_filename(raw_filename: str) -> str:
    name = Path(raw_filename or "document.pdf").name.strip()
    name = _UNSAFE_FILENAME_RE.sub("_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        name = "document.pdf"
    if not name.lower().endswith(".pdf"):
        stem = Path(name).stem or "document"
        name = f"{stem}.pdf"
    if len(name) > 180:
        stem = Path(name).stem[:170]
        name = f"{stem}.pdf"
    return name


def validate_pdf_upload(filename: str, content: bytes) -> str:
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files (.pdf) are supported.")
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > settings.max_file_size_bytes:
        raise ValueError(
            f"File exceeds the maximum allowed size of {settings.max_file_size_mb} MB."
        )
    if b"%PDF-" not in content[:1024]:
        raise ValueError("File contents do not appear to be a valid PDF document.")
    return sanitize_filename(filename)


def _import_faiss():
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError as exc:
        raise DependencyMissingError(
            "Missing required dependency 'faiss-cpu'. Install with: pip install -r backend/requirements.txt"
        ) from exc


def _hash_embed_texts(texts: List[str], dim: int = _FALLBACK_DIM) -> np.ndarray:
    """
    Deterministic offline L2-normalized 384-dim feature-hashing embedder (word +
    character trigrams). Used automatically only if `all-MiniLM-L6-v2` cannot be
    downloaded/loaded (e.g., offline network or firewall).
    """
    import hashlib

    mat = np.zeros((len(texts), dim), dtype="float32")
    for row_idx, raw in enumerate(texts):
        cleaned = (raw or "").lower()
        words = re.findall(r"[a-z0-9]+", cleaned)
        features: List[Tuple[str, float]] = [(f"w:{w}", 1.5) for w in words]
        for i in range(len(words) - 1):
            features.append((f"bi:{words[i]}_{words[i+1]}", 1.2))
        compact = " ".join(words)
        for i in range(0, max(0, len(compact) - 2)):
            tri = compact[i : i + 3]
            if tri.strip():
                features.append((f"c:{tri}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            mat[row_idx, bucket] += sign * weight

    faiss = _import_faiss()
    faiss.normalize_L2(mat)
    return mat


def _get_embedding_model():
    global _embedding_model, _embedding_backend, _embedding_model_error
    if _embedding_model is not None or _embedding_backend == "local-hash-384":
        return _embedding_model
    with _model_lock:
        if _embedding_model is not None or _embedding_backend == "local-hash-384":
            return _embedding_model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info("Loading embedding model '%s'...", settings.embedding_model)
            start = time.perf_counter()
            _embedding_model = SentenceTransformer(settings.embedding_model)
            _embedding_backend = "sentence-transformers"
            _embedding_model_error = None
            logger.info("Loaded '%s' in %d ms", settings.embedding_model, int((time.perf_counter() - start) * 1000))
            return _embedding_model
        except Exception as exc:
            _embedding_backend = "local-hash-384"
            _embedding_model_error = f"Fallback active (local-hash-384): {str(exc)[:180]}"
            logger.warning("SentenceTransformer unavailable; using local 384-dim fallback: %s", exc)
            return None


def _embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")
    faiss = _import_faiss()
    model = _get_embedding_model()
    if model is not None:
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        arr = np.ascontiguousarray(vectors, dtype="float32")
        faiss.normalize_L2(arr)
        return arr
    return _hash_embed_texts(texts, dim=_FALLBACK_DIM)


def _normalize_whitespace(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path) -> Tuple[List[Dict[str, Any]], int]:
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            if reader.decrypt("") == 0:
                raise ValueError("This PDF is password-protected and cannot be indexed.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Unable to decrypt PDF: {exc}") from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("The uploaded PDF contains zero pages.")

    pages: List[Dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Failed extracting text on page %d of %s: %s", page_num, pdf_path.name, exc)
            raw_text = ""
        cleaned = _normalize_whitespace(raw_text)
        if cleaned:
            pages.append({"page_number": page_num, "text": cleaned})

    if not pages:
        raise ValueError(
            "No extractable text was found in this PDF. It appears to be scanned or image-only (OCR is not enabled)."
        )

    return pages, total_pages


def _find_split_boundary(text: str, start: int, end: int) -> int:
    if end >= len(text):
        return len(text)
    search_start = start + int((end - start) * 0.72)
    window = text[search_start:end]
    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            candidate = search_start + idx + len(sep)
            if candidate > start:
                return candidate
    return end


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: List[Dict[str, Any]],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if overlap >= size:
        overlap = max(0, size // 4)

    chunks: List[Dict[str, Any]] = []
    global_idx = 0

    for page in pages:
        page_num = int(page["page_number"])
        text = page["text"]
        text_len = len(text)
        start = 0

        while start < text_len:
            raw_end = min(start + size, text_len)
            end = _find_split_boundary(text, start, raw_end)
            piece = text[start:end].strip()

            if piece:
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}_p{page_num}_c{global_idx}",
                        "doc_id": doc_id,
                        "filename": filename,
                        "page_number": page_num,
                        "chunk_index": global_idx,
                        "text": piece,
                        "char_count": len(piece),
                    }
                )
                global_idx += 1

            if end >= text_len:
                break

            next_start = max(start + 1, end - overlap)
            if next_start > 0 and next_start < text_len and not text[next_start - 1].isspace():
                next_space = text.find(" ", next_start, min(next_start + 40, text_len))
                if next_space != -1:
                    next_start = next_space + 1
            start = next_start

    return chunks


# ---------------------------------------------------------------------------
# Atomic Persistence
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, data: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, path)


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        np.save(f, array)
    os.replace(tmp_path, path)


def _atomic_write_faiss(path: Path, index: Any) -> None:
    faiss = _import_faiss()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    faiss.write_index(index, str(tmp_path))
    os.replace(tmp_path, path)


def _remove_file_if_exists(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("Could not delete %s: %s", path, exc)


def _load_store_unlocked() -> None:
    global _faiss_index, _chunks_meta, _embeddings_matrix, _store_loaded, _embedding_backend
    if _store_loaded:
        return

    if BACKEND_META_PATH.exists():
        try:
            with open(BACKEND_META_PATH, "r", encoding="utf-8") as f:
                info = json.load(f)
            if isinstance(info, dict) and info.get("embedding_backend"):
                _embedding_backend = str(info["embedding_backend"])
        except Exception:
            pass

    _chunks_meta = []
    _faiss_index = None
    _embeddings_matrix = None

    if META_PATH.exists():
        try:
            with open(META_PATH, "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)
            if isinstance(loaded_meta, list):
                _chunks_meta = loaded_meta
        except Exception as exc:
            logger.warning("Failed reading chunks metadata: %s", exc)
            _chunks_meta = []

    if EMBEDDINGS_PATH.exists():
        try:
            arr = np.load(str(EMBEDDINGS_PATH))
            if arr.ndim == 2 and arr.shape[0] == len(_chunks_meta):
                _embeddings_matrix = np.ascontiguousarray(arr, dtype="float32")
        except Exception as exc:
            logger.warning("Failed reading embeddings cache: %s", exc)
            _embeddings_matrix = None

    if INDEX_PATH.exists() and _chunks_meta:
        try:
            faiss = _import_faiss()
            idx = faiss.read_index(str(INDEX_PATH))
            if idx.ntotal == len(_chunks_meta):
                _faiss_index = idx
        except Exception as exc:
            logger.warning("Failed reading FAISS index: %s", exc)
            _faiss_index = None

    _store_loaded = True


def _persist_store_unlocked() -> None:
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(META_PATH, _chunks_meta)
    _atomic_write_json(BACKEND_META_PATH, {"embedding_backend": _embedding_backend, "count": len(_chunks_meta)})

    if _chunks_meta and _faiss_index is not None and _embeddings_matrix is not None:
        _atomic_write_npy(EMBEDDINGS_PATH, _embeddings_matrix)
        _atomic_write_faiss(INDEX_PATH, _faiss_index)
    else:
        _remove_file_if_exists(EMBEDDINGS_PATH)
        _remove_file_if_exists(INDEX_PATH)


def _rebuild_index_unlocked(vectors: Optional[np.ndarray]) -> None:
    global _faiss_index, _embeddings_matrix
    if not _chunks_meta:
        _faiss_index = None
        _embeddings_matrix = None
        _persist_store_unlocked()
        return

    faiss = _import_faiss()
    if vectors is None or vectors.ndim != 2 or vectors.shape[0] != len(_chunks_meta):
        vectors = _embed_texts([c["text"] for c in _chunks_meta])

    vectors = np.ascontiguousarray(vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    new_index = faiss.IndexFlatIP(vectors.shape[1])
    new_index.add(vectors)

    _embeddings_matrix = vectors
    _faiss_index = new_index
    _persist_store_unlocked()


def _ensure_embeddings_synced_unlocked() -> None:
    _load_store_unlocked()
    if not _chunks_meta:
        return
    needs_rebuild = (
        _faiss_index is None
        or _faiss_index.ntotal != len(_chunks_meta)
        or _embeddings_matrix is None
        or _embeddings_matrix.shape[0] != len(_chunks_meta)
    )
    if needs_rebuild:
        _rebuild_index_unlocked(
            _embeddings_matrix
            if (_embeddings_matrix is not None and _embeddings_matrix.shape[0] == len(_chunks_meta))
            else None
        )


def _faiss_index_ref_set(index: Any, vectors: np.ndarray, chunks: List[Dict[str, Any]]) -> None:
    global _faiss_index, _embeddings_matrix, _chunks_meta
    _faiss_index = index
    _embeddings_matrix = np.ascontiguousarray(vectors, dtype="float32")
    _chunks_meta = list(chunks)


def _embeddings_matrix_append(vectors: np.ndarray, chunks: List[Dict[str, Any]]) -> None:
    global _embeddings_matrix, _chunks_meta
    _embeddings_matrix = np.ascontiguousarray(np.vstack([_embeddings_matrix, vectors]), dtype="float32")
    _chunks_meta.extend(chunks)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_pdf(filename: str, content: bytes) -> Dict[str, Any]:
    start = time.perf_counter()
    safe_name = validate_pdf_upload(filename, content)
    doc_id = str(uuid.uuid4())
    stored_filename = f"{doc_id}_{safe_name}"
    target_path = (settings.upload_dir / stored_filename).resolve()

    if settings.upload_dir.resolve() not in target_path.parents:
        raise ValueError("Invalid upload destination path.")

    target_path.write_bytes(content)

    try:
        pages, total_pages = extract_pdf_pages(target_path)
        chunks = chunk_pages(doc_id=doc_id, filename=safe_name, pages=pages)
        if not chunks:
            raise ValueError("Document yielded zero text chunks after processing.")

        vectors = _embed_texts([c["text"] for c in chunks])

        with _index_lock:
            _ensure_embeddings_synced_unlocked()
            faiss = _import_faiss()

            if _faiss_index is None or _embeddings_matrix is None or not _chunks_meta:
                new_index = faiss.IndexFlatIP(vectors.shape[1])
                new_index.add(vectors)
                _faiss_index_ref_set(new_index, vectors, chunks)
            else:
                if vectors.shape[1] != _embeddings_matrix.shape[1]:
                    _chunks_meta.extend(chunks)
                    _rebuild_index_unlocked(None)
                else:
                    _faiss_index.add(vectors)
                    _embeddings_matrix_append(vectors, chunks)

            _persist_store_unlocked()

    except Exception:
        _remove_file_if_exists(target_path)
        raise

    return {
        "doc_id": doc_id,
        "filename": safe_name,
        "stored_filename": stored_filename,
        "file_size_kb": round(len(content) / 1024.0, 2),
        "total_pages": total_pages,
        "chunk_count": len(chunks),
        "processing_time_ms": int((time.perf_counter() - start) * 1000),
    }


def delete_document_vectors(doc_id: str, stored_filename: Optional[str] = None) -> Dict[str, int]:
    if stored_filename:
        candidate = (settings.upload_dir / Path(stored_filename).name).resolve()
        if settings.upload_dir.resolve() in candidate.parents:
            _remove_file_if_exists(candidate)

    with _index_lock:
        _load_store_unlocked()
        if not _chunks_meta:
            return {"removed_chunks": 0, "remaining_vectors": 0}

        keep_indices = [i for i, c in enumerate(_chunks_meta) if c.get("doc_id") != doc_id]
        removed_chunks = len(_chunks_meta) - len(keep_indices)
        if removed_chunks == 0:
            return {"removed_chunks": 0, "remaining_vectors": len(_chunks_meta)}

        new_meta = [_chunks_meta[i] for i in keep_indices]
        new_vectors = None
        if (
            _embeddings_matrix is not None
            and _embeddings_matrix.shape[0] == len(_chunks_meta)
            and keep_indices
        ):
            new_vectors = np.ascontiguousarray(_embeddings_matrix[keep_indices], dtype="float32")

        _chunks_meta.clear()
        _chunks_meta.extend(new_meta)
        _rebuild_index_unlocked(new_vectors)
        return {"removed_chunks": removed_chunks, "remaining_vectors": len(_chunks_meta)}


def search_chunks(
    query: str,
    top_k: int = 6,
    doc_id: Optional[str] = None,
    allowed_doc_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    allowed_set = set(allowed_doc_ids) if allowed_doc_ids is not None else None
    if allowed_set is not None and len(allowed_set) == 0:
        return []

    with _index_lock:
        _ensure_embeddings_synced_unlocked()
        if not _chunks_meta or _faiss_index is None or _embeddings_matrix is None:
            return []

        query_vec = _embed_texts([cleaned_query])
        faiss = _import_faiss()

        is_global = not doc_id or doc_id in (ALL_DOCS_SCOPE, "all")
        results: List[Dict[str, Any]] = []

        if is_global and allowed_set is None:
            k = min(max(1, top_k), _faiss_index.ntotal)
            scores, indices = _faiss_index.search(query_vec, k)
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(_chunks_meta):
                    continue
                results.append(
                    {**_chunks_meta[int(idx)], "score": round(float(max(-1.0, min(1.0, score))), 4)}
                )
        else:
            matching_indices = [
                i
                for i, c in enumerate(_chunks_meta)
                if (
                    (c.get("doc_id") == doc_id if not is_global else True)
                    and (c.get("doc_id") in allowed_set if allowed_set is not None else True)
                )
            ]
            if not matching_indices:
                return []

            doc_vectors = np.ascontiguousarray(_embeddings_matrix[matching_indices], dtype="float32")
            sub_index = faiss.IndexFlatIP(doc_vectors.shape[1])
            sub_index.add(doc_vectors)
            k = min(max(1, top_k), len(matching_indices))
            scores, sub_positions = sub_index.search(query_vec, k)

            for score, sub_pos in zip(scores[0], sub_positions[0]):
                if sub_pos < 0 or sub_pos >= len(matching_indices):
                    continue
                global_idx = matching_indices[int(sub_pos)]
                results.append(
                    {**_chunks_meta[global_idx], "score": round(float(max(-1.0, min(1.0, score))), 4)}
                )

        return results


def get_document_text_with_pages(doc_id: str, max_chars: Optional[int] = None) -> str:
    budget = max_chars or settings.max_extraction_chars

    with _index_lock:
        _load_store_unlocked()
        doc_chunks = [c for c in _chunks_meta if c.get("doc_id") == doc_id]

    if not doc_chunks:
        matches = list(settings.upload_dir.glob(f"{doc_id}_*.pdf"))
        if not matches:
            return ""
        pages, _ = extract_pdf_pages(matches[0])
        page_blocks = [f"--- [Page {p['page_number']}] ---\n{p['text']}" for p in pages]
    else:
        by_page: Dict[int, List[str]] = {}
        for chunk in sorted(doc_chunks, key=lambda c: (c["page_number"], c["chunk_index"])):
            by_page.setdefault(int(chunk["page_number"]), []).append(chunk["text"])
        page_blocks = [
            f"--- [Page {page_num}] ---\n" + "\n".join(texts)
            for page_num, texts in sorted(by_page.items())
        ]

    full_text = "\n\n".join(page_blocks)
    if len(full_text) <= budget:
        return full_text

    total_pages = len(page_blocks)
    front_count = max(1, total_pages // 3)
    tail_count = max(1, total_pages // 5)
    head_indices = list(range(min(front_count, total_pages)))
    tail_indices = list(range(max(front_count, total_pages - tail_count), total_pages))
    mid_pool = list(range(front_count, max(front_count, total_pages - tail_count)))
    stride = max(1, len(mid_pool) // 8) if mid_pool else 1
    ordered_indices = sorted(set(head_indices + mid_pool[::stride] + tail_indices))

    selected: List[str] = []
    used = 0
    for idx in ordered_indices:
        block = page_blocks[idx]
        if used + len(block) > budget:
            remaining = budget - used
            if remaining > 300:
                selected.append(block[:remaining] + "\n...[truncated]...")
            break
        selected.append(block)
        used += len(block) + 2
    return "\n\n".join(selected)


def get_document_page_text(doc_id: str, page_number: int, filename: str, total_pages: int) -> Dict[str, Any]:
    """Return exact extracted text and chunk count for a single PDF page (for Source Page Inspector)."""
    if page_number < 1 or page_number > max(1, total_pages):
        raise ValueError(f"Page number must be between 1 and {total_pages}.")

    with _index_lock:
        _load_store_unlocked()
        page_chunks = [
            c for c in _chunks_meta
            if c.get("doc_id") == doc_id and int(c.get("page_number", 0)) == page_number
        ]

    text = ""
    matches = list(settings.upload_dir.glob(f"{doc_id}_*.pdf"))
    if matches:
        try:
            reader = PdfReader(str(matches[0]))
            if page_number <= len(reader.pages):
                text = _normalize_whitespace(reader.pages[page_number - 1].extract_text() or "")
        except Exception as exc:
            logger.warning("Page inspector fallback to chunks for %s p.%d: %s", doc_id, page_number, exc)

    if not text and page_chunks:
        text = "\n\n".join(c["text"] for c in sorted(page_chunks, key=lambda x: x["chunk_index"]))

    words = len(text.split()) if text else 0
    return {
        "doc_id": doc_id,
        "filename": filename,
        "page_number": page_number,
        "total_pages": total_pages,
        "text": text or "No extractable text on this page.",
        "word_count": words,
        "char_count": len(text),
        "chunk_count_on_page": len(page_chunks),
    }


def generate_sample_enterprise_pdf() -> Tuple[str, bytes]:
    """
    Generate a rich, realistic 5-page Enterprise Annual Report & MSA PDF in memory
    using `reportlab` so users can demo every DocPlus workflow in one click.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=56,
        rightMargin=56,
        topMargin=56,
        bottomMargin=56,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Title"], fontSize=22, leading=26, spaceAfter=12, textColor=colors.HexColor("#1e1b4b")
    )
    h2_style = ParagraphStyle(
        "DocH2", parent=styles["Heading2"], fontSize=14, leading=18, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor("#4338ca")
    )
    body_style = ParagraphStyle(
        "DocBody", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=8
    )

    from reportlab.platypus import PageBreak

    story: List[Any] = [
        # Page 1
        Paragraph("NovaCore Cloud Systems — Q4 2026 Executive Report & Enterprise Agreement", title_style),
        Paragraph("Document Type: Financial Report & Master Services Agreement (MSA) | Reference: NC-2026-Q4-019", body_style),
        Paragraph("Effective Date: January 1, 2027 | Prepared by: Priya Nair (VP Finance) & Marcus Chen (Chief Legal Counsel)", body_style),
        Spacer(1, 12),
        Paragraph("1. Executive Summary", h2_style),
        Paragraph(
            "NovaCore Cloud Systems achieved record enterprise growth during Q4 2026, closing the fiscal year with "
            "total annual recurring revenue (ARR) of $18,450,000 USD, representing a 27.4% year-over-year increase "
            "compared to FY 2025. Gross margin expanded to 81.2% following automated Kubernetes workload consolidation "
            "and multi-region vector database optimization. Net revenue retention reached 124.5% across 142 enterprise "
            "accounts globally, including Apex Financial Corp., Helios Biotech Ltd., and Meridian Logistics Inc.",
            body_style,
        ),
        Paragraph(
            "This combined report also governs the renewed three-year Master Services Agreement with Apex Financial Corp., "
            "covering AI document indexing, automated compliance reporting, and 99.95% SLA uptime guarantees. "
            "Executive leadership approved an expansion budget of $2,150,000 USD for H1 2027 product engineering.",
            body_style,
        ),
        PageBreak(),

        # Page 2
        Paragraph("2. Financial Performance & Revenue Breakdown", h2_style),
        Paragraph(
            "Quarterly subscription billings surpassed internal forecasts by $640,000 USD. Cloud infrastructure costs "
            "declined by 14.8% per active tenant after migrating batch embedding pipelines to quantized GPU clusters.",
            body_style,
        ),
        Spacer(1, 8),
        Table(
            [
                ["Metric / Line Item", "FY 2025", "FY 2026", "YoY Change"],
                ["Total Annual Recurring Revenue (ARR)", "$14,480,000 USD", "$18,450,000 USD", "+27.4%"],
                ["Enterprise MSA Value (Apex Financial)", "$1,850,000 USD", "$2,480,000 USD", "+34.1%"],
                ["Implementation & Onboarding Fee", "$310,000 USD", "$412,500 USD", "+33.1%"],
                ["Q4 Operating Profit (EBITDA)", "$3,120,000 USD", "$4,690,000 USD", "+50.3%"],
                ["R&D Expansion Budget (H1 2027)", "$1,600,000 USD", "$2,150,000 USD", "+34.4%"],
            ],
            colWidths=[220, 100, 100, 75],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]),
        ),
        Spacer(1, 12),
        Paragraph(
            "Late payment penalties accrue at 1.5% per month on undisputed invoices past Net 30 terms. "
            "All invoices for FY 2027 Q1 must be settled no later than February 15, 2027.",
            body_style,
        ),
        PageBreak(),

        # Page 3
        Paragraph("3. Key Stakeholders, Governance & Organizations", h2_style),
        Paragraph(
            "Executive sponsorship and contractual accountability span the following leaders and partner organizations:",
            body_style,
        ),
        Paragraph("• Elena Vance — Chief Executive Officer (CEO), NovaCore Cloud Systems. Final sign-off authority for strategic acquisitions and multi-year enterprise deals.", body_style),
        Paragraph("• Priya Nair — Vice President of Finance (VP Finance), NovaCore Cloud Systems. Owns annual budgeting, ARR forecasting, and audit readiness.", body_style),
        Paragraph("• Marcus Chen — Chief Legal Counsel, NovaCore Cloud Systems. Manages MSA compliance, GDPR data processing addenda, and SLA liability caps.", body_style),
        Paragraph("• David Kowalski — Chief Information Security Officer (CISO), Apex Financial Corp. Oversees SOC 2 Type II penetration testing and encryption reviews.", body_style),
        Paragraph("• Dr. Hannah Okafor — Director of Applied AI, Helios Biotech Ltd. Leads multi-document RAG pilot evaluation across clinical regulatory filings.", body_style),
        Paragraph("• Regulatory Oversight: European Data Protection Board (EDPB) and SOC 2 independent auditor Grantley Assurance LLP.", body_style),
        PageBreak(),

        # Page 4
        Paragraph("4. Key Dates, Milestones & Renewal Schedule", h2_style),
        Paragraph("• January 1, 2027 — Master Services Agreement (MSA) 36-month term officially commences.", body_style),
        Paragraph("• February 15, 2027 — Q1 2027 annual subscription invoice payment due (Net 30 terms).", body_style),
        Paragraph("• March 31, 2027 — Mandatory completion of SOC 2 Type II annual surveillance audit by Grantley Assurance LLP.", body_style),
        Paragraph("• June 30, 2027 — Target launch of NovaCore Multi-Modal PDF Table Extractor v3.0 across EU regions.", body_style),
        Paragraph("• September 15, 2027 — Annual customer security penetration test and disaster recovery failover drill.", body_style),
        Paragraph("• December 31, 2029 — Initial MSA renewal expiration date; written non-renewal notice is required 90 days prior (October 2, 2029).", body_style),
        PageBreak(),

        # Page 5
        Paragraph("5. Risks, Obligations & Priority Action Items", h2_style),
        Paragraph(
            "Key contractual obligations and engineering initiatives required to sustain enterprise SLA compliance:",
            body_style,
        ),
        Paragraph(
            "1. [HIGH PRIORITY] Finance & Legal must finalize and countersign the Apex Financial Corp. Data Processing "
            "Addendum before January 20, 2027. Owner: Marcus Chen.",
            body_style,
        ),
        Paragraph(
            "2. [HIGH PRIORITY] Security Engineering must complete quarterly zero-trust key rotation and SOC 2 evidence "
            "packaging by March 31, 2027. Owner: David Kowalski & Platform SRE Team.",
            body_style,
        ),
        Paragraph(
            "3. [MEDIUM PRIORITY] Applied AI Team must deploy Retrieval Hit Rate benchmarks targeting >= 92% recall "
            "across clinical PDFs before April 30, 2027. Owner: Dr. Hannah Okafor.",
            body_style,
        ),
        Paragraph(
            "4. [MEDIUM PRIORITY] VP Finance must allocate the $2,150,000 USD H1 2027 R&D expansion budget across "
            "search indexing, latency optimization, and enterprise SSO. Owner: Priya Nair.",
            body_style,
        ),
        Paragraph(
            "5. [LOW PRIORITY] Customer Success should publish updated onboarding runbooks and API migration guides "
            "for Meridian Logistics Inc. by May 15, 2027. Owner: Customer Enablement Team.",
            body_style,
        ),
        Spacer(1, 12),
        Paragraph(
            "Liability Cap: Aggregate liability under this agreement shall not exceed 12 months of fees paid "
            "($2,480,000 USD) excluding gross negligence, willful misconduct, or confidentiality breaches.",
            body_style,
        ),
    ]

    doc.build(story)
    return "NovaCore_Q4_2026_Executive_Report.pdf", buffer.getvalue()


def get_vector_store_status() -> Dict[str, Any]:
    with _index_lock:
        _load_store_unlocked()
        chunk_count = len(_chunks_meta)
        doc_ids = {c.get("doc_id") for c in _chunks_meta if c.get("doc_id")}
    return {
        "indexed_vectors": chunk_count,
        "indexed_documents": len(doc_ids),
        "embedding_model": settings.embedding_model if _embedding_backend != "local-hash-384" else "local-hash-384 (offline fallback)",
        "embedding_backend": _embedding_backend,
        "model_loaded": _embedding_model is not None or _embedding_backend == "local-hash-384",
        "model_error": _embedding_model_error,
        "index_file_exists": INDEX_PATH.exists(),
    }
