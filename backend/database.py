"""
Dual-Mode Database Layer for DocFlow AI.

- Primary Database: MySQL 8+ (`mysql+pymysql://...` with SQLAlchemy QueuePool).
- Automatic Zero-Config Fallback: When MySQL is offline and `ENABLE_SQLITE_FALLBACK=true`,
  DocFlow AI seamlessly initializes an identical SQLite database at
  `data/docflow_local.db` so every upload, chat, extraction, evaluation, and
  analytics feature works 100% out-of-the-box with zero crashes.

All SQL statements use 100% parameterized SQLAlchemy `text()` bound values to
prevent SQL injection.
"""

import json
import logging
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, Generator, List, Optional, Tuple

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine, URL
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.pool import QueuePool

from backend.config import settings

logger = logging.getLogger("docflow.database")

ALL_DOCS_SCOPE = "__all__"

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")

_init_lock = threading.Lock()
_engine: Optional[Engine] = None
_db_backend: str = "none"  # "mysql" | "sqlite" | "none"
_db_initialized = False
_mysql_last_error: Optional[str] = None


class DatabaseUnavailableError(RuntimeError):
    """Raised only when MySQL is unreachable AND SQLite fallback is disabled."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint or (
            f"Ensure MySQL is running on {settings.mysql_host}:{settings.mysql_port} "
            "or enable ENABLE_SQLITE_FALLBACK=true in your .env file."
        )


def _validate_db_name(db_name: str) -> str:
    if not _SAFE_IDENTIFIER_RE.match(db_name):
        raise ValueError(
            f"Invalid MYSQL_DB name '{db_name}'. Use only letters, numbers, and underscores (max 64 chars)."
        )
    return db_name


def _summarize_db_error(exc: Exception) -> str:
    msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
    return msg[:260]


def _build_mysql_url(database: Optional[str] = None) -> URL:
    return URL.create(
        drivername="mysql+pymysql",
        username=settings.mysql_user,
        password=settings.mysql_password,
        host=settings.mysql_host,
        port=settings.mysql_port,
        database=database,
        query={"charset": "utf8mb4"},
    )


MYSQL_SCHEMA_DDL: List[str] = [
    """
    CREATE TABLE IF NOT EXISTS documents (
        id VARCHAR(36) PRIMARY KEY,
        filename VARCHAR(255) NOT NULL,
        stored_filename VARCHAR(255) NOT NULL,
        file_size_kb DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
        total_pages INT NOT NULL DEFAULT 0,
        chunk_count INT NOT NULL DEFAULT 0,
        status VARCHAR(32) NOT NULL DEFAULT 'indexed',
        error_message TEXT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_documents_created (created_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_history (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        doc_id VARCHAR(36) NOT NULL,
        scope_label VARCHAR(255) NOT NULL DEFAULT 'All Documents',
        question TEXT NOT NULL,
        answer LONGTEXT NOT NULL,
        citations_json LONGTEXT NOT NULL,
        latency_ms INT NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_chat_doc_created (doc_id, created_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS extracted_data (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        doc_id VARCHAR(36) NOT NULL UNIQUE,
        json_payload LONGTEXT NOT NULL,
        latency_ms INT NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
        CONSTRAINT fk_extracted_document
            FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS evaluations (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        doc_id VARCHAR(36) NOT NULL,
        question TEXT NOT NULL,
        expected_keyword VARCHAR(500) NOT NULL,
        generated_answer LONGTEXT NOT NULL,
        retrieval_hit TINYINT(1) NOT NULL DEFAULT 0,
        retrieval_score DECIMAL(6, 4) NOT NULL DEFAULT 0.0000,
        keyword_match TINYINT(1) NOT NULL DEFAULT 0,
        faithfulness_pass TINYINT(1) NOT NULL DEFAULT 0,
        faithfulness_score DECIMAL(6, 4) NOT NULL DEFAULT 0.0000,
        faithfulness_reason TEXT NULL,
        cited_pages_json TEXT NOT NULL,
        latency_ms INT NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_evaluations_doc_created (doc_id, created_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
]

SQLITE_SCHEMA_DDL: List[str] = [
    """
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        stored_filename TEXT NOT NULL,
        file_size_kb REAL NOT NULL DEFAULT 0.0,
        total_pages INTEGER NOT NULL DEFAULT 0,
        chunk_count INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'indexed',
        error_message TEXT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_created ON documents (created_at)",
    """
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL,
        scope_label TEXT NOT NULL DEFAULT 'All Documents',
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        citations_json TEXT NOT NULL,
        latency_ms INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chat_doc_created ON chat_history (doc_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS extracted_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL UNIQUE,
        json_payload TEXT NOT NULL,
        latency_ms INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evaluations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL,
        question TEXT NOT NULL,
        expected_keyword TEXT NOT NULL,
        generated_answer TEXT NOT NULL,
        retrieval_hit INTEGER NOT NULL DEFAULT 0,
        retrieval_score REAL NOT NULL DEFAULT 0.0,
        keyword_match INTEGER NOT NULL DEFAULT 0,
        faithfulness_pass INTEGER NOT NULL DEFAULT 0,
        faithfulness_score REAL NOT NULL DEFAULT 0.0,
        faithfulness_reason TEXT NULL,
        cited_pages_json TEXT NOT NULL,
        latency_ms INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_evaluations_doc_created ON evaluations (doc_id, created_at)",
]


def _dispose_unlocked() -> None:
    global _engine, _db_backend, _db_initialized
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            pass
    _engine = None
    _db_backend = "none"
    _db_initialized = False


def _try_init_mysql_unlocked() -> Tuple[bool, Optional[str]]:
    global _engine, _db_backend, _db_initialized, _mysql_last_error
    try:
        db_name = _validate_db_name(settings.mysql_db)
        bootstrap = create_engine(
            _build_mysql_url(database=None),
            connect_args={"connect_timeout": 2},
            isolation_level="AUTOCOMMIT",
            future=True,
        )
        try:
            with bootstrap.connect() as conn:
                conn.execute(
                    text(
                        f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                    )
                )
        finally:
            bootstrap.dispose()

        engine = create_engine(
            _build_mysql_url(database=db_name),
            poolclass=QueuePool,
            pool_size=settings.mysql_pool_size,
            max_overflow=settings.mysql_max_overflow,
            pool_recycle=1800,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
            future=True,
        )
        with engine.begin() as conn:
            for ddl in MYSQL_SCHEMA_DDL:
                conn.execute(text(ddl))

        _dispose_unlocked()
        _engine = engine
        _db_backend = "mysql"
        _db_initialized = True
        _mysql_last_error = None
        logger.info("Connected to MySQL at %s:%s/%s", settings.mysql_host, settings.mysql_port, db_name)
        return True, None
    except Exception as exc:
        err = _summarize_db_error(exc)
        _mysql_last_error = err
        logger.warning("MySQL unavailable (%s).", err)
        return False, err


def _init_sqlite_unlocked() -> Tuple[bool, Optional[str]]:
    global _engine, _db_backend, _db_initialized
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        sqlite_url = f"sqlite:///{settings.sqlite_path.as_posix()}"
        engine = create_engine(
            sqlite_url,
            connect_args={"check_same_thread": False, "timeout": 15},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

        with engine.begin() as conn:
            for ddl in SQLITE_SCHEMA_DDL:
                conn.execute(text(ddl))

        _dispose_unlocked()
        _engine = engine
        _db_backend = "sqlite"
        _db_initialized = True
        logger.info("Active local SQLite fallback DB at %s", settings.sqlite_path)
        return True, None
    except Exception as exc:
        err = _summarize_db_error(exc)
        logger.error("SQLite fallback failed: %s", err)
        return False, err


def init_db(raise_on_error: bool = False, prefer_mysql: bool = True) -> Tuple[bool, Optional[str]]:
    """Initialize MySQL first; seamlessly activate local SQLite fallback if enabled."""
    with _init_lock:
        if prefer_mysql:
            ok, mysql_err = _try_init_mysql_unlocked()
            if ok:
                return True, None
        else:
            mysql_err = _mysql_last_error

        if settings.enable_sqlite_fallback:
            sq_ok, sq_err = _init_sqlite_unlocked()
            if sq_ok:
                return True, mysql_err
            if raise_on_error:
                raise DatabaseUnavailableError(f"Both MySQL ({mysql_err}) and SQLite ({sq_err}) failed.")
            return False, sq_err

        if raise_on_error:
            raise DatabaseUnavailableError(
                f"Unable to connect to MySQL at {settings.mysql_host}:{settings.mysql_port}: {mysql_err}"
            )
        return False, mysql_err


def reconnect_database() -> Dict[str, Any]:
    """Actively retry MySQL connection (called from /api/settings/reconnect-db)."""
    with _init_lock:
        ok, _err = _try_init_mysql_unlocked()
        if not ok and settings.enable_sqlite_fallback and not _db_initialized:
            _init_sqlite_unlocked()
    return check_db_health()


def ensure_db_ready() -> None:
    if not _db_initialized or _engine is None:
        init_db(raise_on_error=True)


@contextmanager
def get_connection() -> Generator[Connection, None, None]:
    ensure_db_ready()
    assert _engine is not None
    try:
        with _engine.begin() as conn:
            yield conn
    except OperationalError as exc:
        if _db_backend == "mysql" and settings.enable_sqlite_fallback:
            logger.warning("MySQL connection dropped; falling back to local SQLite: %s", exc)
            init_db(raise_on_error=True, prefer_mysql=False)
            assert _engine is not None
            with _engine.begin() as conn:
                yield conn
        else:
            raise DatabaseUnavailableError(
                f"Database operation failed: {_summarize_db_error(exc)}"
            ) from exc


def check_db_health() -> Dict[str, Any]:
    """Return accurate live database telemetry for `/api/health`."""
    try:
        if not _db_initialized or _engine is None:
            init_db(raise_on_error=False)
        if _engine is not None:
            with _engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {
                "connected": True,
                "backend": _db_backend,
                "fallback_active": _db_backend == "sqlite",
                "host": settings.mysql_host,
                "port": settings.mysql_port,
                "database": settings.mysql_db if _db_backend == "mysql" else settings.sqlite_path.name,
                "error": _mysql_last_error if _db_backend == "sqlite" else None,
            }
    except Exception as exc:
        return {
            "connected": False,
            "backend": "none",
            "fallback_active": False,
            "host": settings.mysql_host,
            "port": settings.mysql_port,
            "database": settings.mysql_db,
            "error": _summarize_db_error(exc),
        }

    return {
        "connected": False,
        "backend": "none",
        "fallback_active": False,
        "host": settings.mysql_host,
        "port": settings.mysql_port,
        "database": settings.mysql_db,
        "error": _mysql_last_error or "Database not initialized.",
    }


def dispose_engine() -> None:
    with _init_lock:
        _dispose_unlocked()


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _row_to_dict(row: Any) -> Dict[str, Any]:
    return {k: _serialize_value(v) for k, v in dict(row).items()}


# ---------------------------------------------------------------------------
# Repository Functions (100% Parameterized & Portable Across MySQL + SQLite)
# ---------------------------------------------------------------------------

def insert_document(
    doc_id: str,
    filename: str,
    stored_filename: str,
    file_size_kb: float,
    total_pages: int,
    chunk_count: int,
    status: str = "indexed",
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    with get_connection() as conn:
        conn.execute(
            text(
                """
                INSERT INTO documents (
                    id, filename, stored_filename, file_size_kb,
                    total_pages, chunk_count, status, error_message
                ) VALUES (
                    :id, :filename, :stored_filename, :file_size_kb,
                    :total_pages, :chunk_count, :status, :error_message
                )
                """
            ),
            {
                "id": doc_id,
                "filename": filename,
                "stored_filename": stored_filename,
                "file_size_kb": round(file_size_kb, 2),
                "total_pages": total_pages,
                "chunk_count": chunk_count,
                "status": status,
                "error_message": error_message,
            },
        )
        row = conn.execute(
            text("SELECT * FROM documents WHERE id = :id"),
            {"id": doc_id},
        ).mappings().first()
    return _row_to_dict(row)


def list_documents() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            text(
                """
                SELECT d.id, d.filename, d.stored_filename, d.file_size_kb,
                       d.total_pages, d.chunk_count, d.status, d.error_message,
                       d.created_at,
                       (SELECT COUNT(*) FROM extracted_data e WHERE e.doc_id = d.id) AS has_extraction
                FROM documents d
                ORDER BY d.created_at DESC
                """
            )
        ).mappings().all()
    result = []
    for row in rows:
        item = _row_to_dict(row)
        item["has_extraction"] = bool(item.get("has_extraction", 0))
        result.append(item)
    return result


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            text("SELECT * FROM documents WHERE id = :id"),
            {"id": doc_id},
        ).mappings().first()
    return _row_to_dict(row) if row else None


def delete_document_records(doc_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            text("SELECT * FROM documents WHERE id = :id"),
            {"id": doc_id},
        ).mappings().first()
        if not row:
            return None
        conn.execute(text("DELETE FROM chat_history WHERE doc_id = :id"), {"id": doc_id})
        conn.execute(text("DELETE FROM evaluations WHERE doc_id = :id"), {"id": doc_id})
        conn.execute(text("DELETE FROM extracted_data WHERE doc_id = :id"), {"id": doc_id})
        conn.execute(text("DELETE FROM documents WHERE id = :id"), {"id": doc_id})
    return _row_to_dict(row)


def insert_chat_message(
    doc_id: str,
    scope_label: str,
    question: str,
    answer: str,
    citations: List[Dict[str, Any]],
    latency_ms: int,
) -> Dict[str, Any]:
    citations_str = json.dumps(citations, ensure_ascii=False)
    with get_connection() as conn:
        res = conn.execute(
            text(
                """
                INSERT INTO chat_history (
                    doc_id, scope_label, question, answer, citations_json, latency_ms
                ) VALUES (
                    :doc_id, :scope_label, :question, :answer, :citations_json, :latency_ms
                )
                """
            ),
            {
                "doc_id": doc_id,
                "scope_label": scope_label,
                "question": question,
                "answer": answer,
                "citations_json": citations_str,
                "latency_ms": latency_ms,
            },
        )
        new_id = res.lastrowid
        row = conn.execute(
            text("SELECT * FROM chat_history WHERE id = :id"),
            {"id": new_id},
        ).mappings().first()
    data = _row_to_dict(row)
    data["citations"] = citations
    return data


def get_chat_history(doc_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            text(
                """
                SELECT id, doc_id, scope_label, question, answer, citations_json, latency_ms, created_at
                FROM chat_history
                WHERE doc_id = :doc_id
                ORDER BY created_at ASC, id ASC
                LIMIT :limit
                """
            ),
            {"doc_id": doc_id, "limit": int(limit)},
        ).mappings().all()

    items: List[Dict[str, Any]] = []
    for row in rows:
        item = _row_to_dict(row)
        try:
            item["citations"] = json.loads(item.get("citations_json") or "[]")
        except json.JSONDecodeError:
            item["citations"] = []
        items.append(item)
    return items


def clear_chat_history(doc_id: str) -> int:
    with get_connection() as conn:
        res = conn.execute(
            text("DELETE FROM chat_history WHERE doc_id = :doc_id"),
            {"doc_id": doc_id},
        )
    return int(res.rowcount or 0)


def upsert_extracted_data(doc_id: str, payload: Dict[str, Any], latency_ms: int) -> Dict[str, Any]:
    payload_str = json.dumps(payload, ensure_ascii=False)
    with get_connection() as conn:
        if _db_backend == "mysql":
            sql = """
                INSERT INTO extracted_data (doc_id, json_payload, latency_ms)
                VALUES (:doc_id, :json_payload, :latency_ms)
                ON DUPLICATE KEY UPDATE
                    json_payload = VALUES(json_payload),
                    latency_ms = VALUES(latency_ms),
                    updated_at = CURRENT_TIMESTAMP
            """
        else:
            sql = """
                INSERT INTO extracted_data (doc_id, json_payload, latency_ms)
                VALUES (:doc_id, :json_payload, :latency_ms)
                ON CONFLICT(doc_id) DO UPDATE SET
                    json_payload = excluded.json_payload,
                    latency_ms = excluded.latency_ms,
                    updated_at = CURRENT_TIMESTAMP
            """
        conn.execute(
            text(sql),
            {"doc_id": doc_id, "json_payload": payload_str, "latency_ms": latency_ms},
        )
        row = conn.execute(
            text("SELECT * FROM extracted_data WHERE doc_id = :doc_id"),
            {"doc_id": doc_id},
        ).mappings().first()
    item = _row_to_dict(row)
    item["data"] = payload
    return item


def get_extracted_data(doc_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            text("SELECT * FROM extracted_data WHERE doc_id = :doc_id"),
            {"doc_id": doc_id},
        ).mappings().first()
    if not row:
        return None
    item = _row_to_dict(row)
    try:
        item["data"] = json.loads(item.get("json_payload") or "{}")
    except json.JSONDecodeError:
        item["data"] = {}
    return item


def insert_evaluation(
    doc_id: str,
    question: str,
    expected_keyword: str,
    generated_answer: str,
    retrieval_hit: bool,
    retrieval_score: float,
    keyword_match: bool,
    faithfulness_pass: bool,
    faithfulness_score: float,
    faithfulness_reason: str,
    cited_pages: List[int],
    latency_ms: int,
) -> Dict[str, Any]:
    cited_pages_str = json.dumps(cited_pages)
    with get_connection() as conn:
        res = conn.execute(
            text(
                """
                INSERT INTO evaluations (
                    doc_id, question, expected_keyword, generated_answer,
                    retrieval_hit, retrieval_score, keyword_match,
                    faithfulness_pass, faithfulness_score, faithfulness_reason,
                    cited_pages_json, latency_ms
                ) VALUES (
                    :doc_id, :question, :expected_keyword, :generated_answer,
                    :retrieval_hit, :retrieval_score, :keyword_match,
                    :faithfulness_pass, :faithfulness_score, :faithfulness_reason,
                    :cited_pages_json, :latency_ms
                )
                """
            ),
            {
                "doc_id": doc_id,
                "question": question,
                "expected_keyword": expected_keyword,
                "generated_answer": generated_answer,
                "retrieval_hit": int(retrieval_hit),
                "retrieval_score": round(retrieval_score, 4),
                "keyword_match": int(keyword_match),
                "faithfulness_pass": int(faithfulness_pass),
                "faithfulness_score": round(faithfulness_score, 4),
                "faithfulness_reason": faithfulness_reason,
                "cited_pages_json": cited_pages_str,
                "latency_ms": latency_ms,
            },
        )
        new_id = res.lastrowid
        row = conn.execute(
            text("SELECT * FROM evaluations WHERE id = :id"),
            {"id": new_id},
        ).mappings().first()
    item = _row_to_dict(row)
    item["retrieval_hit"] = bool(item["retrieval_hit"])
    item["keyword_match"] = bool(item["keyword_match"])
    item["faithfulness_pass"] = bool(item["faithfulness_pass"])
    item["cited_pages"] = cited_pages
    return item


def get_analytics_summary() -> Dict[str, Any]:
    with get_connection() as conn:
        doc_stats = conn.execute(
            text(
                """
                SELECT COUNT(*) AS total_documents,
                       COALESCE(SUM(chunk_count), 0) AS total_chunks,
                       COALESCE(SUM(total_pages), 0) AS total_pages
                FROM documents
                """
            )
        ).mappings().first()

        chat_stats = conn.execute(
            text(
                """
                SELECT COUNT(*) AS total_queries,
                       COALESCE(AVG(latency_ms), 0) AS avg_latency_ms
                FROM chat_history
                """
            )
        ).mappings().first()

        ext_stats = conn.execute(
            text("SELECT COUNT(*) AS total_extractions FROM extracted_data")
        ).mappings().first()

        eval_stats = conn.execute(
            text(
                """
                SELECT COUNT(*) AS total_evaluations,
                       COALESCE(AVG(retrieval_hit), 0) AS retrieval_hit_rate,
                       COALESCE(AVG(keyword_match), 0) AS keyword_match_rate,
                       COALESCE(AVG(faithfulness_pass), 0) AS faithfulness_pass_rate
                FROM evaluations
                """
            )
        ).mappings().first()

        doc_breakdown_rows = conn.execute(
            text(
                """
                SELECT d.id, d.filename, d.total_pages, d.chunk_count, d.file_size_kb,
                       (SELECT COUNT(*) FROM chat_history c WHERE c.doc_id = d.id) AS query_count,
                       (SELECT COUNT(*) FROM evaluations e WHERE e.doc_id = d.id) AS eval_count
                FROM documents d
                ORDER BY d.chunk_count DESC, d.created_at DESC
                LIMIT 12
                """
            )
        ).mappings().all()

        recent_queries_rows = conn.execute(
            text(
                """
                SELECT id, doc_id, scope_label, question, latency_ms, created_at
                FROM chat_history
                ORDER BY created_at DESC, id DESC
                LIMIT 12
                """
            )
        ).mappings().all()

        recent_evals_rows = conn.execute(
            text(
                """
                SELECT e.id, e.doc_id, COALESCE(d.filename, 'Deleted Document') AS filename,
                       e.question, e.expected_keyword, e.generated_answer,
                       e.retrieval_hit, e.retrieval_score, e.keyword_match,
                       e.faithfulness_pass, e.faithfulness_score, e.faithfulness_reason,
                       e.cited_pages_json, e.latency_ms, e.created_at
                FROM evaluations e
                LEFT JOIN documents d ON d.id = e.doc_id
                ORDER BY e.created_at DESC, e.id DESC
                LIMIT 15
                """
            )
        ).mappings().all()

    recent_evals: List[Dict[str, Any]] = []
    for row in recent_evals_rows:
        item = _row_to_dict(row)
        item["retrieval_hit"] = bool(item["retrieval_hit"])
        item["keyword_match"] = bool(item["keyword_match"])
        item["faithfulness_pass"] = bool(item["faithfulness_pass"])
        try:
            item["cited_pages"] = json.loads(item.get("cited_pages_json") or "[]")
        except json.JSONDecodeError:
            item["cited_pages"] = []
        recent_evals.append(item)

    recent_queries = [_row_to_dict(r) for r in recent_queries_rows]
    latency_series = [
        {"id": q["id"], "latency_ms": q["latency_ms"], "scope_label": q["scope_label"], "created_at": q["created_at"]}
        for q in reversed(recent_queries)
    ]

    return {
        "db_backend": _db_backend,
        "total_documents": int(doc_stats["total_documents"] or 0),
        "total_chunks": int(doc_stats["total_chunks"] or 0),
        "total_pages": int(doc_stats["total_pages"] or 0),
        "total_queries": int(chat_stats["total_queries"] or 0),
        "avg_latency_ms": round(float(chat_stats["avg_latency_ms"] or 0.0), 1),
        "total_extractions": int(ext_stats["total_extractions"] or 0),
        "total_evaluations": int(eval_stats["total_evaluations"] or 0),
        "retrieval_hit_rate": round(float(eval_stats["retrieval_hit_rate"] or 0.0) * 100.0, 1),
        "keyword_match_rate": round(float(eval_stats["keyword_match_rate"] or 0.0) * 100.0, 1),
        "faithfulness_pass_rate": round(float(eval_stats["faithfulness_pass_rate"] or 0.0) * 100.0, 1),
        "document_breakdown": [_row_to_dict(r) for r in doc_breakdown_rows],
        "recent_queries": recent_queries,
        "recent_evaluations": recent_evals,
        "latency_series": latency_series,
    }
