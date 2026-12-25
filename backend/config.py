"""
Configuration module for DocPlus.

Loads `.env` from the absolute project root (`Path(__file__).resolve().parent.parent / ".env"`)
with `override=False` so OS environment variables injected by Railway / Render / Docker
always take priority over local `.env` values.

Strips surrounding whitespace and quotes from secrets (`GEMINI_API_KEY`, `JWT_SECRET`)
and supports live runtime updates without restarting the server.
"""

import logging
import os
import re
import secrets
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("docplus.config")

# Absolute path to project root and root-level `.env`
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load `.env` into os.environ WITHOUT overriding already-set OS environment variables.
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "YOUR_GEMINI_API_KEY",
    "replace-with-your-key",
    "changeme",
}

_PROCESS_FALLBACK_JWT_SECRET = secrets.token_urlsafe(48)


def _clean_secret(raw: str) -> str:
    """Trim whitespace and matching single/double wrapping quotes from secrets."""
    val = (raw or "").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1].strip()
    return val


class Settings(BaseSettings):
    """Strongly typed application settings loaded from OS env and root `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App Metadata ---
    app_name: str = "DocPlus — Enterprise Document & Data Intelligence Platform"
    app_version: str = "2.1.0"
    debug: bool = False
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # --- Authentication (JWT + bcrypt) ---
    jwt_secret: str = Field(default="", alias="JWT_SECRET")
    jwt_expire_hours: int = Field(default=168, alias="JWT_EXPIRE_HOURS", ge=1, le=720)
    cookie_secure: bool = Field(default=False, alias="COOKIE_SECURE")

    # --- Gemini API ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # --- MySQL Database (Primary) ---
    mysql_host: str = Field(default="127.0.0.1", alias="MYSQL_HOST")
    mysql_port: int = Field(default=3306, alias="MYSQL_PORT")
    mysql_user: str = Field(default="root", alias="MYSQL_USER")
    mysql_password: str = Field(default="", alias="MYSQL_PASSWORD")
    mysql_db: str = Field(default="docplus", alias="MYSQL_DB")
    mysql_pool_size: int = Field(default=5, alias="MYSQL_POOL_SIZE")
    mysql_max_overflow: int = Field(default=10, alias="MYSQL_MAX_OVERFLOW")

    # --- Local SQLite Fallback (active automatically if MySQL is offline) ---
    enable_sqlite_fallback: bool = Field(default=True, alias="ENABLE_SQLITE_FALLBACK")

    # --- Ingestion & RAG Tuning ---
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE", ge=200, le=4000)
    chunk_overlap: int = Field(default=180, alias="CHUNK_OVERLAP", ge=0, le=1000)
    default_top_k: int = Field(default=6, alias="DEFAULT_TOP_K", ge=1, le=20)
    max_file_size_mb: int = Field(default=25, alias="MAX_FILE_SIZE_MB", ge=1, le=200)
    max_extraction_chars: int = Field(default=60000, alias="MAX_EXTRACTION_CHARS", ge=5000, le=200000)

    # --- Local Storage Paths ---
    upload_dir: Path = BASE_DIR / "uploads"
    faiss_dir: Path = BASE_DIR / "faiss_store"
    data_dir: Path = BASE_DIR / "data"
    frontend_dir: Path = BASE_DIR / "frontend"

    @field_validator("gemini_api_key", "jwt_secret", mode="before")
    @classmethod
    def _strip_quotes(cls, value):
        return _clean_secret(str(value or ""))

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "docplus_local.db"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def get_gemini_api_key(self) -> str:
        """
        Return the active Gemini API key, prioritizing live OS environment
        variables so runtime changes are always picked up cleanly.
        """
        env_key = _clean_secret(os.environ.get("GEMINI_API_KEY", ""))
        if env_key and env_key not in _PLACEHOLDER_KEYS:
            if self.gemini_api_key != env_key:
                self.gemini_api_key = env_key
            return env_key
        cleaned = _clean_secret(self.gemini_api_key)
        return "" if cleaned in _PLACEHOLDER_KEYS else cleaned

    @property
    def is_gemini_configured(self) -> bool:
        key = self.get_gemini_api_key()
        return bool(key) and key not in _PLACEHOLDER_KEYS and len(key) >= 12

    def get_jwt_secret(self) -> str:
        """
        Return the JWT signing secret from env / `.env`.
        Falls back to a process-local CSPRNG secret in dev if unset (with warning).
        """
        env_secret = _clean_secret(os.environ.get("JWT_SECRET", ""))
        if env_secret and env_secret not in _PLACEHOLDER_KEYS and len(env_secret) >= 16:
            return env_secret
        cleaned = _clean_secret(self.jwt_secret)
        if cleaned and cleaned not in _PLACEHOLDER_KEYS and len(cleaned) >= 16:
            return cleaned
        return _PROCESS_FALLBACK_JWT_SECRET


def update_env_gemini_key(new_key: str) -> None:
    """
    Safely persist a Gemini API key into `.env` and update runtime env/settings
    in memory so Gemini 2.5 Flash activates immediately without restarting.
    """
    cleaned = _clean_secret(new_key)
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("API key contains invalid control characters.")
    if len(cleaned) < 12 or len(cleaned) > 256 or cleaned in _PLACEHOLDER_KEYS:
        raise ValueError("Please enter a valid Gemini API key.")

    lines: List[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    elif (BASE_DIR / ".env.example").exists():
        lines = (BASE_DIR / ".env.example").read_text(encoding="utf-8").splitlines()

    updated = False
    key_pattern = re.compile(r"^\s*GEMINI_API_KEY\s*=")
    out_lines: List[str] = []
    for line in lines:
        if key_pattern.match(line):
            out_lines.append(f"GEMINI_API_KEY={cleaned}")
            updated = True
        else:
            out_lines.append(line)

    if not updated:
        out_lines.append(f"GEMINI_API_KEY={cleaned}")

    ENV_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    os.environ["GEMINI_API_KEY"] = cleaned
    settings.gemini_api_key = cleaned


settings = Settings()

if not settings.jwt_secret or settings.jwt_secret in _PLACEHOLDER_KEYS:
    logger.warning(
        "JWT_SECRET is not set; using an ephemeral CSPRNG secret for this process. "
        "Set JWT_SECRET in your environment/.env for persistent sessions across restarts."
    )

settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.faiss_dir.mkdir(parents=True, exist_ok=True)
settings.data_dir.mkdir(parents=True, exist_ok=True)
