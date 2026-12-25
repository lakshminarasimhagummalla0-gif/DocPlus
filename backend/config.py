"""
Configuration module for DocFlow AI.

Loads runtime settings from environment variables and a root-level `.env` file
using Pydantic v2 Settings. Never hardcode API keys or database passwords here.
"""

import re
from pathlib import Path
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root resolves to the parent directory of `backend/`.
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"


class Settings(BaseSettings):
    """Strongly typed application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App Metadata ---
    app_name: str = "DocFlow AI — Enterprise Document & Data Intelligence Platform"
    app_version: str = "2.0.0"
    debug: bool = False
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # --- Gemini API ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # --- MySQL Database (Primary) ---
    mysql_host: str = Field(default="127.0.0.1", alias="MYSQL_HOST")
    mysql_port: int = Field(default=3306, alias="MYSQL_PORT")
    mysql_user: str = Field(default="root", alias="MYSQL_USER")
    mysql_password: str = Field(default="", alias="MYSQL_PASSWORD")
    mysql_db: str = Field(default="docflow_ai", alias="MYSQL_DB")
    mysql_pool_size: int = Field(default=5, alias="MYSQL_POOL_SIZE")
    mysql_max_overflow: int = Field(default=10, alias="MYSQL_MAX_OVERFLOW")

    # --- Local SQLite Fallback (used automatically when MySQL is offline) ---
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

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "docflow_local.db"

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_file_size_bytes(self) -> int:
        """Convert max upload size in MB to bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def is_gemini_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        key = (self.gemini_api_key or "").strip()
        placeholders = {
            "",
            "your_gemini_api_key_here",
            "YOUR_GEMINI_API_KEY",
            "replace-with-your-key",
        }
        return key not in placeholders and len(key) >= 12


def update_env_gemini_key(new_key: str) -> None:
    """
    Safely persist a Gemini API key to `.env` and update runtime `settings`
    in memory so users can enable Gemini 2.5 Flash directly from the UI.
    """
    cleaned = new_key.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("API key contains invalid control characters.")
    if len(cleaned) < 12 or len(cleaned) > 256:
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
    settings.gemini_api_key = cleaned


settings = Settings()

# Ensure runtime directories exist so file saves, SQLite fallback, and FAISS succeed.
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.faiss_dir.mkdir(parents=True, exist_ok=True)
settings.data_dir.mkdir(parents=True, exist_ok=True)
