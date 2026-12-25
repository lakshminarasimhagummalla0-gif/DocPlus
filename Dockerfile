# DocPlus — Production Container (Render / Railway / Hugging Face Spaces)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    ENABLE_SQLITE_FALLBACK=true \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install minimal system runtime libraries required by faiss-cpu & pypdf
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the container dramatically smaller & faster
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# Install DocPlus backend dependencies
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

# Copy application source
COPY backend ./backend
COPY frontend ./frontend
COPY .env.example ./.env.example
COPY README.md ./README.md

# Ensure writable runtime directories for non-root platforms (e.g. HF Spaces UID 1000)
RUN mkdir -p /app/uploads /app/faiss_store /app/data /app/.cache/huggingface && \
    chmod -R 777 /app/uploads /app/faiss_store /app/data /app/.cache

EXPOSE 8000

# Honor dynamic $PORT injected by Render, Railway, Cloud Run, or HF Spaces (7860)
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
