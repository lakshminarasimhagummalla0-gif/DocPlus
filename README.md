# DocPlus — Enterprise Document & Data Intelligence Platform

A handcrafted, full-stack SaaS RAG platform inspired by **Linear**, **Perplexity**, and **Vercel**—built with **FastAPI**, **FAISS**, **Sentence Transformers**, **Gemini 2.5 Flash**, **bcrypt + PyJWT Auth**, **MySQL** (with automatic local SQLite fallback), and **Vanilla JS**.

---

## Key Features

- **Secure Multi-User Authentication**: Email/password **Signup / Login / Logout** powered by `bcrypt` password hashing and `PyJWT` (`HS256`) supporting both `Authorization: Bearer` headers and `HttpOnly; SameSite=Lax` session cookies. Every user's documents, FAISS search scope, chat history, extractions, PDF previews, and evaluations are strictly isolated via `user_id` ownership checks.
- **Restrained Obsidian / Light SaaS UI**: High-contrast dark default (`#09090B`, `#111113`, `#18181B`, hairline `rgba(255,255,255,0.08)` borders, `#3B82F6` accent, `#FAFAFA` primary buttons) + persisted Light mode, `Inter` + `JetBrains Mono` typography, and responsive mobile slide-over drawer.
- **Upload-to-Preview Flow**: Global drag-and-drop overlay, inline staged progress states (`Uploading…` → `Parsing pages…` → `Chunking & Embedding…` → `Ready`), auto-select, right-side **Split PDF Preview Panel** (`<iframe src="/api/documents/{doc_id}/file#page=X">`), and 3 starter prompts.
- **Grounded RAG & Inline Citations**: Hovering any `[p. X]` chip previews the matching excerpt tooltip; clicking simultaneously expands/highlights the evidence card (with cosine similarity bar) AND jumps the PDF preview iframe directly to `#page=X`.
- **One-Click Next Actions**: Under every answer, click `Extract Structured Data` (auto-triggers extraction if missing), `Ask Follow-up`, or `Run Self-Evaluation` (pre-fills document & question in Analytics).
- **Dual-Database & Resilient AI Engine**: Uses **MySQL 8+** as primary database (`SQLAlchemy QueuePool` + `PyMySQL`, safe idempotent `user_id` migrations) with automatic local SQLite fallback (`data/docplus_local.db`). Uses **Gemini 2.5 Flash** (`google-genai`) when `GEMINI_API_KEY` is configured, falling back to real local FAISS extractive retrieval + heuristic extraction when offline/unconfigured.

---

## API Endpoints

Swagger UI: **`/api/docs`**

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/health` | Public | Checks DB (`SELECT 1`), `GEMINI_API_KEY` validity, and FAISS index |
| `POST` | `/api/auth/signup` | Public | Register a new account (`bcrypt` + JWT cookie & token) |
| `POST` | `/api/auth/login` | Public | Sign in and issue signed JWT session |
| `POST` | `/api/auth/logout` | Public | Clear session cookie |
| `GET` | `/api/auth/me` | Required | Fetch current authenticated user |
| `POST` | `/api/upload` | Required | Upload PDF, parse pages, chunk, embed, store in FAISS & DB |
| `POST` | `/api/sample-pdf` | Required | Generate & index a 5-page enterprise sample PDF |
| `GET` | `/api/documents` | Required | List current user's documents and chunk counts |
| `GET` | `/api/documents/{doc_id}/file` | Required | Stream user's original PDF inline for preview iframe |
| `GET` | `/api/documents/{doc_id}/pages/{page_number}` | Required | Extracted text & chunk count for a specific page |
| `DELETE` | `/api/documents/{doc_id}` | Required | Delete user's document and atomically rebuild FAISS |
| `POST` | `/api/ask` | Required | Grounded RAG Q&A (strictly scoped to user's chunks) |
| `GET` | `/api/history/{doc_id}` | Required | Conversation history (`__all__` for cross-doc scope) |
| `GET` | `/api/documents/{doc_id}/export-chat` | Required | Export chat history as Markdown (`.md`) |
| `POST` | `/api/extract/{doc_id}` | Required | Extract structured JSON and save in DB |
| `GET` | `/api/extract/{doc_id}` | Required | Fetch saved structured JSON extraction |
| `GET` | `/api/analytics` | Required | User-scoped KPIs, latency series, and eval logs |
| `POST` | `/api/evaluate/{doc_id}` | Required | Run Retrieval Hit + Keyword + Faithfulness check |
| `POST` | `/api/settings/gemini-key` | Required | Save & verify `GEMINI_API_KEY` in `.env` at runtime |
| `POST` | `/api/settings/reconnect-db` | Required | Retry connecting to MySQL |

---

## Local Quick Start

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS / Linux:      source venv/bin/activate
pip install -r backend/requirements.txt

cp .env.example .env
# Edit .env with GEMINI_API_KEY, JWT_SECRET, and MySQL credentials

uvicorn backend.main:app --reload
```

Open **`http://localhost:8000`**, create an account, and upload a PDF (or load the 5-page sample report).

---

## Deployment (Railway / Render / Docker)

Deployment configs included: [Dockerfile](./Dockerfile), [railway.json](./railway.json), [render.yaml](./render.yaml), and [Procfile](./Procfile) (`uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`).

Set these environment variables in your hosting dashboard:
- `GEMINI_API_KEY` — Google AI Studio key for Gemini 2.5 Flash
- `JWT_SECRET` — Long random string (`openssl rand -hex 32`)
- `COOKIE_SECURE` — Set to `true` on HTTPS production domains
- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DB` — Optional (falls back to SQLite if unset)

> **Security:** `.env`, `data/`, `uploads/`, and `faiss_store/` are excluded via `.gitignore` and `.dockerignore`.
