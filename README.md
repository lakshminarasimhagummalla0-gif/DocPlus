# DocPlus — Enterprise Document & Data Intelligence Platform

A handcrafted, SaaS-style full-stack RAG platform inspired by **Linear**, **Perplexity**, and **Vercel**—built with **FastAPI**, **FAISS**, **Sentence Transformers**, **Gemini 2.5 Flash**, **MySQL** (with automatic local SQLite fallback), and **Vanilla JS**.

Upload one or multiple PDFs, ask grounded questions with **clickable inline `[p. X]` citations**, jump a **split-screen PDF Preview iframe** straight to the cited page, extract **schema-validated business JSON** (exportable to CSV/JSON), and evaluate retrieval quality & faithfulness in a live **Analytics & Evaluation** view.

---

## Key Features

- **Linear × Perplexity × Vercel Design System**: Restrained Obsidian dark mode (`#09090B`, `#111113`, `#18181B`, hairline `rgba(255,255,255,0.08)` borders, single `#3B82F6` accent, `#FAFAFA` primary buttons) + persisted Light mode, `Inter` + `JetBrains Mono` typography, smooth transitions, and mobile slide-over drawer.
- **Seamless Upload-to-Preview Flow**: Global drag-and-drop overlay, inline staged progress row (`Uploading…` → `Parsing pages…` → `Chunking & Embedding…` → `Ready`), auto-selects the new PDF, opens Chat + **right-side PDF Preview Panel** at Page 1, and shows 3 tailored starter prompts.
- **Split-Screen Citation Verification**: Hovering any `[p. X]` chip displays a quick snippet tooltip; clicking simultaneously expands/highlights the matching source evidence card (with cosine similarity bar) AND jumps the `<iframe src="/api/documents/{doc_id}/file#page=X">` PDF viewer directly to that page (with a `Text` fallback toggle).
- **One-Click Next Actions**: Under every completed answer, click `Extract Structured Data` (auto-triggers extraction if missing), `Ask Follow-up`, or `Run Self-Evaluation` (pre-fills document & question in Analytics).
- **Dual-Database & Zero-Key Resilience**: Uses **MySQL 8+** as primary database (`SQLAlchemy QueuePool` + `PyMySQL`), seamlessly falling back to local SQLite (`data/docflow_local.db`) when MySQL is offline. Uses **Gemini 2.5 Flash** (`google-genai`) when `GEMINI_API_KEY` is configured, and falls back to real local FAISS extractive retrieval + heuristic extraction otherwise.
- **RAG Evaluation & Analytics**: Minimal KPI cards (`Documents`, `Chunks Indexed`, `Queries`, `Avg Latency`), SVG latency chart, document chunk breakdown, and interactive **Run Self-Evaluation** table logging Retrieval Hit Rate, Keyword Match, and Faithfulness.

---

## Architecture

```mermaid
flowchart LR
    UI["DocPlus SPA\n(HTML5 / CSS3 / Vanilla JS\n+ Split PDF Preview)"] -->|"REST /api/*"| API["FastAPI Backend\n(Uvicorn + Pydantic v2)"]

    subgraph Ingestion ["PDF Ingestion & Vector Engine"]
        API -->|"POST /api/upload"| PDF["pypdf Parser\n(Exact Page Numbers)"]
        PDF --> CHUNK["Overlapping Chunker\n(Boundary-Aware)"]
        CHUNK --> EMB["SentenceTransformer\n(all-MiniLM-L6-v2)"]
        EMB --> FAISS["FAISS IndexFlatIP\n(L2-Normalized Cosine)"]
    end

    subgraph RAG ["Grounded RAG & Intelligence"]
        API -->|"POST /api/ask"| SEARCH["Vector Search\n(Single Doc or Global)"]
        SEARCH --> FAISS
        SEARCH --> GEM["Gemini 2.5 Flash\n(or Local Extractive Fallback)"]
        API -->|"POST /api/extract/{id}"| GEM
        API -->|"POST /api/evaluate/{id}"| GEM
    end

    API <-->|"SQLAlchemy Core\n(Parameterized SQL)"| DB[("MySQL 8+ Primary\nor Local SQLite Fallback")]
```

---

## API Endpoints

Swagger UI: **`/api/docs`**

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Live status for DB (`mysql`/`sqlite`), Gemini, and FAISS |
| `POST` | `/api/upload` | Upload PDF, parse pages, chunk, embed, update FAISS & DB |
| `POST` | `/api/sample-pdf` | Generate & index a 5-page enterprise sample PDF |
| `GET` | `/api/documents` | List all uploaded documents and aggregate chunk counts |
| `GET` | `/api/documents/{doc_id}/file` | Stream original PDF inline for split-screen preview iframe |
| `GET` | `/api/documents/{doc_id}/pages/{page_number}` | Extracted text & chunk count for a specific page |
| `DELETE` | `/api/documents/{doc_id}` | Delete document records and atomically rebuild FAISS |
| `POST` | `/api/ask` | Grounded RAG Q&A with clickable citations & latency (`ms`) |
| `GET` | `/api/history/{doc_id}` | Conversation history (`__all__` for cross-doc scope) |
| `GET` | `/api/documents/{doc_id}/export-chat` | Export conversation history as Markdown (`.md`) |
| `POST` | `/api/extract/{doc_id}` | Extract strict structured JSON & persist in DB |
| `GET` | `/api/extract/{doc_id}` | Fetch saved structured JSON extraction |
| `GET` | `/api/analytics` | Live KPIs, latency series, doc breakdown, and eval logs |
| `POST` | `/api/evaluate/{doc_id}` | Run Retrieval Hit + Keyword + Faithfulness self-evaluation |
| `POST` | `/api/settings/gemini-key` | Save & activate `GEMINI_API_KEY` in `.env` at runtime |
| `POST` | `/api/settings/reconnect-db` | Retry connecting to MySQL |

---

## Local Quick Start

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS / Linux:      source venv/bin/activate
pip install -r backend/requirements.txt

cp .env.example .env
# Edit .env with GEMINI_API_KEY and MySQL credentials (optional — runs locally without them!)

uvicorn backend.main:app --reload
```

Open **`http://localhost:8000`**.

---

## One-Click Cloud Deployment

DocPlus ships ready for Docker deployment across platforms supporting Python ML workloads (`faiss-cpu`, `torch`, `sentence-transformers`):

- **Railway** ([railway.json](./railway.json) + [Dockerfile](./Dockerfile)): Connect your GitHub repo → Railway auto-detects `Dockerfile`, sets `$PORT`, and monitors `/api/health`.
- **Render** ([render.yaml](./render.yaml) + [Dockerfile](./Dockerfile)): Create a new Blueprint from your GitHub repo and supply `GEMINI_API_KEY` (plus optional MySQL env vars).
- **Hugging Face Spaces (Docker, Free 16 GB RAM)**: Best zero-cost option for `sentence-transformers` + `faiss-cpu`. Set Space SDK to Docker and push this repo.

> **Security:** `.env`, `data/`, `uploads/`, and `faiss_store/` are strictly excluded via `.gitignore` and `.dockerignore`. Never commit API keys or database passwords.
