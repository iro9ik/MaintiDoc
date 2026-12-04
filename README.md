# MaintiDoc

MaintiDoc is a local-first, read-only multimodal RAG assistant for industrial maintenance technicians that combines PDF text/table extraction, CLIP diagram matching, PGVector storage, and Ollama-backed LangChain tool calling inside a minimalist dark Streamlit interface.

## Key Capabilities

- **Multimodal PDF ingestion (`src/ingestion/`)**: Extracts text chunks, tables, and embedded diagrams from maintenance manuals using PyMuPDF and LlamaIndex, storing 768-dim text embeddings (`nomic-embed-text`) and 512-dim CLIP image embeddings (`ViT-B-32`) in PostgreSQL/PGVector.
- **Grounded agentic RAG (`src/agent/`)**: Uses LangChain tool calling (`search_text_and_tables`, `search_images_and_diagrams`, `match_uploaded_photo`) with an Ollama LLM (`temperature=0`), verifiable `[doc, p. X, type]` citations, explicit out-of-context refusals, and a read-only technician safety notice.
- **Minimalist Streamlit workspace (`src/app.py`, `src/ui_components.py`)**:
  - **Chat**: Centered workspace with starter prompts, streaming responses, expandable citations, diagram previews, inline PDF auto-ingestion, and uploaded photo matching.
  - **Artifacts**: Indexed manual statistics, drag-and-drop PDF ingestion with progress indicator, and atomic DB + disk deletion via confirmation dialog.
  - **Tickets & Connectors**: Structured views prepared for Étape 3 ticket workflows and Étape 4 messaging/MCP integrations.
- **Local session persistence (`src/session_manager.py`)**: Thread-safe, atomic JSON chat history storage with pinning, sorting (`Recent`/`Old`), and deletion.

## Repository Structure

```text
projet/
├── .streamlit/config.toml        # Minimalist dark Streamlit theme configuration
├── data/                         # Runtime storage (ignored by git)
├── docs/
│   └── note_technique_etape1.md  # Étape 1 technical architecture note
├── notebooks/
│   └── 01_multimodal_rag_poc.ipynb
├── src/
│   ├── app.py                    # Streamlit application shell & session controller
│   ├── config.py                 # Environment settings, limits, and redaction helpers
│   ├── session_manager.py        # Atomic local JSON chat history store
│   ├── ui_components.py          # Dark UI styling, safe renderers, and page views
│   ├── agent/
│   │   ├── rag_agent.py          # LangChain tool-calling agent and streaming loop
│   │   └── tools.py              # Grounded multimodal retrieval tools
│   └── ingestion/
│       ├── pdf_parser.py         # PyMuPDF + LlamaIndex chunk/table/image parser
│       ├── image_processor.py    # OpenCLIP embeddings and optional VLM descriptions
│       └── vector_store.py       # PostgreSQL/PGVector schema, ingestion, and search
├── tests/
│   ├── test_agent.py
│   ├── test_e2e.py
│   ├── test_ingestion.py
│   ├── test_session_manager.py
│   ├── test_ui_and_sessions.py
│   └── e2e_suite/                # Tier 1-4 E2E suite + Node CDP browser check
├── .env.example
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Prerequisites

- Python 3.12+
- Docker (for `pgvector/pgvector:pg16`)
- Ollama running locally (`http://127.0.0.1:11434`) with:
  - LLM model (default: `maternion/mimo-v2.6:9b-instruct`)
  - Embedding model (default: `nomic-embed-text:latest`)
- Node.js 24+ and Chrome or Edge (optional, for `live_browser_check.mjs`)

## Setup

1. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` if your PostgreSQL port (e.g., `5432` vs `5433`) or Ollama models differ from the defaults.

2. **Start PGVector and Ollama:**
   ```powershell
   docker compose up -d
   ollama pull nomic-embed-text:latest
   ollama pull maternion/mimo-v2.6:9b-instruct
   ```

3. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

## Running the App

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

## Running Tests

```powershell
# Unit and live integration tests (requires running PGVector and Ollama for live tests)
.\.venv\Scripts\python.exe -m pytest tests/test_session_manager.py tests/test_agent.py tests/test_ui_and_sessions.py tests/test_ingestion.py tests/test_e2e.py -v

# Opaque-box E2E test suite (Tiers 1-4)
.\.venv\Scripts\python.exe -m pytest tests/e2e_suite -v

# Live headless browser verification (with Streamlit running on port 8501)
node tests/e2e_suite/live_browser_check.mjs --url http://localhost:8501 --expect-ollama up
```
