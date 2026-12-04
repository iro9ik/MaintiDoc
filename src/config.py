"""Central configuration for MaintiDoc multimodal RAG."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Directory paths
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_PDFS_DIR: Path = DATA_DIR / "raw_pdfs"
EXTRACTED_IMAGES_DIR: Path = DATA_DIR / "extracted_images"
CHAT_HISTORY_DIR: Path = DATA_DIR / "chat_history"
TMP_UPLOADS_DIR: Path = DATA_DIR / "tmp_uploads"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# PostgreSQL / PGVector configuration
POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT: int = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB: str = os.getenv("POSTGRES_DB", "maintidoc")
POSTGRES_USER: str = os.getenv("POSTGRES_USER", "maintidoc")
POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "maintidoc")
POSTGRES_CONNECT_TIMEOUT: int = int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "3"))
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)

# Ollama configuration
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL: str = os.getenv("OLLAMA_LLM_MODEL", "maternion/mimo-v2.6:9b-instruct")
OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
OLLAMA_VLM_MODEL: str = os.getenv("OLLAMA_VLM_MODEL", "")
OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "16384"))

# CLIP & Embedding dimensions
CLIP_MODEL_NAME: str = os.getenv("CLIP_MODEL_NAME", "ViT-B-32")
CLIP_PRETRAINED: str = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
TEXT_EMBED_DIM: int = int(os.getenv("TEXT_EMBED_DIM", "768"))
CLIP_EMBED_DIM: int = int(os.getenv("CLIP_EMBED_DIM", "512"))

# Upload size bounds (bytes)
MAX_PDF_UPLOAD_BYTES: int = int(os.getenv("MAX_PDF_UPLOAD_BYTES", str(50 * 1024 * 1024)))
MAX_IMAGE_UPLOAD_BYTES: int = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(15 * 1024 * 1024)))

_DB_URI_RE = re.compile(r"postgres(?:ql)?://[^\s'\"<>]+", re.IGNORECASE)
_USER_PASS_AT_RE = re.compile(r"[^\s:@/'\"<>]+:[^\s@'\"<>]+@")


def redact_sensitive_text(text: str) -> str:
    """Strip database connection URIs and inline user:password@ credentials from text."""
    if not text:
        return ""
    cleaned = _DB_URI_RE.sub("[redacted-database-url]", str(text))
    return _USER_PASS_AT_RE.sub("[redacted-credentials]@", cleaned)


def ensure_directories() -> None:
    """Create data directories if they do not exist."""
    RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    TMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
