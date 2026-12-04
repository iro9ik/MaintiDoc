"""PGVector storage and multimodal retrieval using psycopg and Ollama embeddings."""

from __future__ import annotations

import urllib.error
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import httpx
import ollama
import psycopg
from llama_index.embeddings.ollama import OllamaEmbedding
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.config import (
    CLIP_EMBED_DIM,
    DATABASE_URL,
    EXTRACTED_IMAGES_DIR,
    MAX_PDF_UPLOAD_BYTES,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    POSTGRES_CONNECT_TIMEOUT,
    PROJECT_ROOT,
    RAW_PDFS_DIR,
    TEXT_EMBED_DIM,
    redact_sensitive_text,
)
from src.ingestion.image_processor import (
    ProcessedImage,
    embed_image,
    embed_text_clip,
    process_images,
)
from src.ingestion.pdf_parser import parse_pdf

_EMBED_BATCH_SIZE = 16
_MAX_TOP_K = 100
_POSTGRES_ERROR_MARKERS = ("postgresql", "postgres", "psycopg", "5432", "5433")
_REAL_REGISTER_VECTOR = register_vector
_DEFAULT_DB_UNAVAILABLE_MSG = (
    "Le service PostgreSQL (Docker) est inaccessible. "
    "Démarrez le conteneur PostgreSQL puis réessayez."
)
_DEFAULT_OLLAMA_UNAVAILABLE_MSG = (
    "Le service Ollama est inaccessible. "
    "Démarrez Ollama puis réessayez."
)


class ServiceUnavailableError(RuntimeError):
    """Raised when an external infrastructure dependency (PostgreSQL or Ollama) is unreachable."""

    def __init__(self, service: str, user_message: str) -> None:
        self.service = service
        sanitized = redact_sensitive_text(user_message)
        lowered = sanitized.lower()
        if service == "PostgreSQL" and "postgresql" not in lowered and "docker" not in lowered:
            sanitized = _DEFAULT_DB_UNAVAILABLE_MSG
        elif service == "Ollama" and "ollama" not in lowered:
            sanitized = _DEFAULT_OLLAMA_UNAVAILABLE_MSG
        self.user_message = sanitized
        super().__init__(sanitized)


class DatabaseUnavailableError(ServiceUnavailableError):
    """Raised when PostgreSQL / PGVector cannot be reached."""

    def __init__(self, user_message: str = _DEFAULT_DB_UNAVAILABLE_MSG) -> None:
        super().__init__("PostgreSQL", user_message)


class OllamaUnavailableError(ServiceUnavailableError):
    """Raised when Ollama cannot be reached."""

    def __init__(self, user_message: str = _DEFAULT_OLLAMA_UNAVAILABLE_MSG) -> None:
        super().__init__("Ollama", user_message)


def _validate_positive_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return value


def _validate_doc_name(doc_name: Any) -> str:
    if not isinstance(doc_name, str):
        raise ValueError(f"Invalid doc_name: {doc_name!r}")
    if not doc_name or not doc_name.strip() or doc_name.strip() != doc_name:
        raise ValueError("doc_name must not be empty or padded with whitespace")
    if doc_name.startswith("."):
        raise ValueError(f"Invalid doc_name: {doc_name!r}")
    if any(bad in doc_name for bad in ("..", "/", "\\", ":", "\x00")):
        raise ValueError(f"Invalid doc_name: {doc_name!r}")
    if doc_name in (".", ".."):
        raise ValueError(f"Invalid doc_name: {doc_name!r}")
    parsed = Path(doc_name)
    if parsed.name != doc_name or parsed.stem in ("", ".", ".."):
        raise ValueError(f"Invalid doc_name: {doc_name!r}")
    return doc_name


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its __cause__ / __context__ chain without cycles."""
    queue: deque[BaseException] = deque([exc])
    seen: set[int] = set()
    while queue:
        cur = queue.popleft()
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        yield cur
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)


def _is_refusal_os_error(exc: BaseException) -> bool:
    if not isinstance(exc, OSError) or isinstance(
        exc, (FileNotFoundError, PermissionError, IsADirectoryError)
    ):
        return False
    msg = str(exc).lower()
    return (
        getattr(exc, "winerror", None) in (10061, 10060, 10051, 10065)
        or getattr(exc, "errno", None) in (10061, 111, 61, 110, 101, 113)
        or "10061" in msg
        or "connection refused" in msg
        or "actively refused" in msg
        or "could not connect" in msg
        or "network is unreachable" in msg
    )


def classify_service_error(
    exc: BaseException,
    *,
    default_service: str = "Ollama",
) -> ServiceUnavailableError | None:
    """Walk an exception chain (cycle-safe) and classify DB/Ollama connection failures."""
    for cur in _iter_exception_chain(exc):
        if isinstance(cur, ServiceUnavailableError):
            return cur
        if isinstance(cur, psycopg.OperationalError):
            return DatabaseUnavailableError()
        if isinstance(cur, psycopg.InterfaceError):
            msg = str(cur).lower()
            if any(tok in msg for tok in ("connection", "closed", "timeout", "refused", "network")):
                return DatabaseUnavailableError()
        if isinstance(
            cur,
            (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError, ollama.RequestError),
        ):
            return OllamaUnavailableError()

        is_conn_exc = isinstance(
            cur,
            (ConnectionRefusedError, ConnectionError, TimeoutError, urllib.error.URLError),
        )
        if is_conn_exc or _is_refusal_os_error(cur):
            msg = str(cur).lower()
            if default_service == "PostgreSQL" or any(marker in msg for marker in _POSTGRES_ERROR_MARKERS):
                return DatabaseUnavailableError()
            return OllamaUnavailableError()

    return None


def _is_db_connection_error(exc: BaseException) -> bool:
    return isinstance(
        classify_service_error(exc, default_service="PostgreSQL"),
        DatabaseUnavailableError,
    )


def _is_ollama_connection_error(exc: BaseException) -> bool:
    return isinstance(
        classify_service_error(exc, default_service="Ollama"),
        OllamaUnavailableError,
    )


def _format_created_at(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


class MaintiDocVectorStore:
    """PGVector store managing text/table chunks (768-dim) and multimodal images (768-dim + 512-dim CLIP)."""

    def __init__(
        self,
        database_url: str = DATABASE_URL,
        embed_model: str = OLLAMA_EMBED_MODEL,
        ollama_base_url: str = OLLAMA_BASE_URL,
        embed_text_fn: Callable[[str], list[float]] | None = None,
        embed_text_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
        embed_clip_text_fn: Callable[[str], list[float]] | None = None,
        embed_clip_image_fn: Callable[[Path | str], list[float]] | None = None,
        connect_timeout: int = POSTGRES_CONNECT_TIMEOUT,
        text_embed_dim: int = TEXT_EMBED_DIM,
        clip_embed_dim: int = CLIP_EMBED_DIM,
        connect_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.connect_timeout = _validate_positive_int(connect_timeout, "connect_timeout")
        self.text_embed_dim = _validate_positive_int(text_embed_dim, "text_embed_dim")
        self.clip_embed_dim = _validate_positive_int(clip_embed_dim, "clip_embed_dim")
        self.database_url = database_url
        self.embed_model = embed_model
        self.ollama_base_url = ollama_base_url
        self._ollama_embedder: OllamaEmbedding | None = None
        self._embed_text_fn = embed_text_fn
        self._embed_text_batch_fn = embed_text_batch_fn
        self._embed_clip_text_fn = embed_clip_text_fn or embed_text_clip
        self._embed_clip_image_fn = embed_clip_image_fn or embed_image
        self._connect_fn = connect_fn

    def _get_ollama_embedder(self) -> OllamaEmbedding:
        if self._ollama_embedder is None:
            self._ollama_embedder = OllamaEmbedding(
                model_name=self.embed_model,
                base_url=self.ollama_base_url,
            )
        return self._ollama_embedder

    def _embed_text(self, text: str) -> list[float]:
        try:
            if self._embed_text_fn is not None:
                vec = self._embed_text_fn(text)
            else:
                vec = self._get_ollama_embedder().get_text_embedding(text)
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            if _is_ollama_connection_error(exc):
                raise OllamaUnavailableError() from exc
            raise

        if len(vec) != self.text_embed_dim:
            raise ValueError(f"Expected {self.text_embed_dim}-dim text embedding, got {len(vec)}")
        return [float(x) for x in vec]

    def _embed_text_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            if self._embed_text_batch_fn is not None:
                vecs = self._embed_text_batch_fn(texts)
            elif self._embed_text_fn is not None:
                vecs = [self._embed_text_fn(t) for t in texts]
            else:
                vecs = self._get_ollama_embedder().get_text_embedding_batch(texts)
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            if _is_ollama_connection_error(exc):
                raise OllamaUnavailableError() from exc
            raise

        if len(vecs) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} embeddings from batch embedder, got {len(vecs)}"
            )
        for vec in vecs:
            if len(vec) != self.text_embed_dim:
                raise ValueError(f"Expected {self.text_embed_dim}-dim text embedding, got {len(vec)}")
        return [[float(x) for x in vec] for vec in vecs]

    def _embed_clip_text(self, text: str) -> list[float]:
        vec = self._embed_clip_text_fn(text)
        if len(vec) != self.clip_embed_dim:
            raise ValueError(f"Expected {self.clip_embed_dim}-dim CLIP text embedding, got {len(vec)}")
        return [float(x) for x in vec]

    def _embed_clip_image(self, image_path: Path | str) -> list[float]:
        vec = self._embed_clip_image_fn(Path(image_path))
        if len(vec) != self.clip_embed_dim:
            raise ValueError(f"Expected {self.clip_embed_dim}-dim CLIP image embedding, got {len(vec)}")
        return [float(x) for x in vec]

    def _get_connector(self) -> Callable[..., Any]:
        connect_fn = getattr(self, "_connect_fn", None)
        return connect_fn if connect_fn is not None else psycopg.connect

    def _register_vector_if_supported(self, conn: Any) -> None:
        if register_vector is not _REAL_REGISTER_VECTOR or isinstance(conn, psycopg.Connection):
            register_vector(conn)

    def _connect(self) -> psycopg.Connection[Any]:
        try:
            conn = self._get_connector()(
                self.database_url,
                row_factory=dict_row,
                connect_timeout=self.connect_timeout,
            )
            self._register_vector_if_supported(conn)
            return conn
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            if _is_db_connection_error(exc):
                raise DatabaseUnavailableError() from exc
            raise

    @contextmanager
    def _db_session(self) -> Iterator[psycopg.Connection[Any]]:
        try:
            with self._connect() as conn:
                yield conn
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            if _is_db_connection_error(exc):
                raise DatabaseUnavailableError() from exc
            raise

    def init_schema(self) -> None:
        """Create the vector extension, text_chunks and image_items tables, and HNSW indexes."""
        try:
            with self._get_connector()(self.database_url, connect_timeout=self.connect_timeout) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.commit()
                self._register_vector_if_supported(conn)

                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS text_chunks (
                        id BIGSERIAL PRIMARY KEY,
                        doc_name TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        content_type TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL DEFAULT 0,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({self.text_embed_dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS image_items (
                        id BIGSERIAL PRIMARY KEY,
                        doc_name TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        image_filename TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        description TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        text_embedding vector({self.text_embed_dim}) NOT NULL,
                        clip_embedding vector({self.clip_embed_dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_text_chunks_doc_name ON text_chunks (doc_name)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_image_items_doc_name ON image_items (doc_name)")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_text_chunks_embedding_hnsw "
                    "ON text_chunks USING hnsw (embedding vector_cosine_ops)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_image_items_text_embedding_hnsw "
                    "ON image_items USING hnsw (text_embedding vector_cosine_ops)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_image_items_clip_embedding_hnsw "
                    "ON image_items USING hnsw (clip_embedding vector_cosine_ops)"
                )
                conn.commit()
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            if _is_db_connection_error(exc):
                raise DatabaseUnavailableError() from exc
            raise

    def delete_document(self, doc_name: str) -> None:
        """Remove all indexed text/table chunks and images for a given document name."""
        clean_name = _validate_doc_name(doc_name)
        with self._db_session() as conn:
            conn.execute("DELETE FROM text_chunks WHERE doc_name = %s", (clean_name,))
            conn.execute("DELETE FROM image_items WHERE doc_name = %s", (clean_name,))
            conn.commit()

    def delete_artifact(
        self,
        doc_name: str,
        raw_pdfs_dir: Path = RAW_PDFS_DIR,
        extracted_images_dir: Path = EXTRACTED_IMAGES_DIR,
    ) -> dict[str, Any]:
        """Atomically delete DB rows for an artifact, then remove validated local PDF and image files."""
        clean_name = _validate_doc_name(doc_name)

        raw_dir_path = Path(raw_pdfs_dir)
        img_dir_path = Path(extracted_images_dir)
        raw_root = raw_dir_path.resolve()
        img_root = img_dir_path.resolve()

        raw_pdf_candidate = raw_root / clean_name
        if raw_pdf_candidate.is_symlink():
            raise ValueError(f"Refusing to delete symlinked PDF artifact: {clean_name!r}")
        raw_pdf_path = raw_pdf_candidate.resolve()
        if not raw_pdf_path.is_relative_to(raw_root) or raw_pdf_path == raw_root:
            raise ValueError(f"Invalid PDF target path for doc_name: {clean_name!r}")

        doc_img_dir_candidate = img_root / Path(clean_name).stem
        if doc_img_dir_candidate.is_symlink():
            raise ValueError(f"Refusing to delete symlinked image directory: {clean_name!r}")
        doc_img_dir = doc_img_dir_candidate.resolve()
        if not doc_img_dir.is_relative_to(img_root) or doc_img_dir == img_root:
            raise ValueError(f"Invalid image directory target for doc_name: {clean_name!r}")

        def _has_symlink_under_img_root(path_obj: Path) -> bool:
            if path_obj.is_symlink():
                return True
            rel: Path | None = None
            for base in (img_root, img_dir_path):
                if path_obj.is_relative_to(base):
                    rel = path_obj.relative_to(base)
                    break
            if rel is None:
                return False
            cur = img_root
            for part in rel.parts:
                cur = cur / part
                if cur.is_symlink():
                    return True
            return False

        with self._db_session() as conn:
            image_rows = conn.execute(
                "SELECT image_path FROM image_items WHERE doc_name = %s",
                (clean_name,),
            ).fetchall()
            cur_chunks = conn.execute(
                "DELETE FROM text_chunks WHERE doc_name = %s",
                (clean_name,),
            )
            cur_images = conn.execute(
                "DELETE FROM image_items WHERE doc_name = %s",
                (clean_name,),
            )
            deleted_chunks = max(0, int(cur_chunks.rowcount or 0))
            deleted_image_rows = max(0, int(cur_images.rowcount or 0))
            conn.commit()

        deleted_raw_pdf = False
        if (
            not raw_pdf_candidate.is_symlink()
            and raw_pdf_path.is_file()
            and raw_pdf_path.is_relative_to(raw_root)
            and raw_pdf_path != raw_root
        ):
            raw_pdf_path.unlink()
            deleted_raw_pdf = True

        seen_unlinked: set[Path] = set()
        deleted_image_files = 0
        for row in image_rows:
            raw_img_path = row.get("image_path") if isinstance(row, dict) else row[0]
            if not raw_img_path:
                continue
            p = Path(str(raw_img_path))
            if p.is_absolute():
                if _has_symlink_under_img_root(p):
                    continue
                candidate = p.resolve()
            else:
                rel_proj = PROJECT_ROOT / p
                if _has_symlink_under_img_root(rel_proj):
                    continue
                candidate = rel_proj.resolve()
                if not candidate.is_file():
                    alt_raw = img_root / p
                    if _has_symlink_under_img_root(alt_raw):
                        continue
                    alt = alt_raw.resolve()
                    if alt.is_relative_to(img_root) and alt != img_root and alt.is_file():
                        candidate = alt

            if (
                candidate not in seen_unlinked
                and not candidate.is_symlink()
                and candidate.is_relative_to(img_root)
                and candidate != img_root
                and candidate.is_file()
            ):
                candidate.unlink()
                seen_unlinked.add(candidate)
                deleted_image_files += 1

        if (
            not doc_img_dir_candidate.is_symlink()
            and doc_img_dir.is_dir()
            and doc_img_dir.is_relative_to(img_root)
            and doc_img_dir != img_root
        ):
            for child in list(doc_img_dir.iterdir()):
                if child.is_symlink():
                    continue
                resolved_child = child.resolve()
                if (
                    resolved_child not in seen_unlinked
                    and not resolved_child.is_symlink()
                    and resolved_child.is_relative_to(img_root)
                    and resolved_child != img_root
                    and resolved_child.is_file()
                ):
                    resolved_child.unlink()
                    seen_unlinked.add(resolved_child)
                    deleted_image_files += 1
            if not any(doc_img_dir.iterdir()):
                doc_img_dir.rmdir()

        return {
            "doc_name": clean_name,
            "deleted": bool(
                deleted_chunks
                or deleted_image_rows
                or deleted_raw_pdf
                or deleted_image_files
            ),
            "deleted_chunks": deleted_chunks,
            "deleted_image_rows": deleted_image_rows,
            "deleted_raw_pdf": deleted_raw_pdf,
            "deleted_image_files": deleted_image_files,
        }

    def ingest_pdf(
        self,
        pdf_path: Path | str,
        output_images_dir: Path | str | None = None,
        replace_existing: bool = True,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Parse a PDF, generate text/CLIP embeddings, and store all items in PGVector."""

        def _emit(phase: str, done: int, total: int) -> None:
            if progress_callback is not None:
                progress_callback(phase, done, total)

        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        _validate_doc_name(path.name)
        if path.stat().st_size > MAX_PDF_UPLOAD_BYTES:
            raise ValueError(
                f"PDF file exceeds maximum allowed size of {MAX_PDF_UPLOAD_BYTES} bytes: {path.name}"
            )
        with path.open("rb") as f:
            header = f.read(1024)
        if b"%PDF" not in header:
            raise ValueError(f"Invalid PDF file header: {path.name}")

        self.init_schema()

        resolved_images_dir = (
            EXTRACTED_IMAGES_DIR
            if output_images_dir is None
            else Path(output_images_dir)
        )
        chunks, extracted_images = parse_pdf(
            path,
            output_images_dir=resolved_images_dir,
            progress_callback=progress_callback,
        )

        processed_images: list[ProcessedImage] = process_images(
            extracted_images,
            embed_clip_image_fn=self._embed_clip_image,
            progress_callback=progress_callback,
        )

        total_embed = len(chunks) + len(processed_images)
        _emit("embedding", 0, total_embed)
        embed_done = 0

        chunk_embeddings: list[list[float]] = []
        chunk_texts = [chunk.content for chunk in chunks]
        for start in range(0, len(chunk_texts), _EMBED_BATCH_SIZE):
            batch = chunk_texts[start : start + _EMBED_BATCH_SIZE]
            chunk_embeddings.extend(self._embed_text_batch(batch))
            embed_done += len(batch)
            _emit("embedding", embed_done, total_embed)

        image_text_embeddings: list[list[float]] = []
        image_texts = [img.description for img in processed_images]
        for start in range(0, len(image_texts), _EMBED_BATCH_SIZE):
            batch = image_texts[start : start + _EMBED_BATCH_SIZE]
            image_text_embeddings.extend(self._embed_text_batch(batch))
            embed_done += len(batch)
            _emit("embedding", embed_done, total_embed)

        total_store = len(chunks) + len(processed_images)
        _emit("storing", 0, total_store)
        stored_done = 0

        with self._db_session() as conn:
            if replace_existing:
                conn.execute("DELETE FROM text_chunks WHERE doc_name = %s", (path.name,))
                conn.execute("DELETE FROM image_items WHERE doc_name = %s", (path.name,))

            with conn.cursor() as cur:
                for chunk, emb in zip(chunks, chunk_embeddings, strict=True):
                    cur.execute(
                        """
                        INSERT INTO text_chunks (
                            doc_name, page_number, content_type, chunk_index, content, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk.doc_name,
                            chunk.page_number,
                            chunk.content_type,
                            chunk.chunk_index,
                            chunk.content,
                            Jsonb(chunk.metadata),
                            emb,
                        ),
                    )
                    stored_done += 1
                    if stored_done < total_store:
                        _emit("storing", stored_done, total_store)

                for img, text_emb in zip(processed_images, image_text_embeddings, strict=True):
                    cur.execute(
                        """
                        INSERT INTO image_items (
                            doc_name, page_number, image_filename, image_path, description,
                            metadata, text_embedding, clip_embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            img.doc_name,
                            img.page_number,
                            img.image_filename,
                            str(img.image_path),
                            img.description,
                            Jsonb(img.metadata),
                            text_emb,
                            [float(x) for x in img.clip_embedding],
                        ),
                    )
                    stored_done += 1
                    if stored_done < total_store:
                        _emit("storing", stored_done, total_store)

            conn.commit()

        _emit("storing", total_store, total_store)

        text_count = sum(1 for c in chunks if c.content_type == "text")
        table_count = sum(1 for c in chunks if c.content_type == "table")
        return {
            "doc_name": path.name,
            "text_chunks": text_count,
            "table_chunks": table_count,
            "total_chunks": len(chunks),
            "images": len(processed_images),
            "image_paths": [str(img.image_path) for img in processed_images],
        }

    def search_text_and_tables(
        self,
        query: str,
        top_k: int = 5,
        doc_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic vector search across indexed plain-text and markdown-table chunks."""
        top_k = _validate_positive_int(top_k, "top_k", max_value=_MAX_TOP_K)
        query_vec = self._embed_text(query)
        where_clause = "WHERE doc_name = %s" if doc_name else ""
        params: list[Any] = [query_vec]
        if doc_name:
            params.append(doc_name)
        params.extend([query_vec, top_k])

        sql = f"""
            SELECT
                id,
                doc_name,
                page_number,
                content_type,
                chunk_index,
                content,
                metadata,
                1 - (embedding <=> %s::vector) AS score
            FROM text_chunks
            {where_clause}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._db_session() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "doc_name": str(r["doc_name"]),
                "page_number": int(r["page_number"]),
                "content_type": str(r["content_type"]),
                "chunk_index": int(r["chunk_index"]),
                "content": str(r["content"]),
                "metadata": dict(r["metadata"] or {}),
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def search_images_by_text(
        self,
        query: str,
        top_k: int = 3,
        doc_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid search over image descriptions (768-dim) and CLIP text-to-image (512-dim)."""
        top_k = _validate_positive_int(top_k, "top_k", max_value=_MAX_TOP_K)
        text_vec = self._embed_text(query)
        clip_vec = self._embed_clip_text(query)
        where_clause = "WHERE doc_name = %s" if doc_name else ""
        params: list[Any] = [text_vec, clip_vec, text_vec, clip_vec]
        if doc_name:
            params.append(doc_name)
        params.extend([text_vec, clip_vec, top_k])

        sql = f"""
            SELECT
                id,
                doc_name,
                page_number,
                image_filename,
                image_path,
                description,
                metadata,
                (1 - (text_embedding <=> %s::vector)) AS text_score,
                (1 - (clip_embedding <=> %s::vector)) AS clip_score,
                0.5 * (1 - (text_embedding <=> %s::vector))
                + 0.5 * (1 - (clip_embedding <=> %s::vector)) AS score
            FROM image_items
            {where_clause}
            ORDER BY (
                0.5 * (1 - (text_embedding <=> %s::vector))
                + 0.5 * (1 - (clip_embedding <=> %s::vector))
            ) DESC
            LIMIT %s
        """
        with self._db_session() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "doc_name": str(r["doc_name"]),
                "page_number": int(r["page_number"]),
                "image_filename": str(r["image_filename"]),
                "image_path": str(r["image_path"]),
                "description": str(r["description"]),
                "metadata": dict(r["metadata"] or {}),
                "text_score": float(r["text_score"]),
                "clip_score": float(r["clip_score"]),
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def search_images_by_photo(
        self,
        image_path: Path | str,
        top_k: int = 3,
        doc_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Image-to-image CLIP cosine similarity search against indexed PDF figures."""
        top_k = _validate_positive_int(top_k, "top_k", max_value=_MAX_TOP_K)
        clip_vec = self._embed_clip_image(image_path)
        where_clause = "WHERE doc_name = %s" if doc_name else ""
        params: list[Any] = [clip_vec]
        if doc_name:
            params.append(doc_name)
        params.extend([clip_vec, top_k])

        sql = f"""
            SELECT
                id,
                doc_name,
                page_number,
                image_filename,
                image_path,
                description,
                metadata,
                1 - (clip_embedding <=> %s::vector) AS score
            FROM image_items
            {where_clause}
            ORDER BY clip_embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._db_session() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "doc_name": str(r["doc_name"]),
                "page_number": int(r["page_number"]),
                "image_filename": str(r["image_filename"]),
                "image_path": str(r["image_path"]),
                "description": str(r["description"]),
                "metadata": dict(r["metadata"] or {}),
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """List all indexed documents with text, table, image counts, and creation timestamp."""
        sql = """
            WITH chunk_stats AS (
                SELECT
                    doc_name,
                    COUNT(*) FILTER (WHERE content_type = 'text') AS text_chunks,
                    COUNT(*) FILTER (WHERE content_type = 'table') AS table_chunks,
                    COUNT(*) AS total_chunks,
                    MAX(created_at) AS last_created_at
                FROM text_chunks
                GROUP BY doc_name
            ),
            image_stats AS (
                SELECT
                    doc_name,
                    COUNT(*) AS image_count,
                    MAX(created_at) AS last_created_at
                FROM image_items
                GROUP BY doc_name
            )
            SELECT
                COALESCE(c.doc_name, i.doc_name) AS doc_name,
                COALESCE(c.text_chunks, 0) AS text_chunks,
                COALESCE(c.table_chunks, 0) AS table_chunks,
                COALESCE(c.total_chunks, 0) AS total_chunks,
                COALESCE(i.image_count, 0) AS image_count,
                CASE
                    WHEN c.last_created_at IS NULL THEN i.last_created_at
                    WHEN i.last_created_at IS NULL THEN c.last_created_at
                    ELSE GREATEST(c.last_created_at, i.last_created_at)
                END AS created_at
            FROM chunk_stats c
            FULL OUTER JOIN image_stats i ON c.doc_name = i.doc_name
            ORDER BY doc_name ASC
        """
        with self._db_session() as conn:
            rows = conn.execute(sql).fetchall()

        return [
            {
                "doc_name": str(r["doc_name"]),
                "text_chunks": int(r["text_chunks"]),
                "table_chunks": int(r["table_chunks"]),
                "total_chunks": int(r["total_chunks"]),
                "image_count": int(r["image_count"]),
                "created_at": _format_created_at(r.get("created_at")),
            }
            for r in rows
        ]

    def get_artifact_stats(self) -> dict[str, int]:
        """Return aggregate counts across all indexed artifacts."""
        docs = self.list_indexed_documents()
        return {
            "total_artifacts": len(docs),
            "total_text_chunks": sum(int(d.get("text_chunks", 0)) for d in docs),
            "total_table_chunks": sum(int(d.get("table_chunks", 0)) for d in docs),
            "total_images": sum(int(d.get("image_count", 0)) for d in docs),
        }
