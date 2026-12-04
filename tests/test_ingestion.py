"""Unit and integration tests for MaintiDoc multimodal ingestion and PGVector store."""

from __future__ import annotations

import io
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import ollama
import psycopg
import pymupdf
import pytest
from PIL import Image, ImageDraw

from src.config import (
    CLIP_EMBED_DIM,
    DATABASE_URL,
    EXTRACTED_IMAGES_DIR,
    OLLAMA_BASE_URL,
    RAW_PDFS_DIR,
    TEXT_EMBED_DIM,
)
from src.ingestion import (
    DatabaseUnavailableError,
    ExtractedImage,
    MaintiDocVectorStore,
    OllamaUnavailableError,
    ParsedChunk,
    ProcessedImage,
    ServiceUnavailableError,
    classify_service_error,
    describe_image,
    embed_image,
    embed_text_clip,
    parse_pdf,
    process_images,
)

SAMPLE_PDF = RAW_PDFS_DIR / "Attention_is_all_you_need.pdf"


def _postgres_available() -> bool:
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


def _ollama_available() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def test_parse_pdf_separates_text_tables_and_images(tmp_path: Path) -> None:
    """Verify PDF parsing separates plain text, markdown tables, and PNG images."""
    assert SAMPLE_PDF.is_file(), f"Missing sample PDF at {SAMPLE_PDF}"
    chunks, images = parse_pdf(SAMPLE_PDF, output_images_dir=tmp_path)

    text_chunks = [c for c in chunks if c.content_type == "text"]
    table_chunks = [c for c in chunks if c.content_type == "table"]

    assert len(text_chunks) > 10
    assert all(isinstance(c, ParsedChunk) for c in chunks)
    assert all(c.doc_name == SAMPLE_PDF.name for c in chunks)
    assert all(c.page_number >= 1 for c in chunks)

    assert len(table_chunks) >= 1
    assert all("| ---" in t.content for t in table_chunks)

    assert len(images) >= 1
    assert all(isinstance(img, ExtractedImage) for img in images)
    for img in images:
        assert img.image_path.is_file()
        assert img.image_path.parent == tmp_path / SAMPLE_PDF.stem
        assert img.image_filename.startswith(f"page_{img.page_number}_img_")
        assert img.image_filename.endswith(".png")


def test_clip_embeddings_and_process_images(tmp_path: Path) -> None:
    """Verify 512-dim L2-normalized CLIP image/text embeddings and contextual descriptions."""
    img_path = tmp_path / "page_1_img_1.png"
    canvas = Image.new("RGB", (128, 128), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([20, 20, 108, 108], outline=(0, 0, 0), width=4)
    canvas.save(img_path, format="PNG")

    extracted = ExtractedImage(
        doc_name="sample.pdf",
        page_number=1,
        image_index=1,
        image_filename="page_1_img_1.png",
        image_path=img_path,
        width=128,
        height=128,
        surrounding_text="Multi-Head Attention consists of several attention layers running in parallel.",
        caption="Figure 2: Multi-Head Attention.",
    )

    desc = describe_image(extracted)
    assert "sample.pdf" in desc
    assert "Figure 2" in desc
    assert "Multi-Head Attention" in desc

    processed = process_images([extracted])
    assert len(processed) == 1
    item = processed[0]
    assert isinstance(item, ProcessedImage)
    assert len(item.clip_embedding) == CLIP_EMBED_DIM
    img_norm = math.sqrt(sum(v * v for v in item.clip_embedding))
    assert img_norm == pytest.approx(1.0, abs=1e-4)

    text_vec = embed_text_clip("transformer multi-head attention architecture diagram")
    assert len(text_vec) == CLIP_EMBED_DIM
    txt_norm = math.sqrt(sum(v * v for v in text_vec))
    assert txt_norm == pytest.approx(1.0, abs=1e-4)

    # Same image embedded twice produces identical vector
    assert embed_image(img_path) == pytest.approx(item.clip_embedding, abs=1e-5)


@pytest.mark.skipif(
    not (_postgres_available() and _ollama_available()),
    reason="Requires live Docker PGVector and Ollama service",
)
def test_real_pgvector_ingestion_and_multimodal_search() -> None:
    """End-to-end ingestion of Attention_is_all_you_need.pdf into PGVector and retrieval checks."""
    assert SAMPLE_PDF.is_file(), f"Missing sample PDF at {SAMPLE_PDF}"
    store = MaintiDocVectorStore()
    store.init_schema()

    stats = store.ingest_pdf(SAMPLE_PDF, output_images_dir=EXTRACTED_IMAGES_DIR, replace_existing=True)
    assert stats["doc_name"] == SAMPLE_PDF.name
    assert stats["text_chunks"] > 10
    assert stats["table_chunks"] >= 1
    assert stats["images"] >= 1

    docs = store.list_indexed_documents()
    matching = [d for d in docs if d["doc_name"] == SAMPLE_PDF.name]
    assert len(matching) == 1
    assert matching[0]["text_chunks"] == stats["text_chunks"]
    assert matching[0]["table_chunks"] == stats["table_chunks"]
    assert matching[0]["image_count"] == stats["images"]

    text_results = store.search_text_and_tables("Scaled Dot-Product Attention", top_k=5)
    assert len(text_results) > 0
    assert all(r["doc_name"] == SAMPLE_PDF.name for r in text_results)
    assert any("attention" in r["content"].lower() for r in text_results)

    img_text_results = store.search_images_by_text("Transformer model architecture diagram", top_k=3)
    assert len(img_text_results) > 0
    first_img_path = Path(img_text_results[0]["image_path"])
    assert first_img_path.is_file()

    # Photo-to-image search using an extracted figure should retrieve itself as top-1
    photo_results = store.search_images_by_photo(first_img_path, top_k=3)
    assert len(photo_results) > 0
    assert Path(photo_results[0]["image_path"]).name == first_img_path.name
    assert photo_results[0]["score"] == pytest.approx(1.0, abs=1e-3)


class _FakeCursor:
    """In-memory psycopg cursor double for offline MaintiDocVectorStore unit tests."""

    def __init__(
        self,
        *,
        rows: list[dict[str, Any]] | None = None,
        rowcount: int = 0,
        parent: "_FakeConnection | None" = None,
    ) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount
        self._parent = parent

    def execute(self, sql: str, params: Any = None) -> "_FakeCursor":
        if self._parent is not None:
            res = self._parent.execute(sql, params)
            self._rows = res._rows
            self.rowcount = res.rowcount
        return self

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


class _FakeConnection:
    """In-memory psycopg connection double tracking commits, rollbacks, and SQL calls."""

    def __init__(
        self,
        handler: Callable[[str, Any], _FakeCursor | None] | None = None,
    ) -> None:
        self._handler = handler
        self.executed: list[tuple[str, Any]] = []
        self.commits: int = 0
        self.rollbacks: int = 0
        self.closed: bool = False
        self._committed_since_exec: bool = True

    def execute(self, sql: str, params: Any = None) -> _FakeCursor:
        self.executed.append((sql, params))
        self._committed_since_exec = False
        if self._handler is not None:
            cur = self._handler(sql, params)
            if cur is not None:
                return cur
        return _FakeCursor(parent=self)

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(parent=self)

    def commit(self) -> None:
        self.commits += 1
        self._committed_since_exec = True

    def rollback(self) -> None:
        self.rollbacks += 1

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None and not self._committed_since_exec:
            self.rollback()
        self.closed = True


def _build_test_pdf(
    dest: Path,
    *,
    num_pages: int = 2,
    num_images_per_page: int = 1,
) -> Path:
    """Create a real multi-page synthetic PDF with text and embedded 64x64 PNGs."""
    doc = pymupdf.open()
    for page_idx in range(1, num_pages + 1):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_idx}: Turbine oil pressure check and maintenance inspection procedure.",
        )
        for img_idx in range(num_images_per_page):
            canvas = Image.new("RGB", (64, 64), color=(20 * page_idx, 80 + 30 * img_idx, 160))
            buf = io.BytesIO()
            canvas.save(buf, format="PNG")
            rect = pymupdf.Rect(72, 120 + img_idx * 80, 136, 184 + img_idx * 80)
            page.insert_image(rect, stream=buf.getvalue())
    doc.save(str(dest))
    doc.close()
    return dest


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        ".",
        "..",
        "../secret.pdf",
        "sub/doc.pdf",
        "sub\\doc.pdf",
        "C:doc.pdf",
        "bad\x00.pdf",
        ".pdf",
    ],
)
def test_delete_artifact_rejects_invalid_doc_names(
    tmp_path: Path,
    bad_name: str,
) -> None:
    def _fail_connect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("DB must not be called for invalid doc_name")

    store = MaintiDocVectorStore(connect_fn=_fail_connect)
    with pytest.raises(ValueError):
        store.delete_artifact(
            bad_name,
            raw_pdfs_dir=tmp_path / "raw",
            extracted_images_dir=tmp_path / "imgs",
        )


def test_delete_artifact_transactional_db_and_validated_disk_cleanup(tmp_path: Path) -> None:
    raw_pdfs_dir = tmp_path / "raw_pdfs"
    extracted_images_dir = tmp_path / "extracted_images"
    raw_pdfs_dir.mkdir(parents=True)
    (extracted_images_dir / "manual").mkdir(parents=True)
    (extracted_images_dir / "other").mkdir(parents=True)

    target_pdf = raw_pdfs_dir / "manual.pdf"
    target_pdf.write_bytes(b"%PDF-1.4 target")
    img_1 = extracted_images_dir / "manual" / "page_1_img_1.png"
    img_1.write_bytes(b"png-1")
    orphan_img = extracted_images_dir / "manual" / "orphan.png"
    orphan_img.write_bytes(b"png-orphan")

    outside_png = tmp_path / "outside.png"
    outside_png.write_bytes(b"do-not-delete")

    other_pdf = raw_pdfs_dir / "other.pdf"
    other_pdf.write_bytes(b"%PDF-1.4 other")
    other_img = extracted_images_dir / "other" / "page_1_img_1.png"
    other_img.write_bytes(b"png-other")

    def _handler(sql: str, params: Any) -> _FakeCursor:
        normalized = " ".join(sql.split()).lower()
        if normalized.startswith("select image_path from image_items"):
            return _FakeCursor(rows=[{"image_path": str(img_1)}, {"image_path": str(outside_png)}])
        if normalized.startswith("delete from text_chunks"):
            return _FakeCursor(rowcount=4)
        if normalized.startswith("delete from image_items"):
            return _FakeCursor(rowcount=1)
        return _FakeCursor()

    fake_conn = _FakeConnection(_handler)
    store = MaintiDocVectorStore(connect_fn=lambda *a, **kw: fake_conn)
    res = store.delete_artifact(
        "manual.pdf",
        raw_pdfs_dir=raw_pdfs_dir,
        extracted_images_dir=extracted_images_dir,
    )

    assert res == {
        "doc_name": "manual.pdf",
        "deleted": True,
        "deleted_chunks": 4,
        "deleted_image_rows": 1,
        "deleted_raw_pdf": True,
        "deleted_image_files": 2,
    }
    assert fake_conn.commits == 1
    assert not target_pdf.exists()
    assert not (extracted_images_dir / "manual").exists()
    assert outside_png.is_file()
    assert other_pdf.is_file()
    assert other_img.is_file()

    # Failure rollback case: DB fails after text_chunks delete -> rollback, zero disk deletions
    target_pdf.write_bytes(b"%PDF-1.4 target")
    (extracted_images_dir / "manual").mkdir(parents=True)
    img_1.write_bytes(b"png-1")

    def _failing_handler(sql: str, params: Any) -> _FakeCursor:
        normalized = " ".join(sql.split()).lower()
        if normalized.startswith("select image_path from image_items"):
            return _FakeCursor(rows=[{"image_path": str(img_1)}])
        if normalized.startswith("delete from text_chunks"):
            return _FakeCursor(rowcount=4)
        if normalized.startswith("delete from image_items"):
            raise psycopg.OperationalError("connection lost")
        return _FakeCursor()

    failing_conn = _FakeConnection(_failing_handler)
    failing_store = MaintiDocVectorStore(connect_fn=lambda *a, **kw: failing_conn)
    with pytest.raises(DatabaseUnavailableError):
        failing_store.delete_artifact(
            "manual.pdf",
            raw_pdfs_dir=raw_pdfs_dir,
            extracted_images_dir=extracted_images_dir,
        )

    assert failing_conn.commits == 0
    assert failing_conn.rollbacks == 1
    assert target_pdf.is_file()
    assert img_1.is_file()


def test_delete_artifact_refuses_traversal_escape_outside_roots(tmp_path: Path) -> None:
    raw_pdfs_dir = tmp_path / "raw_pdfs"
    extracted_images_dir = tmp_path / "extracted_images"
    raw_pdfs_dir.mkdir(parents=True)
    (extracted_images_dir / "manual").mkdir(parents=True)

    outside_png = tmp_path / "outside.png"
    outside_png.write_bytes(b"outside-secret")
    in_bounds_img = extracted_images_dir / "manual" / "page_1_img_1.png"
    in_bounds_img.write_bytes(b"in-bounds")

    def _handler(sql: str, params: Any) -> _FakeCursor:
        normalized = " ".join(sql.split()).lower()
        if normalized.startswith("select image_path from image_items"):
            return _FakeCursor(
                rows=[
                    {"image_path": "../../outside.png"},
                    {"image_path": "../outside.png"},
                    {"image_path": str(in_bounds_img)},
                ]
            )
        if normalized.startswith("delete from text_chunks"):
            return _FakeCursor(rowcount=1)
        if normalized.startswith("delete from image_items"):
            return _FakeCursor(rowcount=3)
        return _FakeCursor()

    fake_conn = _FakeConnection(_handler)
    store = MaintiDocVectorStore(connect_fn=lambda *a, **kw: fake_conn)
    res = store.delete_artifact(
        "manual.pdf",
        raw_pdfs_dir=raw_pdfs_dir,
        extracted_images_dir=extracted_images_dir,
    )

    assert outside_png.is_file()
    assert res["deleted"] is True
    assert res["deleted_image_files"] == 1
    assert not in_bounds_img.exists()


def test_list_indexed_documents_formats_created_at_and_get_artifact_stats() -> None:
    sample_rows = [
        {
            "doc_name": "a.pdf",
            "text_chunks": 5,
            "table_chunks": 2,
            "total_chunks": 7,
            "image_count": 3,
            "created_at": datetime(2026, 11, 20, 12, 30, 0, tzinfo=timezone.utc),
        },
        {
            "doc_name": "b.pdf",
            "text_chunks": 4,
            "table_chunks": 1,
            "total_chunks": 5,
            "image_count": 0,
            "created_at": None,
        },
    ]

    fake_conn = _FakeConnection(lambda sql, params: _FakeCursor(rows=sample_rows))
    store = MaintiDocVectorStore(connect_fn=lambda *a, **kw: fake_conn)

    docs = store.list_indexed_documents()
    stats = store.get_artifact_stats()

    assert len(docs) == 2
    assert docs[0]["created_at"] == "2026-11-20T12:30:00+00:00"
    assert docs[1]["created_at"] is None
    assert stats == {
        "total_artifacts": 2,
        "total_text_chunks": 9,
        "total_table_chunks": 3,
        "total_images": 3,
    }


def test_ingest_pdf_emits_progress_phases_and_cleans_stale_images(tmp_path: Path) -> None:
    pdf_path = _build_test_pdf(tmp_path / "turbine.pdf", num_pages=2, num_images_per_page=1)
    imgs_dir = tmp_path / "imgs"
    doc_img_dir = imgs_dir / "turbine"
    doc_img_dir.mkdir(parents=True)

    stale_1 = doc_img_dir / "page_99_img_1.png"
    stale_2 = doc_img_dir / "page_1_img_9.png"
    stale_1.write_bytes(b"stale-99")
    stale_2.write_bytes(b"stale-9")

    fake_conn = _FakeConnection()
    store = MaintiDocVectorStore(
        embed_text_batch_fn=lambda texts: [[0.1] * TEXT_EMBED_DIM for _ in texts],
        embed_clip_image_fn=lambda _path: [0.2] * CLIP_EMBED_DIM,
        connect_fn=lambda *a, **kw: fake_conn,
    )

    events: list[tuple[str, int, int]] = []
    result = store.ingest_pdf(
        pdf_path,
        output_images_dir=imgs_dir,
        replace_existing=True,
        progress_callback=lambda phase, done, total: events.append((phase, done, total)),
    )

    assert result["doc_name"] == "turbine.pdf"
    assert result["images"] == 2
    assert result["total_chunks"] >= 2
    assert fake_conn.commits >= 1

    phases_seen: list[str] = []
    for phase, _, _ in events:
        if not phases_seen or phases_seen[-1] != phase:
            phases_seen.append(phase)
    assert phases_seen == ["parsing", "images", "embedding", "storing"]

    for phase in ("parsing", "images", "embedding", "storing"):
        phase_events = [e for e in events if e[0] == phase]
        assert phase_events[0][1] == 0
        assert phase_events[-1][1] == phase_events[-1][2]

    assert events[-1][0] == "storing"
    assert events[-1][1] == events[-1][2] > 0

    assert not stale_1.exists()
    assert not stale_2.exists()
    remaining_names = sorted(p.name for p in doc_img_dir.glob("*.png"))
    assert remaining_names == ["page_1_img_1.png", "page_2_img_1.png"]

    # Corrupt PDF bytes must not delete previously extracted images before fitz.open succeeds
    corrupt_pdf = tmp_path / "turbine.pdf"
    corrupt_pdf.write_bytes(b"not-a-valid-pdf")
    with pytest.raises(Exception):
        parse_pdf(corrupt_pdf, output_images_dir=imgs_dir)
    assert (doc_img_dir / "page_1_img_1.png").is_file()
    assert (doc_img_dir / "page_2_img_1.png").is_file()


def test_service_unavailable_error_classification_and_connect_timeout() -> None:
    captured_kwargs: dict[str, Any] = {}

    def _spy_connect(dsn: str, **kwargs: Any) -> _FakeConnection:
        captured_kwargs.update(kwargs)
        return _FakeConnection(lambda sql, params: _FakeCursor(rows=[]))

    spy_store = MaintiDocVectorStore(connect_timeout=7, connect_fn=_spy_connect)
    assert spy_store.list_indexed_documents() == []
    assert captured_kwargs["connect_timeout"] == 7
    assert captured_kwargs["row_factory"] is not None

    for bad_timeout in (0, -1, True):
        with pytest.raises(ValueError):
            MaintiDocVectorStore(connect_timeout=bad_timeout)  # type: ignore[arg-type]

    # DatabaseUnavailableError on connect refusal
    def _refuse_db(*args: Any, **kwargs: Any) -> Any:
        raise psycopg.OperationalError("connection refused on port 5433")

    db_down_store = MaintiDocVectorStore(connect_fn=_refuse_db)
    for fn in (db_down_store.list_indexed_documents, db_down_store.init_schema):
        with pytest.raises(DatabaseUnavailableError) as db_exc:
            fn()
        assert isinstance(db_exc.value, ServiceUnavailableError)
        assert db_exc.value.service == "PostgreSQL"
        assert "postgresql://" not in db_exc.value.user_message

    # OllamaUnavailableError on embedding refusal
    for exc_factory in (
        lambda: httpx.ConnectError("[WinError 10061] connection refused"),
        lambda: ollama.RequestError("refused"),
    ):
        def _fail_embed(_text: str, _mk: Callable[[], BaseException] = exc_factory) -> list[float]:
            raise _mk()

        ollama_down_store = MaintiDocVectorStore(
            embed_text_fn=_fail_embed,
            connect_fn=lambda *a, **kw: _FakeConnection(),
        )
        with pytest.raises(OllamaUnavailableError) as ollama_exc:
            ollama_down_store.search_text_and_tables("pump")
        assert isinstance(ollama_exc.value, ServiceUnavailableError)
        assert ollama_exc.value.service == "Ollama"

    # classify_service_error edge cases
    try:
        try:
            raise ConnectionRefusedError("[WinError 10061] connection refused")
        except ConnectionRefusedError as inner:
            raise RuntimeError("outer wrapper") from inner
    except RuntimeError as wrapped:
        assert isinstance(classify_service_error(wrapped, default_service="Ollama"), OllamaUnavailableError)
        assert isinstance(classify_service_error(wrapped, default_service="PostgreSQL"), DatabaseUnavailableError)

    try:
        raise ConnectionRefusedError("postgres 5433 refused")
    except ConnectionRefusedError as pg_hint:
        assert isinstance(classify_service_error(pg_hint, default_service="Ollama"), DatabaseUnavailableError)

    # Cyclic __cause__ / __context__ must terminate without RecursionError
    cyc_a = RuntimeError("cycle a")
    cyc_b = RuntimeError("cycle b")
    cyc_a.__cause__ = cyc_b
    cyc_b.__cause__ = cyc_a
    assert classify_service_error(cyc_a) is None

    # Local filesystem errors must NOT be misclassified
    assert classify_service_error(FileNotFoundError("missing.pdf")) is None
    assert classify_service_error(PermissionError("access denied")) is None

    # psycopg.InterfaceError only classifies connection-related errors
    assert isinstance(
        classify_service_error(psycopg.InterfaceError("connection is closed")),
        DatabaseUnavailableError,
    )
    assert classify_service_error(psycopg.InterfaceError("bad parameter")) is None
