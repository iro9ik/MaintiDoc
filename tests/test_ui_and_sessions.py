"""Offline unit, M1 hardening regression, and AppTest integration tests for MaintiDoc."""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import shutil
import sys
import threading
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Generator
from unittest.mock import MagicMock

import pytest
import streamlit as st
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_PATH = PROJECT_ROOT / "src" / "app.py"

EMOJI_RE = re.compile(r"[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f]")
LEGACY_FORM_MARKERS = (
    "maintidoc_qa_form",
    "Question technique",
    "Photo ou schema",
    "Photo ou sch\u00e9ma",
    "Rechercher une r\u00e9ponse",
    "Rechercher une reponse",
)


def _find_emojis(text: str) -> list[str]:
    return EMOJI_RE.findall(text or "")


def _build_minimal_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, size[0] - 8, size[1] - 8], outline=(124, 106, 242), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_minimal_png(dest: Path, size: tuple[int, int] = (64, 64)) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_build_minimal_png_bytes(size=size))
    return dest


def _build_minimal_pdf(
    dest: Path,
    *,
    text: str = "Pump X200 maintenance procedure. Max pressure 12 bar.",
    num_images: int = 1,
) -> Path:
    import pymupdf

    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    pages = max(1, num_images)
    for idx in range(pages):
        page = doc.new_page(width=595, height=842)
        if idx == 0:
            page.insert_text((50, 72), text, fontsize=11)
        else:
            page.insert_text((50, 72), f"Diagram page {idx + 1}.", fontsize=11)
        if idx < num_images:
            page.insert_image(pymupdf.Rect(50, 160, 170, 280), stream=_build_minimal_png_bytes((96, 96)))
    doc.save(str(dest))
    doc.close()
    return dest


class _DummyBlock:
    """Context manager stub for Streamlit columns/expanders/containers/placeholders."""

    def __init__(self, recorder: "_StRecorder") -> None:
        self._rec = recorder

    def __enter__(self) -> "_DummyBlock":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rec, name)

    def empty(self) -> None:
        self._rec.calls.append(("placeholder_empty", {}))


class _StRecorder:
    """Minimal Streamlit API recorder for offline unit testing of ui_components."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.session_state: dict[str, Any] = {}

    def _record(self, kind: str, **kwargs: Any) -> None:
        self.calls.append((kind, kwargs))

    def markdown(self, body: Any, unsafe_allow_html: bool = False, **kwargs: Any) -> None:
        self._record("markdown", body=str(body), unsafe_allow_html=unsafe_allow_html, **kwargs)

    def html(self, body: Any, **kwargs: Any) -> None:
        self._record("html", body=str(body), **kwargs)

    def text(self, body: Any, **kwargs: Any) -> None:
        self._record("text", body=str(body), **kwargs)

    def code(self, body: Any, **kwargs: Any) -> None:
        self._record("code", body=str(body), **kwargs)

    def write(self, *args: Any, **kwargs: Any) -> None:
        self._record("write", body=" ".join(str(a) for a in args), **kwargs)

    def caption(self, body: Any, **kwargs: Any) -> None:
        self._record("caption", body=str(body), **kwargs)

    def title(self, body: Any, **kwargs: Any) -> None:
        self._record("title", body=str(body), **kwargs)

    def header(self, body: Any, **kwargs: Any) -> None:
        self._record("header", body=str(body), **kwargs)

    def subheader(self, body: Any, **kwargs: Any) -> None:
        self._record("subheader", body=str(body), **kwargs)

    def info(self, body: Any, **kwargs: Any) -> None:
        self._record("info", body=str(body), **kwargs)

    def warning(self, body: Any, **kwargs: Any) -> None:
        self._record("warning", body=str(body), **kwargs)

    def error(self, body: Any, **kwargs: Any) -> None:
        self._record("error", body=str(body), **kwargs)

    def success(self, body: Any, **kwargs: Any) -> None:
        self._record("success", body=str(body), **kwargs)

    def metric(self, label: Any, value: Any, **kwargs: Any) -> None:
        self._record("metric", label=str(label), value=value, **kwargs)

    def button(self, label: Any, **kwargs: Any) -> bool:
        self._record("button", label=str(label), **kwargs)
        return False

    def image(self, image: Any, caption: Any = None, **kwargs: Any) -> None:
        self._record("image", image=str(image), caption=caption, **kwargs)

    def divider(self) -> None:
        self._record("divider")

    def expander(self, label: Any, expanded: bool = False, **kwargs: Any) -> _DummyBlock:
        self._record("expander", label=str(label), expanded=expanded, **kwargs)
        return _DummyBlock(self)

    def container(self, **kwargs: Any) -> _DummyBlock:
        self._record("container", **kwargs)
        return _DummyBlock(self)

    def columns(self, spec: Any, **kwargs: Any) -> list[_DummyBlock]:
        count = spec if isinstance(spec, int) else len(spec)
        self._record("columns", count=count, **kwargs)
        return [_DummyBlock(self) for _ in range(count)]

    def empty(self) -> _DummyBlock:
        self._record("empty")
        return _DummyBlock(self)

    def chat_message(self, name: str, **kwargs: Any) -> _DummyBlock:
        self._record("chat_message", name=name, **kwargs)
        return _DummyBlock(self)

    def all_rendered_text(self) -> str:
        parts: list[str] = []
        for kind, kw in self.calls:
            for key in ("body", "label", "caption"):
                val = kw.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
        return "\n".join(parts)

    def by_kind(self, kind: str) -> list[dict[str, Any]]:
        return [kw for k, kw in self.calls if k == kind]


class OfflineVectorStore:
    """In-memory / tmp_path double for MaintiDocVectorStore."""

    def __init__(self, *, raw_pdfs_dir: Path, extracted_images_dir: Path) -> None:
        self.raw_pdfs_dir = Path(raw_pdfs_dir)
        self.extracted_images_dir = Path(extracted_images_dir)
        self.docs: dict[str, dict[str, Any]] = {}
        self.delete_calls: list[str] = []
        self.ingest_calls: list[str] = []
        self.raise_on_list: Exception | None = None
        self.raise_on_delete: Exception | None = None
        self.raise_on_ingest: Exception | None = None

    def init_schema(self) -> None:
        if self.raise_on_list is not None:
            raise self.raise_on_list

    def seed_document(
        self,
        doc_name: str,
        *,
        text_chunks: int = 3,
        table_chunks: int = 1,
        image_count: int = 1,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        pdf_path = self.raw_pdfs_dir / doc_name
        _build_minimal_pdf(pdf_path, num_images=max(0, image_count))
        img_paths: list[str] = []
        stem = Path(doc_name).stem
        for idx in range(1, image_count + 1):
            p = self.extracted_images_dir / stem / f"page_{idx}_img_1.png"
            _build_minimal_png(p)
            img_paths.append(str(p))
        entry = {
            "doc_name": doc_name,
            "text_chunks": text_chunks,
            "table_chunks": table_chunks,
            "total_chunks": text_chunks + table_chunks,
            "image_count": image_count,
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "image_paths": img_paths,
        }
        self.docs[doc_name] = entry
        return dict(entry)

    def get_artifact_stats(self) -> dict[str, int]:
        if self.raise_on_list is not None:
            raise self.raise_on_list
        return {
            "total_artifacts": len(self.docs),
            "total_text_chunks": sum(int(d["text_chunks"]) for d in self.docs.values()),
            "total_table_chunks": sum(int(d["table_chunks"]) for d in self.docs.values()),
            "total_images": sum(int(d["image_count"]) for d in self.docs.values()),
        }

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        if self.raise_on_list is not None:
            raise self.raise_on_list
        return [
            {
                "doc_name": d["doc_name"],
                "text_chunks": d["text_chunks"],
                "table_chunks": d["table_chunks"],
                "total_chunks": d["total_chunks"],
                "image_count": d["image_count"],
                "created_at": d["created_at"],
            }
            for d in self.docs.values()
        ]

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        output_images_dir: Path | None = None,
        replace_existing: bool = True,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        if self.raise_on_ingest is not None:
            raise self.raise_on_ingest
        src = Path(pdf_path)
        self.ingest_calls.append(src.name)
        if progress_callback is not None:
            progress_callback("parsing", 1, 1)
            progress_callback("storing", 1, 1)
        entry = self.seed_document(src.name, text_chunks=2, table_chunks=1, image_count=1)
        return {
            "doc_name": entry["doc_name"],
            "text_chunks": entry["text_chunks"],
            "table_chunks": entry["table_chunks"],
            "total_chunks": entry["total_chunks"],
            "images": entry["image_count"],
            "image_paths": entry["image_paths"],
        }

    def delete_artifact(
        self,
        doc_name: str,
        raw_pdfs_dir: Path | None = None,
        extracted_images_dir: Path | None = None,
    ) -> dict[str, Any]:
        if self.raise_on_delete is not None:
            raise self.raise_on_delete
        self.delete_calls.append(doc_name)
        removed = self.docs.pop(doc_name, None) or {}
        pdfs_root = Path(raw_pdfs_dir) if raw_pdfs_dir is not None else self.raw_pdfs_dir
        imgs_root = Path(extracted_images_dir) if extracted_images_dir is not None else self.extracted_images_dir

        pdf_file = (pdfs_root / doc_name).resolve()
        deleted_raw_pdf = False
        if pdf_file.is_relative_to(pdfs_root.resolve()) and pdf_file.is_file():
            pdf_file.unlink()
            deleted_raw_pdf = True

        stem_dir = (imgs_root / Path(doc_name).stem).resolve()
        deleted_image_files = 0
        if stem_dir.is_relative_to(imgs_root.resolve()) and stem_dir.is_dir():
            deleted_image_files = sum(1 for p in stem_dir.rglob("*") if p.is_file())
            shutil.rmtree(stem_dir)

        return {
            "doc_name": doc_name,
            "deleted": bool(removed),
            "deleted_chunks": int(removed.get("total_chunks", 0)),
            "deleted_image_rows": int(removed.get("image_count", 0)),
            "deleted_raw_pdf": deleted_raw_pdf,
            "deleted_image_files": deleted_image_files,
        }

    def search_text_and_tables(self, query: str, top_k: int = 5, doc_name: str | None = None) -> list[dict[str, Any]]:
        return []

    def search_images_by_text(self, query: str, top_k: int = 3, doc_name: str | None = None) -> list[dict[str, Any]]:
        return []

    def search_images_by_photo(
        self, image_path: Path | str, top_k: int = 3, doc_name: str | None = None
    ) -> list[dict[str, Any]]:
        return []


class OfflineStreamHarness:
    """Fake stream_maintidoc harness for offline AppTest runs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.tokens: list[str] = [
            "Check hydraulic circuit ",
            "[manual.pdf, p. 1, text]. ",
            "Consigne de securite : lecture seule, validation par un technicien qualifie requise.",
        ]
        self.sources: list[dict[str, Any]] = [
            {
                "doc_name": "manual.pdf",
                "page_number": 1,
                "content_type": "text",
                "snippet": "Hydraulic pressure limit is 12 bar.",
                "score": 0.91,
            }
        ]
        self.retrieved_images: list[dict[str, Any]] = []
        self.raise_before_stream: Exception | None = None
        self.raise_mid_stream_after: int | None = None
        self.raise_mid_stream_exc: Exception | None = None

    def stream_maintidoc(
        self,
        question: str,
        *,
        image_path: str | Path | None = None,
        uploaded_image_path: str | Path | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        vector_store: Any | None = None,
        llm: Any | None = None,
        status_callback: Callable[[str, str], None] | None = None,
        allowed_image_roots: Any | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "question": question,
                "image_path": str(image_path or uploaded_image_path) if (image_path or uploaded_image_path) else None,
                "chat_history": list(chat_history or []),
            }
        )
        if self.raise_before_stream is not None:
            raise self.raise_before_stream
        if status_callback is not None:
            status_callback("searching", "Searching documentation")

        result_dict: dict[str, Any] = {
            "answer": "",
            "sources": list(self.sources),
            "retrieved_images": list(self.retrieved_images),
            "tool_calls": [{"name": "search_text_and_tables"}],
        }

        def _gen() -> Generator[str, None, None]:
            collected: list[str] = []
            for idx, tok in enumerate(self.tokens):
                if self.raise_mid_stream_after is not None and idx >= self.raise_mid_stream_after:
                    if self.raise_mid_stream_exc is not None:
                        raise self.raise_mid_stream_exc
                    raise RuntimeError("mid-stream fault")
                collected.append(tok)
                result_dict["answer"] = "".join(collected)
                yield tok

        return {"stream": _gen(), "result": result_dict}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict[str, Any], None, None]:
    """Isolate all MaintiDoc paths and backend seams into per-test tmp_path."""
    st.cache_resource.clear()
    st.cache_data.clear()

    data_dir = tmp_path / "data"
    dirs = {
        "data": data_dir,
        "chat_history": data_dir / "chat_history",
        "raw_pdfs": data_dir / "raw_pdfs",
        "extracted_images": data_dir / "extracted_images",
        "tmp_uploads": data_dir / "tmp_uploads",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    cfg = importlib.import_module("src.config")
    for attr, key in (
        ("DATA_DIR", "data"),
        ("CHAT_HISTORY_DIR", "chat_history"),
        ("RAW_PDFS_DIR", "raw_pdfs"),
        ("EXTRACTED_IMAGES_DIR", "extracted_images"),
        ("TMP_UPLOADS_DIR", "tmp_uploads"),
    ):
        monkeypatch.setattr(cfg, attr, dirs[key], raising=False)
    monkeypatch.setattr(cfg, "POSTGRES_CONNECT_TIMEOUT", 1, raising=False)

    session_mod = importlib.import_module("src.session_manager")
    vs_mod = importlib.import_module("src.ingestion.vector_store")
    tools_mod = importlib.import_module("src.agent.tools")
    rag_mod = importlib.import_module("src.agent.rag_agent")

    monkeypatch.setattr(session_mod, "CHAT_HISTORY_DIR", dirs["chat_history"], raising=False)
    monkeypatch.setattr(vs_mod, "RAW_PDFS_DIR", dirs["raw_pdfs"], raising=False)
    monkeypatch.setattr(vs_mod, "EXTRACTED_IMAGES_DIR", dirs["extracted_images"], raising=False)
    monkeypatch.setattr(vs_mod, "POSTGRES_CONNECT_TIMEOUT", 1, raising=False)
    monkeypatch.setattr(tools_mod, "TMP_UPLOADS_DIR", dirs["tmp_uploads"], raising=False)
    monkeypatch.setattr(tools_mod, "EXTRACTED_IMAGES_DIR", dirs["extracted_images"], raising=False)

    real_session_store = session_mod.SessionStore

    class IsolatedSessionStore(real_session_store):  # type: ignore[misc, valid-type]
        def __init__(self, sessions_dir: Path | str | None = None) -> None:
            super().__init__(sessions_dir or dirs["chat_history"])

    monkeypatch.setattr(session_mod, "SessionStore", IsolatedSessionStore)

    fake_store = OfflineVectorStore(
        raw_pdfs_dir=dirs["raw_pdfs"],
        extracted_images_dir=dirs["extracted_images"],
    )
    fake_stream = OfflineStreamHarness()

    monkeypatch.setattr(vs_mod, "MaintiDocVectorStore", lambda *a, **kw: fake_store)
    monkeypatch.setattr(rag_mod, "stream_maintidoc", fake_stream.stream_maintidoc, raising=False)

    ui_mod = sys.modules.get("src.ui_components")
    if ui_mod is not None:
        monkeypatch.setattr(ui_mod, "RAW_PDFS_DIR", dirs["raw_pdfs"], raising=False)
        monkeypatch.setattr(ui_mod, "EXTRACTED_IMAGES_DIR", dirs["extracted_images"], raising=False)
        monkeypatch.setattr(ui_mod, "TMP_UPLOADS_DIR", dirs["tmp_uploads"], raising=False)

    app_mod = sys.modules.get("src.app")
    if app_mod is not None:
        monkeypatch.setattr(app_mod, "CHAT_HISTORY_DIR", dirs["chat_history"], raising=False)
        monkeypatch.setattr(app_mod, "RAW_PDFS_DIR", dirs["raw_pdfs"], raising=False)
        monkeypatch.setattr(app_mod, "EXTRACTED_IMAGES_DIR", dirs["extracted_images"], raising=False)
        monkeypatch.setattr(app_mod, "TMP_UPLOADS_DIR", dirs["tmp_uploads"], raising=False)
        monkeypatch.setattr(app_mod, "get_vector_store", lambda: fake_store, raising=False)
        monkeypatch.setattr(
            app_mod,
            "get_session_manager",
            lambda: IsolatedSessionStore(dirs["chat_history"]),
            raising=False,
        )
        monkeypatch.setattr(app_mod, "stream_maintidoc_fn", fake_stream.stream_maintidoc, raising=False)

    from streamlit.testing.v1 import AppTest

    def _app_factory() -> AppTest:
        st.cache_resource.clear()
        return AppTest.from_file(str(APP_PATH), default_timeout=15)

    yield {
        "dirs": dirs,
        "store": fake_store,
        "stream": fake_stream,
        "session_store_cls": IsolatedSessionStore,
        "app_factory": _app_factory,
    }

    st.cache_resource.clear()
    st.cache_data.clear()


def _collect_apptest_text(at: Any) -> str:
    parts: list[str] = []
    for container in (at, at.sidebar, at.main):
        for attr in ("title", "header", "subheader", "markdown", "html", "text", "caption", "info", "warning", "error"):
            for item in getattr(container, attr, []):
                for key in ("value", "body"):
                    val = getattr(item, key, None)
                    if isinstance(val, str):
                        parts.append(val)
        for btn in getattr(container, "button", []):
            lbl = getattr(btn, "label", None)
            if isinstance(lbl, str):
                parts.append(lbl)
        for met in getattr(container, "metric", []):
            lbl = getattr(met, "label", None)
            if isinstance(lbl, str):
                parts.append(lbl)
    for msg in getattr(at, "chat_message", []):
        for attr in ("markdown", "text", "caption", "html"):
            for item in getattr(msg, attr, []):
                val = getattr(item, "value", None)
                if isinstance(val, str):
                    parts.append(val)
    for dlg in at.get("dialog"):
        for attr in ("markdown", "text", "title", "subheader"):
            for item in getattr(dlg, attr, []):
                val = getattr(item, "value", None)
                if isinstance(val, str):
                    parts.append(val)
        for btn in getattr(dlg, "button", []):
            lbl = getattr(btn, "label", None)
            if isinstance(lbl, str):
                parts.append(lbl)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. ui_components unit checks
# ---------------------------------------------------------------------------


def test_render_progress_ring_clamping_and_zero_eta(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    ui.render_progress_ring(-0.5, "<script>alert(1)</script>", -3, -2, eta_seconds=None, compact=True)
    html_low = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert "<circle" in html_low
    assert "stroke-dasharray" in html_low
    assert "stroke-dashoffset" in html_low
    assert 'r="14"' in html_low
    assert "<script>" not in html_low
    assert "&lt;script&gt;" in html_low
    assert "0 / 0" in html_low
    assert "None" not in html_low
    assert "-3" not in html_low

    rec.calls.clear()
    ui.render_progress_ring(2.5, "Embedding chunks", 10, 10, eta_seconds=0.0, compact=False)
    html_zero_eta = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert 'r="22"' in html_zero_eta
    assert 'stroke-dashoffset="0.00"' in html_zero_eta
    assert "10 / 10" in html_zero_eta
    assert "0s" not in html_zero_eta

    rec.calls.clear()
    ui.render_progress_ring(0.5, "Parsing", 2, 4, eta_seconds=12.4)
    html_pos_eta = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert "12s" in html_pos_eta
    assert _find_emojis(html_pos_eta) == []


def test_render_floating_attachment_pill_escaping_and_thumbnails(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    ui.render_floating_attachment_pill(
        "../../evil<img src=x onerror=alert(1)>.pdf",
        0.4,
        "Parsing <b>PDF</b>",
        thumbnail_bytes=None,
        eta_seconds=0.0,
    )
    pill_no_thumb = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert "<circle" in pill_no_thumb
    assert "stroke-dasharray" in pill_no_thumb
    assert "<img src=x" not in pill_no_thumb
    assert "data:image" not in pill_no_thumb
    assert "&lt;img" in pill_no_thumb
    assert "<b>" not in pill_no_thumb
    assert "../.." not in pill_no_thumb

    rec.calls.clear()
    png_bytes = _build_minimal_png_bytes()
    ui.render_floating_attachment_pill(
        "pump_photo.png",
        0.75,
        "Matching CLIP",
        thumbnail_bytes=png_bytes,
        eta_seconds=8.0,
    )
    pill_with_thumb = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert "data:image" in pill_with_thumb
    assert "<img" in pill_with_thumb
    assert "pump_photo.png" in pill_with_thumb
    assert "8s" in pill_with_thumb

    rec.calls.clear()
    ui.render_floating_attachment_pill("bad.png", 0.5, "Reading", thumbnail_bytes=b"not-valid-image-bytes")
    pill_bad_thumb = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    assert "bad.png" in pill_bad_thumb
    assert "data:image" not in pill_bad_thumb


def test_render_citations_snippet_content_fallback_and_xss(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    ui.render_citations([])
    assert rec.calls == []

    sources = [
        {
            "doc_name": "manual_a.pdf",
            "page_number": 3,
            "content_type": "text",
            "snippet": "Torque value is 45 Nm.",
            "score": 0.91,
        },
        {
            "doc_name": "manual_b.pdf",
            "page_number": 7,
            "content_type": "table",
            "content": "<script>alert('xss')</script> Check oil level.",
            "score": 0.85,
        },
    ]
    ui.render_citations(sources)

    expanders = rec.by_kind("expander")
    assert len(expanders) == 2
    assert all(exp["expanded"] is False for exp in expanders)

    rendered = rec.all_rendered_text()
    assert "Torque value is 45 Nm." in rendered
    assert "Check oil level." in rendered

    for md_call in rec.by_kind("markdown"):
        if md_call.get("unsafe_allow_html"):
            assert "<script>" not in md_call["body"].lower()


def test_render_image_gallery_missing_and_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    extracted_root = tmp_path / "data" / "extracted_images"
    tmp_uploads_root = tmp_path / "data" / "tmp_uploads"
    outside_png = _build_minimal_png(tmp_path / "outside.png")
    valid_png = _build_minimal_png(extracted_root / "manual_a" / "page_1_img_1.png")

    monkeypatch.setattr(ui, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ui, "EXTRACTED_IMAGES_DIR", extracted_root)
    monkeypatch.setattr(ui, "TMP_UPLOADS_DIR", tmp_uploads_root)

    ui.render_image_gallery(
        [
            {"image_path": str(tmp_path / "missing.png"), "doc_name": "a.pdf", "page_number": 1},
            {"image_path": str(outside_png), "doc_name": "secret.pdf", "page_number": 1},
        ]
    )
    assert rec.by_kind("image") == []

    rec.calls.clear()
    rel_path = Path("data") / "extracted_images" / "manual_a" / "page_1_img_1.png"
    ui.render_image_gallery(
        [
            {
                "image_path": str(rel_path),
                "doc_name": "manual_a.pdf",
                "page_number": 1,
                "description": "Valve schematic",
            },
            {
                "image_path": str(valid_png),
                "doc_name": "manual_a.pdf",
                "page_number": 1,
                "description": "Duplicate entry",
            },
        ]
    )
    images = rec.by_kind("image")
    assert len(images) == 1
    assert Path(images[0]["image"]).resolve() == valid_png.resolve()
    expanders = rec.by_kind("expander")
    assert len(expanders) == 1
    assert expanders[0]["expanded"] is False


def test_render_service_error_notice_redaction_and_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    for service in (
        "PostgreSQL",
        "Ollama",
        "postgresql://maintidoc:topsecretpass@127.0.0.1:5433/maintidoc",
    ):
        rec.calls.clear()
        ui.render_service_error_notice(service)
        rendered = rec.all_rendered_text()
        assert 'role="alert"' in rendered
        assert "!" not in rendered
        assert "Oops" not in rendered
        assert "topsecretpass" not in rendered
        assert "postgresql://" not in rendered
        assert _find_emojis(rendered) == []
        if service == "PostgreSQL":
            assert "PostgreSQL" in rendered and "Docker" in rendered
        elif service == "Ollama":
            assert "Ollama" in rendered


def test_render_tickets_page_contract_and_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    ui.render_tickets_page()
    rendered = rec.all_rendered_text()
    assert "Tickets" in rendered
    assert "Pending drafts" in rendered
    assert "Approved tickets" in rendered
    assert "Intervention history" in rendered
    assert "3" in rendered
    assert _find_emojis(rendered) == []
    assert "\u2014" not in rendered
    for bad_badge in ("BETA", "LIVE", "PRO", "POPULAR"):
        assert bad_badge not in rendered.upper().split()


def test_render_connectors_page_strictly_two_sections_and_no_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)

    ui.render_connectors_page()
    rendered = rec.all_rendered_text()
    subheaders = [kw["body"] for kw in rec.by_kind("subheader")]
    assert len(subheaders) == 2
    assert "Messaging channels" in rendered
    assert "External MCP servers" in rendered
    for item in ("Telegram", "Discord", "WhatsApp", "CMMS", "GMAO", "FastMCP"):
        assert item in rendered
    assert "multimodal rag" not in rendered.lower()
    assert "rag multimodal" not in rendered.lower()
    assert _find_emojis(rendered) == []
    assert "\u2014" not in rendered


# ---------------------------------------------------------------------------
# 2. M1 hardening regression tests
# ---------------------------------------------------------------------------


def test_config_redact_sensitive_text_and_upload_limits() -> None:
    cfg = importlib.import_module("src.config")
    assert isinstance(cfg.MAX_PDF_UPLOAD_BYTES, int) and cfg.MAX_PDF_UPLOAD_BYTES > 0
    assert isinstance(cfg.MAX_IMAGE_UPLOAD_BYTES, int) and cfg.MAX_IMAGE_UPLOAD_BYTES > 0

    redacted = cfg.redact_sensitive_text(
        "Failed connecting to postgresql://maintidoc:secretpw@localhost:5433/maintidoc and admin:otherpw@host"
    )
    assert "secretpw" not in redacted
    assert "otherpw" not in redacted
    assert "postgresql://" not in redacted
    assert "[redacted-database-url]" in redacted
    assert cfg.redact_sensitive_text("Ollama connection refused") == "Ollama connection refused"


def test_session_store_symlink_skip_oversized_and_reserved_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.session_manager import SessionStore

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    outside_file = tmp_path / "outside.json"
    outside_file.write_text(json.dumps({"id": "badlink1234", "title": "Outside", "messages": []}), encoding="utf-8")

    store = SessionStore(sessions_dir)
    valid_session = store.create_session("Valid session")

    symlink_path = sessions_dir / "badlink1234.json"
    created_real_symlink = False
    try:
        symlink_path.symlink_to(outside_file)
        created_real_symlink = True
    except OSError:
        symlink_path.write_text(outside_file.read_text(encoding="utf-8"), encoding="utf-8")
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self_path: Path) -> bool:
            if self_path.name == "badlink1234.json":
                return True
            return orig_is_symlink(self_path)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    listed = store.list_sessions()
    listed_ids = [s["id"] for s in listed]
    assert valid_session["id"] in listed_ids
    assert "badlink1234" not in listed_ids

    try:
        loaded_symlink = store.load_session("badlink1234")
    except ValueError:
        loaded_symlink = None
    assert loaded_symlink is None

    for reserved in ("COM1", "COM9", "LPT1", "LPT9", "com1", "lpt4"):
        with pytest.raises(ValueError):
            store.load_session(reserved)
        with pytest.raises(ValueError):
            store.save_session({"id": reserved, "title": "Bad", "messages": []})
        with pytest.raises(ValueError):
            store.delete_session(reserved)
        with pytest.raises(ValueError):
            store.toggle_pin(reserved)

    updated = store.append_message(valid_session["id"], "assistant", "Ready.", error_service="   ")
    assert updated["messages"][-1]["error_service"] is None
    reloaded = store.load_session(valid_session["id"])
    assert reloaded is not None
    assert reloaded["messages"][-1]["error_service"] is None

    big_id = "oversized123"
    big_file = sessions_dir / f"{big_id}.json"
    big_file.write_text("{}", encoding="utf-8")
    session_mod = importlib.import_module("src.session_manager")
    monkeypatch.setattr(session_mod, "_MAX_SESSION_FILE_BYTES", 1)
    assert store.load_session(big_id) is None


def test_service_unavailable_error_redacts_credentials() -> None:
    from src.ingestion.vector_store import DatabaseUnavailableError, ServiceUnavailableError

    err1 = DatabaseUnavailableError(
        "psycopg.OperationalError: postgresql://maintidoc:topsecret@localhost:5433/maintidoc"
    )
    assert "topsecret" not in err1.user_message
    assert "postgresql://" not in err1.user_message
    assert "topsecret" not in str(err1)
    assert "PostgreSQL" in err1.user_message

    err2 = ServiceUnavailableError("PostgreSQL", "Failure at postgres://user:pw123@db:5432/app")
    assert "pw123" not in err2.user_message
    assert "postgres://" not in err2.user_message


def test_vector_store_validates_top_k_delete_doc_and_ingest_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vs_mod = importlib.import_module("src.ingestion.vector_store")
    store = vs_mod.MaintiDocVectorStore(database_url="postgresql://u:p@localhost:5433/db")

    init_calls = 0

    def _track_init_schema() -> None:
        nonlocal init_calls
        init_calls += 1

    monkeypatch.setattr(store, "init_schema", _track_init_schema)

    for bad_k in (0, -1, 101, True):
        with pytest.raises(ValueError):
            store.search_text_and_tables("pump", top_k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            store.search_images_by_text("pump", top_k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            store.search_images_by_photo(tmp_path / "img.png", top_k=bad_k)  # type: ignore[arg-type]

    for bad_doc in ("", "../evil.pdf", "sub/doc.pdf", "C:doc.pdf"):
        with pytest.raises(ValueError):
            store.delete_document(bad_doc)

    non_pdf = tmp_path / "fake.pdf"
    non_pdf.write_bytes(b"NOT_A_PDF_HEADER" * 4)
    with pytest.raises(ValueError):
        store.ingest_pdf(non_pdf)
    assert init_calls == 0

    valid_pdf = _build_minimal_pdf(tmp_path / "big.pdf")
    monkeypatch.setattr(vs_mod, "MAX_PDF_UPLOAD_BYTES", 10)
    with pytest.raises(ValueError):
        store.ingest_pdf(valid_pdf)
    assert init_calls == 0


def test_tools_query_bounds_and_oversized_photo_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools_mod = importlib.import_module("src.agent.tools")

    mock_store = MagicMock()
    mock_store.search_text_and_tables.return_value = []
    mock_store.search_images_by_text.return_value = []
    mock_store.search_images_by_photo.return_value = []

    tmp_uploads = tmp_path / "tmp_uploads"
    extracted = tmp_path / "extracted_images"
    photo = _build_minimal_png(tmp_uploads / "field_photo.png")

    with tools_mod.retrieval_session(vector_store=mock_store, allowed_image_roots=[tmp_uploads, extracted]):
        empty_txt = tools_mod.search_text_and_tables.invoke({"query": "   "})
        empty_img = tools_mod.search_images_and_diagrams.invoke({"query": ""})
        assert "non-empty" in empty_txt.lower()
        assert "non-empty" in empty_img.lower()
        mock_store.search_text_and_tables.assert_not_called()
        mock_store.search_images_by_text.assert_not_called()

        long_query = "A" * 3500
        tools_mod.search_text_and_tables.invoke({"query": long_query})
        called_query = mock_store.search_text_and_tables.call_args.kwargs["query"]
        assert len(called_query) <= 2000

        monkeypatch.setattr(tools_mod, "MAX_IMAGE_UPLOAD_BYTES", 8, raising=False)
        refusal = tools_mod.match_uploaded_photo.invoke({"image_path": str(photo)})
        assert "exceeds" in refusal.lower() or "size" in refusal.lower() or "large" in refusal.lower()
        mock_store.search_images_by_photo.assert_not_called()


# ---------------------------------------------------------------------------
# 3. AppTest smoke & session integration checks
# ---------------------------------------------------------------------------


def test_apptest_all_four_pages_navigation_and_no_legacy_form(isolated_env: dict[str, Any]) -> None:
    app_factory = isolated_env["app_factory"]
    at = app_factory().run()
    assert not at.exception

    top_labels = [btn.label for btn in at.sidebar.button[:4]]
    assert top_labels == ["New chat", "Artifacts", "Tickets", "Connectors"]
    assert len(at.get("form")) == 0

    all_text = _collect_apptest_text(at)
    for marker in LEGACY_FORM_MARKERS:
        assert marker not in all_text
    assert _find_emojis(all_text) == []

    # Artifacts
    at.sidebar.button[1].click().run()
    assert not at.exception
    assert any("Artifacts" in t.value for t in at.title)
    assert len(at.main.metric) == 4

    # Tickets
    at.sidebar.button[2].click().run()
    assert not at.exception
    tickets_text = _collect_apptest_text(at)
    assert "Pending drafts" in tickets_text
    assert "Approved tickets" in tickets_text
    assert "Intervention history" in tickets_text

    # Connectors
    at.sidebar.button[3].click().run()
    assert not at.exception
    conn_text = _collect_apptest_text(at)
    assert "Messaging channels" in conn_text
    assert "External MCP servers" in conn_text
    assert "multimodal rag" not in conn_text.lower()

    # New chat
    at.sidebar.button[0].click().run()
    assert not at.exception
    chat_text = _collect_apptest_text(at)
    assert "MaintiDoc" in chat_text
    assert any(getattr(b, "key", "") == "starter_chip_0" for b in at.main.button)


def test_apptest_starter_chip_execution_persists_turn_and_hides_empty_state(
    isolated_env: dict[str, Any],
) -> None:
    app_factory = isolated_env["app_factory"]
    stream: OfflineStreamHarness = isolated_env["stream"]
    session_cls = isolated_env["session_store_cls"]

    at = app_factory().run()
    chip_btn = next(b for b in at.main.button if getattr(b, "key", "") == "starter_chip_0")
    chip_label = chip_btn.label
    chip_btn.click().run()

    assert not at.exception
    assert len(stream.calls) == 1
    assert stream.calls[0]["question"] == chip_label
    assert at.session_state["is_generating"] is False
    assert len(at.chat_message) >= 2
    assert not any(getattr(b, "key", "").startswith("starter_chip_") for b in at.main.button)

    sid = at.session_state["current_session_id"]
    persisted = session_cls().load_session(sid)
    assert persisted is not None
    assert len(persisted["messages"]) == 2
    assert persisted["messages"][0]["role"] == "user"
    assert persisted["messages"][1]["role"] == "assistant"


def test_apptest_sidebar_pinned_history_sort_and_delete(isolated_env: dict[str, Any]) -> None:
    session_store = isolated_env["session_store_cls"]()
    base = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)

    s_old = session_store.create_session("Alpha old session")
    s_mid = session_store.create_session("Bravo middle session")
    s_new = session_store.create_session("Charlie recent session")

    for idx, sess in enumerate((s_old, s_mid, s_new)):
        session_store.append_message(sess["id"], "user", f"Question {idx}")
        loaded = session_store.load_session(sess["id"])
        assert loaded is not None
        loaded["updated_at"] = (base + timedelta(hours=idx)).isoformat()
        session_store.save_session(loaded, touch_updated_at=False)

    at = isolated_env["app_factory"]().run()
    assert not at.exception

    select_labels_recent = [
        b.label for b in at.sidebar.button if str(getattr(b, "key", "")).startswith("session_select_")
    ]
    assert select_labels_recent.index("Charlie recent session") < select_labels_recent.index("Alpha old session")

    sort_box = next(sb for sb in at.sidebar.selectbox if getattr(sb, "key", "") == "history_sort_select")
    sort_box.set_value("Old").run()
    assert not at.exception

    select_labels_old = [
        b.label for b in at.sidebar.button if str(getattr(b, "key", "")).startswith("session_select_")
    ]
    assert select_labels_old.index("Alpha old session") < select_labels_old.index("Charlie recent session")

    pin_btn = next(b for b in at.sidebar.button if getattr(b, "key", "") == f"session_pin_{s_mid['id']}")
    pin_btn.click().run()
    assert not at.exception
    assert session_store.load_session(s_mid["id"])["pinned"] is True
    assert any(getattr(b, "key", "") == f"session_unpin_{s_mid['id']}" for b in at.sidebar.button)

    del_btn = next(b for b in at.sidebar.button if getattr(b, "key", "") == f"session_del_{s_old['id']}")
    del_btn.click().run()
    assert not at.exception
    assert session_store.load_session(s_old["id"]) is None


def test_apptest_is_generating_lock_and_error_recovery(isolated_env: dict[str, Any]) -> None:
    from src.ingestion.vector_store import OllamaUnavailableError

    app_factory = isolated_env["app_factory"]
    stream: OfflineStreamHarness = isolated_env["stream"]

    at = app_factory().run()
    at.session_state["is_generating"] = True
    at.run()
    assert not at.exception
    assert at.chat_input[0].proto.disabled is True
    assert all(btn.proto.disabled for btn in at.sidebar.button[:4])
    assert all(
        btn.proto.disabled
        for btn in at.main.button
        if str(getattr(btn, "key", "")).startswith("starter_chip_")
    )

    at = app_factory().run()
    stream.raise_before_stream = OllamaUnavailableError(
        "Ollama error postgresql://maintidoc:secret999@127.0.0.1:5433/db"
    )
    at.chat_input[0].set_value("Inspect bearing tolerance").run()
    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    rendered = _collect_apptest_text(at)
    assert "Ollama" in rendered
    assert "secret999" not in rendered
    assert "postgresql://" not in rendered


def test_apptest_artifacts_dialog_cancel_and_confirm_delete(isolated_env: dict[str, Any]) -> None:
    store: OfflineVectorStore = isolated_env["store"]
    dirs = isolated_env["dirs"]
    store.seed_document("doc_one.pdf", text_chunks=3, table_chunks=1, image_count=1)
    store.seed_document("doc_two.pdf", text_chunks=2, table_chunks=0, image_count=1)

    at = isolated_env["app_factory"]().run()
    at.sidebar.button[1].click().run()
    assert not at.exception

    del_one = next(b for b in at.main.button if getattr(b, "key", "") == "artifact_delete_doc_one.pdf")
    del_one.click().run()
    assert not at.exception
    dialogs = at.get("dialog")
    assert len(dialogs) == 1

    cancel_btn = next(b for b in dialogs[0].button if getattr(b, "key", "") == "confirm_delete_cancel")
    cancel_btn.click().run()
    assert not at.exception
    assert "doc_one.pdf" in store.docs
    assert (dirs["raw_pdfs"] / "doc_one.pdf").is_file()

    del_one = next(b for b in at.main.button if getattr(b, "key", "") == "artifact_delete_doc_one.pdf")
    del_one.click().run()
    dialogs = at.get("dialog")
    assert len(dialogs) == 1

    confirm_btn = next(b for b in dialogs[0].button if getattr(b, "key", "") == "confirm_delete_confirm")
    confirm_btn.click().run()
    assert not at.exception
    assert "doc_one.pdf" not in store.docs
    assert not (dirs["raw_pdfs"] / "doc_one.pdf").exists()
    assert not (dirs["extracted_images"] / "doc_one").exists()
    assert store.delete_calls == ["doc_one.pdf"]
    assert str(at.main.metric[0].value) == "1"


# ---------------------------------------------------------------------------
# 4. Gate 1 & Gate 2 permanent regression tests
# ---------------------------------------------------------------------------


def test_session_store_concurrent_read_write_safety(tmp_path: Path) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(tmp_path / "concurrent_sessions")
    session = store.create_session("Concurrent pump check")
    sid = session["id"]

    num_writers = 3
    msgs_per_writer = 5
    num_readers = 3
    barrier = threading.Barrier(num_writers + num_readers)
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _record_err(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)

    def _writer(worker_idx: int) -> None:
        try:
            barrier.wait(timeout=10)
            for msg_idx in range(msgs_per_writer):
                store.append_message(sid, "user", f"w{worker_idx}-m{msg_idx}")
                if worker_idx == 0 and msg_idx % 2 == 0:
                    store.toggle_pin(sid)
        except BaseException as exc:
            _record_err(exc)

    def _reader() -> None:
        try:
            barrier.wait(timeout=10)
            for _ in range(10):
                loaded = store.load_session(sid)
                assert loaded is not None
                listed = store.list_sessions()
                assert sid in [item["id"] for item in listed]
        except BaseException as exc:
            _record_err(exc)

    threads = [
        *[threading.Thread(target=_writer, args=(idx,)) for idx in range(num_writers)],
        *[threading.Thread(target=_reader) for _ in range(num_readers)],
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []
    final_session = store.load_session(sid)
    assert final_session is not None
    assert len(final_session["messages"]) == num_writers * msgs_per_writer
    contents = {m["content"] for m in final_session["messages"]}
    for w in range(num_writers):
        for m in range(msgs_per_writer):
            assert f"w{w}-m{m}" in contents


def test_vector_store_delete_artifact_internal_symlink_protection(tmp_path: Path) -> None:
    vs_mod = importlib.import_module("src.ingestion.vector_store")

    raw_pdfs = tmp_path / "raw_pdfs"
    extracted = tmp_path / "extracted_images"
    raw_pdfs.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)

    victim_pdf = _build_minimal_pdf(raw_pdfs / "victim.pdf")
    sym_pdf = raw_pdfs / "sym_inside.pdf"

    sibling_png = _build_minimal_png(extracted / "sibling_doc" / "page_1_img_1.png")
    doc_x_pdf = _build_minimal_pdf(raw_pdfs / "doc_x.pdf")
    doc_x_real_png = _build_minimal_png(extracted / "doc_x" / "page_1_img_1.png")
    doc_x_sym_png = extracted / "doc_x" / "page_1_img_2.png"

    try:
        sym_pdf.symlink_to(victim_pdf)
        doc_x_sym_png.symlink_to(sibling_png)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable on this host: {exc}")

    class _FakeCursor:
        def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 1) -> None:
            self._rows = list(rows or [])
            self.rowcount = rowcount

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

        def fetchone(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    class _FakeConnection:
        def __init__(self, image_rows: list[dict[str, Any]]) -> None:
            self._image_rows = image_rows

        def __enter__(self) -> "_FakeConnection":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        def execute(self, sql: Any, params: Any = None) -> _FakeCursor:
            normalized = " ".join(str(sql).lower().split())
            if normalized.startswith("select image_path from image_items"):
                return _FakeCursor(rows=self._image_rows)
            if normalized.startswith("delete from"):
                return _FakeCursor(rowcount=1)
            return _FakeCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

    store_a = vs_mod.MaintiDocVectorStore(
        database_url="postgresql://u:p@localhost:5433/db",
        connect_fn=lambda *a, **kw: _FakeConnection([]),
    )
    with pytest.raises(ValueError, match="symlink"):
        store_a.delete_artifact(
            "sym_inside.pdf",
            raw_pdfs_dir=raw_pdfs,
            extracted_images_dir=extracted,
        )
    assert victim_pdf.is_file()

    store_b = vs_mod.MaintiDocVectorStore(
        database_url="postgresql://u:p@localhost:5433/db",
        connect_fn=lambda *a, **kw: _FakeConnection(
            [
                {"image_path": str(doc_x_real_png)},
                {"image_path": str(doc_x_sym_png)},
            ]
        ),
    )
    store_b.delete_artifact(
        "doc_x.pdf",
        raw_pdfs_dir=raw_pdfs,
        extracted_images_dir=extracted,
    )
    assert sibling_png.is_file()
    assert not doc_x_pdf.exists()


def test_ui_css_toolbar_expand_visibility_and_decompression_bomb_guard(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = importlib.import_module("src.ui_components")
    rec = _StRecorder()
    monkeypatch.setattr(ui, "st", rec)
    ui.inject_global_styles()

    css_text = "\n".join(kw["body"] for kw in rec.by_kind("markdown"))
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", css_text, flags=re.DOTALL)

    toolbar_bodies = [
        body
        for selector, body in rules
        if re.search(r'\[data-testid=["\']stToolbar["\']\]', selector)
    ]
    assert toolbar_bodies, "Expected CSS rule targeting [data-testid='stToolbar']"
    for body in toolbar_bodies:
        assert not re.search(r"display\s*:\s*none", body, flags=re.IGNORECASE)

    expand_bodies = [
        body
        for selector, body in rules
        if re.search(r'\[data-testid=["\']stExpandSidebarButton["\']\]', selector)
    ]
    assert expand_bodies, "Expected CSS rule targeting [data-testid='stExpandSidebarButton']"
    assert any(
        re.search(r"visibility\s*:\s*visible", body, flags=re.IGNORECASE)
        for body in expand_bodies
    )
    monkeypatch.setattr(ui, "st", st)

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    at = isolated_env["app_factory"]().run()
    at.chat_input[0].upload("bomb.png", _build_minimal_png_bytes((16, 16)), "image/png")
    at.chat_input[0].set_value("Analyze photo").run()

    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    rendered = _collect_apptest_text(at).lower()
    assert "bomb.png" in rendered or "invalid" in rendered or "corrupt" in rendered
    assert list(isolated_env["dirs"]["tmp_uploads"].iterdir()) == []
