"""Contracted test doubles, synthetic media builders, and opaque-box helpers for E2E tests."""

from __future__ import annotations

import io
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generator, Iterable

from langchain_core.messages import AIMessage, AIMessageChunk
from PIL import Image, ImageDraw

EMOJI_PATTERN = re.compile(
    r"[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f]"
)

LEGACY_FORM_STRINGS = (
    "maintidoc_qa_form",
    "Question technique",
    "Photo ou schema",
    "Photo ou sch\u00e9ma",
    "Rechercher une r\u00e9ponse",
    "Rechercher une reponse",
)


def find_emojis(text: str) -> list[str]:
    """Return any emoji codepoints matched in text."""
    return EMOJI_PATTERN.findall(text or "")


def normalize_tool_calls(tool_calls: Iterable[Any]) -> list[str]:
    """Normalize tool_calls entries whether represented as str or dict."""
    names: list[str] = []
    for item in tool_calls:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
    return names


def consume_stream_result(ret: Any) -> tuple[str, dict[str, Any]]:
    """Consume either {'stream': gen, 'result': dict} or a bare token generator."""
    if isinstance(ret, dict) and "stream" in ret:
        tokens = list(ret["stream"])
        result = dict(ret.get("result") or {})
        text = "".join(str(t) for t in tokens)
        if not result.get("answer"):
            result["answer"] = text
        return text, result
    if isinstance(ret, dict):
        text = str(ret.get("answer", ""))
        return text, dict(ret)
    tokens = list(ret)
    text = "".join(str(t) for t in tokens)
    return text, {"answer": text, "sources": [], "retrieved_images": [], "tool_calls": []}


def build_minimal_png(
    dest: Path,
    *,
    color: tuple[int, int, int] = (48, 92, 168),
    size: tuple[int, int] = (96, 96),
) -> Path:
    """Create a valid PNG file at dest without reading project data."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", size, color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([12, 12, size[0] - 12, size[1] - 12], outline=color, width=3)
    draw.line([12, 12, size[0] - 12, size[1] - 12], fill=color, width=2)
    canvas.save(dest, format="PNG")
    return dest


def build_minimal_pdf(
    dest: Path,
    *,
    text: str = "Pump X200 maintenance procedure. Maximum pressure: 12 bar. Inspect seal ring.",
    table_text: str = "| Component | Limit |\n| Valve | 12 bar |",
    num_images: int = 1,
) -> Path:
    """Create a valid synthetic PDF with text and optional embedded PNG images via PyMuPDF."""
    import pymupdf

    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    total_pages = max(1, num_images)
    for page_idx in range(total_pages):
        page = doc.new_page(width=595, height=842)
        if page_idx == 0:
            page.insert_text((50, 72), f"{text}\n\n{table_text}", fontsize=11)
        else:
            page.insert_text((50, 72), f"Technical diagram page {page_idx + 1}.", fontsize=11)
        if page_idx < num_images:
            img = Image.new("RGB", (120, 120), color=(30 + page_idx * 30, 80, 140))
            draw = ImageDraw.Draw(img)
            draw.rectangle([10, 10, 110, 110], outline=(230, 230, 230), width=3)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page.insert_image(pymupdf.Rect(50, 160, 210, 320), stream=buf.getvalue())
    doc.save(str(dest))
    doc.close()
    return dest


def _iter_tree_values(container: Any) -> list[str]:
    """Extract string values from AppTest markdown/html/text/caption/header/subheader/title/metric/alert/button."""
    texts: list[str] = []
    for attr in ("title", "header", "subheader", "markdown", "html", "text", "caption", "info", "warning", "error", "success"):
        try:
            items = getattr(container, attr, [])
        except Exception:
            items = []
        for item in items:
            val = getattr(item, "value", None)
            if isinstance(val, str):
                texts.append(val)
            body = getattr(item, "body", None)
            if isinstance(body, str):
                texts.append(body)
    for attr in ("button", "metric"):
        try:
            items = getattr(container, attr, [])
        except Exception:
            items = []
        for item in items:
            lbl = getattr(item, "label", None)
            if isinstance(lbl, str):
                texts.append(lbl)
            val = getattr(item, "value", None)
            if isinstance(val, str):
                texts.append(val)
    return texts


def collect_sidebar_text(at: Any) -> str:
    """Return concatenated visible/markdown/HTML strings from the sidebar."""
    return "\n".join(_iter_tree_values(at.sidebar))


def collect_block_text(block: Any) -> str:
    """Return concatenated text values from an AppTest Block (e.g. chat_message or expander)."""
    return "\n".join(_iter_tree_values(block))


def collect_main_text(container: Any) -> str:
    """Return concatenated visible/markdown/HTML strings from main content or a Block."""
    target = getattr(container, "main", None)
    if target is not None:
        return "\n".join(_iter_tree_values(target))
    return "\n".join(_iter_tree_values(container))


def collect_all_text(at: Any) -> str:
    """Return concatenated text across sidebar, main, expanders, and chat messages."""
    parts = _iter_tree_values(at)
    for msg in getattr(at, "chat_message", []):
        parts.extend(_iter_tree_values(msg))
    for exp in getattr(at, "expander", []):
        lbl = getattr(exp, "label", None)
        if isinstance(lbl, str):
            parts.append(lbl)
        parts.extend(_iter_tree_values(exp))
    for dlg in at.get("dialog"):
        parts.extend(_iter_tree_values(dlg))
    return "\n".join(parts)


def extract_style_blocks(at: Any) -> str:
    """Concatenate all <style>...</style> blocks and HTML style content emitted by the app."""
    chunks: list[str] = []
    for container in (at, at.sidebar, at.main):
        for attr in ("markdown", "html"):
            try:
                items = getattr(container, attr, [])
            except Exception:
                items = []
            for item in items:
                val = getattr(item, "value", "")
                if isinstance(val, str) and ("<style" in val.lower() or "{" in val):
                    chunks.append(val)
    style_bodies: list[str] = []
    joined = "\n".join(chunks)
    for match in re.finditer(r"<style[^>]*>(.*?)</style>", joined, flags=re.IGNORECASE | re.DOTALL):
        style_bodies.append(match.group(1))
    return "\n".join(style_bodies) if style_bodies else joined


def find_button(container: Any, *candidates: str, exact: bool = False) -> Any | None:
    """Find first button in container matching any candidate substring (or exact label)."""
    buttons = getattr(container, "button", [])
    lowered = [c.lower() for c in candidates]
    for btn in buttons:
        lbl = (getattr(btn, "label", "") or "").strip()
        lbl_low = lbl.lower()
        for target in lowered:
            if (lbl_low == target) if exact else (target in lbl_low):
                return btn
    return None


def _raise_db_unavailable(message: str = "PostgreSQL/Docker connection refused") -> None:
    from src.ingestion.vector_store import DatabaseUnavailableError

    raise DatabaseUnavailableError(message)


def _raise_ollama_unavailable(message: str = "Ollama connection refused (WinError 10061)") -> None:
    from src.ingestion.vector_store import OllamaUnavailableError

    raise OllamaUnavailableError(message)


class FakeE2EVectorStore:
    """Contract-compliant in-memory/tmp_path double for MaintiDocVectorStore."""

    def __init__(
        self,
        *,
        raw_pdfs_dir: Path,
        extracted_images_dir: Path,
    ) -> None:
        self.raw_pdfs_dir = Path(raw_pdfs_dir)
        self.extracted_images_dir = Path(extracted_images_dir)
        self.docs: dict[str, dict[str, Any]] = {}
        self.ingest_calls: list[dict[str, Any]] = []
        self.delete_calls: list[str] = []
        self.search_calls: list[dict[str, Any]] = []
        self.init_schema_calls: int = 0
        self.raise_on_list: Exception | str | None = None
        self.raise_on_ingest: Exception | str | None = None
        self.raise_on_delete: Exception | str | None = None
        self.raise_on_search: Exception | str | None = None

    def _maybe_raise(self, hook: Exception | str | None) -> None:
        if hook is None:
            return
        if hook == "db":
            _raise_db_unavailable()
        if hook == "ollama":
            _raise_ollama_unavailable()
        if isinstance(hook, Exception):
            raise hook
        raise RuntimeError(str(hook))

    def init_schema(self) -> None:
        self.init_schema_calls += 1
        self._maybe_raise(self.raise_on_list)

    def seed_document(
        self,
        doc_name: str,
        *,
        text_chunks: int = 4,
        table_chunks: int = 1,
        image_count: int = 1,
        created_at: str | None = None,
        create_files: bool = True,
    ) -> dict[str, Any]:
        """Populate a deterministic document and optional tmp_path artifacts."""
        stem = Path(doc_name).stem
        images_dir = self.extracted_images_dir / stem
        image_paths: list[Path] = []
        if create_files:
            pdf_file = self.raw_pdfs_dir / doc_name
            if not pdf_file.exists():
                build_minimal_pdf(pdf_file, num_images=max(0, image_count))
            for idx in range(1, image_count + 1):
                img_path = images_dir / f"page_{idx}_img_1.png"
                build_minimal_png(img_path)
                image_paths.append(img_path)
        entry = {
            "doc_name": doc_name,
            "text_chunks": text_chunks,
            "table_chunks": table_chunks,
            "total_chunks": text_chunks + table_chunks,
            "image_count": image_count,
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "image_paths": [str(p) for p in image_paths],
        }
        self.docs[doc_name] = entry
        return dict(entry)

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        self._maybe_raise(self.raise_on_list)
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

    def get_artifact_stats(self) -> dict[str, int]:
        self._maybe_raise(self.raise_on_list)
        return {
            "total_artifacts": len(self.docs),
            "total_text_chunks": sum(int(d["text_chunks"]) for d in self.docs.values()),
            "total_table_chunks": sum(int(d["table_chunks"]) for d in self.docs.values()),
            "total_images": sum(int(d["image_count"]) for d in self.docs.values()),
        }

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        output_images_dir: Path | None = None,
        replace_existing: bool = True,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        self._maybe_raise(self.raise_on_ingest)
        src_path = Path(pdf_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"PDF not found: {src_path}")
        raw_bytes = src_path.read_bytes()
        if not raw_bytes.startswith(b"%PDF") or len(raw_bytes) < 32:
            raise ValueError(f"Invalid or corrupt PDF file: {src_path.name}")

        doc_name = src_path.name
        stem = src_path.stem
        target_images_root = Path(output_images_dir) if output_images_dir is not None else self.extracted_images_dir
        doc_images_dir = target_images_root / stem
        if replace_existing and doc_images_dir.exists():
            shutil.rmtree(doc_images_dir)

        self.ingest_calls.append(
            {
                "pdf_path": str(src_path),
                "doc_name": doc_name,
                "replace_existing": replace_existing,
            }
        )

        # Parse real page/image counts via PyMuPDF when valid so re-ingestion tests work genuinely.
        import pymupdf

        try:
            pdf_doc = pymupdf.open(str(src_path))
        except Exception as exc:
            raise ValueError(f"Corrupt PDF stream: {exc}") from exc

        total_pages = max(1, len(pdf_doc))
        extracted_paths: list[Path] = []
        text_count = 0
        table_count = 0
        try:
            for p_idx, page in enumerate(pdf_doc, start=1):
                txt = page.get_text("text") or ""
                if txt.strip():
                    text_count += 1
                if "|" in txt:
                    table_count += 1
                imgs = page.get_images(full=True)
                for i_idx, _ in enumerate(imgs, start=1):
                    out_png = doc_images_dir / f"page_{p_idx}_img_{i_idx}.png"
                    build_minimal_png(out_png)
                    extracted_paths.append(out_png)
        finally:
            pdf_doc.close()

        text_count = max(1, text_count)
        phases = (
            ("parsing", total_pages),
            ("images", max(1, len(extracted_paths))),
            ("embedding", text_count + table_count),
            ("storing", text_count + table_count),
        )
        if progress_callback is not None:
            for phase, total in phases:
                progress_callback(phase, 0, total)
                progress_callback(phase, total, total)

        dest_pdf = self.raw_pdfs_dir / doc_name
        if src_path.resolve() != dest_pdf.resolve():
            dest_pdf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dest_pdf)

        now_iso = datetime.now(timezone.utc).isoformat()
        self.docs[doc_name] = {
            "doc_name": doc_name,
            "text_chunks": text_count,
            "table_chunks": table_count,
            "total_chunks": text_count + table_count,
            "image_count": len(extracted_paths),
            "created_at": now_iso,
            "image_paths": [str(p) for p in extracted_paths],
        }
        return {
            "doc_name": doc_name,
            "text_chunks": text_count,
            "table_chunks": table_count,
            "total_chunks": text_count + table_count,
            "images": len(extracted_paths),
            "image_paths": [str(p) for p in extracted_paths],
        }

    def delete_artifact(
        self,
        doc_name: str,
        raw_pdfs_dir: Path | None = None,
        extracted_images_dir: Path | None = None,
    ) -> dict[str, Any]:
        self._maybe_raise(self.raise_on_delete)
        if not doc_name or ".." in doc_name or "/" in doc_name or "\\" in doc_name or ":" in doc_name:
            raise ValueError(f"Invalid doc_name: {doc_name!r}")

        pdfs_root = Path(raw_pdfs_dir) if raw_pdfs_dir is not None else self.raw_pdfs_dir
        imgs_root = Path(extracted_images_dir) if extracted_images_dir is not None else self.extracted_images_dir
        self.delete_calls.append(doc_name)

        existed = doc_name in self.docs
        removed = self.docs.pop(doc_name, None) or {}
        pdf_target = (pdfs_root / doc_name).resolve()
        deleted_raw_pdf = False
        if pdf_target.is_relative_to(pdfs_root.resolve()) and pdf_target.is_file():
            pdf_target.unlink()
            deleted_raw_pdf = True

        deleted_image_files = 0
        stem_dir = (imgs_root / Path(doc_name).stem).resolve()
        if stem_dir.is_relative_to(imgs_root.resolve()) and stem_dir.is_dir():
            deleted_image_files = sum(1 for p in stem_dir.rglob("*") if p.is_file())
            shutil.rmtree(stem_dir)

        total_chunks = int(removed.get("total_chunks", 0))
        image_count = int(removed.get("image_count", 0))
        return {
            "doc_name": doc_name,
            "deleted": existed,
            "deleted_chunks": total_chunks,
            "deleted_image_rows": image_count,
            "deleted_raw_pdf": deleted_raw_pdf,
            "deleted_image_files": deleted_image_files,
            "deleted_text_chunks": total_chunks,
            "deleted_images": image_count,
        }

    def search_text_and_tables(
        self, query: str, top_k: int = 5, doc_name: str | None = None
    ) -> list[dict[str, Any]]:
        self._maybe_raise(self.raise_on_search)
        self.search_calls.append({"type": "text", "query": query, "doc_name": doc_name})
        target_doc = doc_name or next(iter(self.docs), "manual_demo.pdf")
        return [
            {
                "id": 1,
                "doc_name": target_doc,
                "page_number": 2,
                "content_type": "text",
                "chunk_index": 0,
                "content": f"Technical specification excerpt for query: {query}",
                "metadata": {},
                "score": 0.92,
            }
        ][:top_k]

    def search_images_by_text(
        self, query: str, top_k: int = 3, doc_name: str | None = None
    ) -> list[dict[str, Any]]:
        self._maybe_raise(self.raise_on_search)
        self.search_calls.append({"type": "image_text", "query": query, "doc_name": doc_name})
        target_doc = doc_name or next(iter(self.docs), "manual_demo.pdf")
        doc_entry = self.docs.get(target_doc)
        if doc_entry and doc_entry.get("image_paths"):
            img_path = doc_entry["image_paths"][0]
            return [
                {
                    "id": 10,
                    "doc_name": target_doc,
                    "page_number": 1,
                    "image_filename": Path(img_path).name,
                    "image_path": img_path,
                    "description": f"Figure 1 from {target_doc}",
                    "metadata": {},
                    "score": 0.89,
                }
            ][:top_k]
        return []

    def search_images_by_photo(
        self, image_path: Path | str, top_k: int = 3, doc_name: str | None = None
    ) -> list[dict[str, Any]]:
        self._maybe_raise(self.raise_on_search)
        self.search_calls.append({"type": "photo", "image_path": str(image_path), "doc_name": doc_name})
        target_doc = doc_name or next(iter(self.docs), "manual_demo.pdf")
        doc_entry = self.docs.get(target_doc)
        img_path = (
            doc_entry["image_paths"][0]
            if doc_entry and doc_entry.get("image_paths")
            else str(self.extracted_images_dir / Path(target_doc).stem / "page_1_img_1.png")
        )
        return [
            {
                "id": 11,
                "doc_name": target_doc,
                "page_number": 1,
                "image_filename": Path(img_path).name,
                "image_path": img_path,
                "description": f"CLIP visual match for {Path(image_path).name}",
                "metadata": {},
                "score": 0.94,
            }
        ][:top_k]


class FakeStreamHarness:
    """Contract-compliant stream_maintidoc / ask_maintidoc double for AppTest E2E tests."""

    def __init__(self, vector_store: FakeE2EVectorStore | None = None) -> None:
        self.vector_store = vector_store
        self.tokens: list[str] = [
            "Verification procedure: ",
            "check pressure valve [manual_demo.pdf, p. 2, text]. ",
            "Consigne de securite : lecture seule, validation par un technicien qualifie requise.",
        ]
        self.sources: list[dict[str, Any]] = [
            {
                "doc_name": "manual_demo.pdf",
                "page_number": 2,
                "content_type": "text",
                "content": "Inspect pressure relief valve and verify 12 bar threshold.",
                "score": 0.92,
            }
        ]
        self.retrieved_images: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = [{"name": "search_text_and_tables", "args": {"query": "valve"}}]
        self.status_events: list[tuple[str, str]] = [
            ("searching", "Recherche documentaire en cours"),
            ("generating", "Redaction de la reponse"),
        ]
        self.raise_before_stream: Exception | str | None = None
        self.raise_mid_stream_after: int | None = None
        self.raise_mid_stream_exc: Exception | str | None = None
        self.calls: list[dict[str, Any]] = []

    def _raise_spec(self, spec: Exception | str) -> None:
        if spec == "ollama":
            _raise_ollama_unavailable()
        if spec == "db":
            _raise_db_unavailable()
        if isinstance(spec, Exception):
            raise spec
        raise RuntimeError(str(spec))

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
        resolved_img = image_path or uploaded_image_path
        self.calls.append(
            {
                "question": question,
                "image_path": str(resolved_img) if resolved_img is not None else None,
                "chat_history": list(chat_history or []),
                "has_status_callback": status_callback is not None,
            }
        )
        if self.raise_before_stream is not None:
            self._raise_spec(self.raise_before_stream)

        if status_callback is not None:
            for stage, label in self.status_events:
                status_callback(stage, label)

        images_out = list(self.retrieved_images)
        if not images_out and self.vector_store is not None and resolved_img is not None:
            images_out = self.vector_store.search_images_by_photo(resolved_img)

        result_dict: dict[str, Any] = {
            "answer": "",
            "sources": list(self.sources),
            "retrieved_images": images_out,
            "tool_calls": list(self.tool_calls),
        }

        def _gen() -> Generator[str, None, None]:
            collected: list[str] = []
            for idx, tok in enumerate(self.tokens):
                if self.raise_mid_stream_after is not None and idx >= self.raise_mid_stream_after:
                    if self.raise_mid_stream_exc is not None:
                        self._raise_spec(self.raise_mid_stream_exc)
                    _raise_ollama_unavailable("Mid-stream Ollama disconnect")
                collected.append(tok)
                result_dict["answer"] = "".join(collected)
                yield tok

        return {"stream": _gen(), "result": result_dict}

    def ask_maintidoc(
        self,
        question: str,
        *,
        uploaded_image_path: str | Path | None = None,
        image_path: str | Path | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        vector_store: Any | None = None,
        llm: Any | None = None,
    ) -> dict[str, Any]:
        ret = self.stream_maintidoc(
            question,
            image_path=image_path or uploaded_image_path,
            chat_history=chat_history,
            vector_store=vector_store,
            llm=llm,
        )
        text, result = consume_stream_result(ret)
        result["answer"] = text
        return result


class FakeToolCallingStreamingLLM:
    """Mock ChatOllama supporting bind_tools(), invoke(), and .stream()."""

    def __init__(
        self,
        *,
        invoke_responses: list[AIMessage] | None = None,
        stream_chunks: list[str] | None = None,
        raise_on_invoke: Exception | None = None,
        raise_on_stream_after: int | None = None,
        raise_on_stream_exc: Exception | None = None,
    ) -> None:
        self._invoke_responses = list(invoke_responses or [AIMessage(content="Ready.")])
        self._stream_chunks = list(stream_chunks or ["Diagnostic ", "complete."])
        self.raise_on_invoke = raise_on_invoke
        self.raise_on_stream_after = raise_on_stream_after
        self.raise_on_stream_exc = raise_on_stream_exc
        self.bound_tool_names: list[str] = []
        self.invoke_calls: list[list[Any]] = []
        self.stream_calls: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> "FakeToolCallingStreamingLLM":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invoke_calls.append(list(messages))
        if self.raise_on_invoke is not None:
            raise self.raise_on_invoke
        idx = min(len(self.invoke_calls) - 1, len(self._invoke_responses) - 1)
        return self._invoke_responses[idx]

    def stream(self, messages: list[Any]) -> Generator[AIMessageChunk, None, None]:
        self.stream_calls.append(list(messages))
        for idx, chunk in enumerate(self._stream_chunks):
            if self.raise_on_stream_after is not None and idx >= self.raise_on_stream_after:
                if self.raise_on_stream_exc is not None:
                    raise self.raise_on_stream_exc
                raise ConnectionError("[WinError 10061] Ollama stream interrupted")
            yield AIMessageChunk(content=chunk)
