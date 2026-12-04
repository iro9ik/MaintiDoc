"""MaintiDoc Streamlit application shell and session state controller."""

from __future__ import annotations

import io
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.rag_agent import stream_maintidoc
from src.config import (
    CHAT_HISTORY_DIR,
    EXTRACTED_IMAGES_DIR,
    MAX_IMAGE_UPLOAD_BYTES,
    RAW_PDFS_DIR,
    TMP_UPLOADS_DIR,
    ensure_directories,
    redact_sensitive_text,
)
from src.ingestion.vector_store import MaintiDocVectorStore, ServiceUnavailableError
from src.session_manager import DEFAULT_SESSION_TITLE, SessionStore
from src.ui_components import (
    ALLOWED_CHAT_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    DEFAULT_STARTER_PROMPTS,
    inject_global_styles,
    render_artifacts_page,
    render_chat_messages,
    render_citations,
    render_connectors_page,
    render_empty_chat_state,
    render_floating_attachment_pill,
    render_image_gallery,
    render_inline_alert,
    render_progress_ring,
    render_service_error_notice,
    render_tickets_page,
    validate_pdf_upload,
)

_VALID_PAGES = frozenset({"chat", "artifacts", "tickets", "connectors"})
_PHASE_WEIGHTS = {
    "parsing": (0.0, 0.25, "Parsing PDF"),
    "images": (0.25, 0.50, "Extracting diagrams"),
    "embedding": (0.50, 0.85, "Generating embeddings"),
    "storing": (0.85, 1.0, "Storing index"),
}


@st.cache_resource
def get_vector_store() -> MaintiDocVectorStore:
    """Return a cached MaintiDocVectorStore instance."""
    return MaintiDocVectorStore()


def get_session_manager() -> SessionStore:
    """Return a SessionStore bound to CHAT_HISTORY_DIR."""
    return SessionStore(CHAT_HISTORY_DIR)


stream_maintidoc_fn = stream_maintidoc


def _truncate_sidebar_label(title: str, max_len: int = 45) -> str:
    cleaned = " ".join(str(title or "").split()) or DEFAULT_SESSION_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _is_session_visible(session: dict[str, Any]) -> bool:
    if bool(session.get("pinned", False)):
        return True
    if session.get("messages"):
        return True
    title = str(session.get("title") or "").strip()
    return bool(title and title != DEFAULT_SESSION_TITLE)


def _is_empty_untitled_session(session: dict[str, Any] | None) -> bool:
    if not session:
        return False
    return (
        not session.get("messages")
        and not bool(session.get("pinned", False))
        and str(session.get("title") or "") == DEFAULT_SESSION_TITLE
    )


def _ensure_active_session(session_store: SessionStore) -> dict[str, Any]:
    sid = st.session_state.get("current_session_id")
    if isinstance(sid, str) and sid:
        try:
            loaded = session_store.load_session(sid)
            if loaded is not None:
                return loaded
        except ValueError:
            pass
    created = session_store.create_session()
    st.session_state["current_session_id"] = created["id"]
    return created


def _init_session_state(session_store: SessionStore) -> dict[str, Any]:
    active_page = str(st.session_state.get("active_page") or "chat").lower()
    if active_page not in _VALID_PAGES:
        active_page = "chat"
    st.session_state["active_page"] = active_page

    st.session_state["is_generating"] = bool(st.session_state.get("is_generating", False))

    raw_sort = str(st.session_state.get("history_sort", "recent")).lower()
    st.session_state["history_sort"] = "old" if raw_sort == "old" else "recent"

    if active_page != "artifacts":
        st.session_state["pending_delete_doc"] = None
    else:
        st.session_state.setdefault("pending_delete_doc", None)

    st.session_state.setdefault("pending_turn", None)
    st.session_state.setdefault("flash_error", None)
    st.session_state.setdefault("last_ingested_artifact_sig", None)

    return _ensure_active_session(session_store)


def _on_history_sort_change() -> None:
    selected = st.session_state.get("history_sort_select", "Recent")
    st.session_state["history_sort"] = "old" if selected == "Old" else "recent"


def _render_session_rows(
    sessions: list[dict[str, Any]],
    *,
    session_store: SessionStore,
    pinned_section: bool,
    is_generating: bool,
) -> None:
    if not sessions:
        st.caption("No pinned conversations." if pinned_section else "No conversation history.")
        return

    for sess in sessions:
        sid = str(sess["id"])
        label = _truncate_sidebar_label(str(sess.get("title") or DEFAULT_SESSION_TITLE))
        if st.button(
            label,
            key=f"session_select_{sid}",
            disabled=is_generating,
            width="stretch",
        ):
            st.session_state["current_session_id"] = sid
            st.session_state["active_page"] = "chat"
            st.session_state["pending_delete_doc"] = None
            st.rerun()

        col_pin, col_del = st.columns(2)
        with col_pin:
            pin_label = "Unpin" if pinned_section else "Pin"
            pin_key = f"session_unpin_{sid}" if pinned_section else f"session_pin_{sid}"
            if st.button(
                pin_label,
                key=pin_key,
                disabled=is_generating,
                width="stretch",
            ):
                session_store.toggle_pin(sid)
                st.rerun()
        with col_del:
            if st.button(
                "Delete",
                key=f"session_del_{sid}",
                disabled=is_generating,
                width="stretch",
            ):
                session_store.delete_session(sid)
                if st.session_state.get("current_session_id") == sid:
                    fresh = session_store.create_session()
                    st.session_state["current_session_id"] = fresh["id"]
                    st.session_state["active_page"] = "chat"
                    st.session_state["pending_turn"] = None
                st.rerun()


def render_sidebar(session_store: SessionStore) -> None:
    """Render top navigation buttons, Pinned conversations, and History list."""
    is_generating = bool(st.session_state.get("is_generating", False))

    with st.sidebar:
        if st.button(
            "New chat",
            key="nav_new_chat",
            disabled=is_generating,
            width="stretch",
        ):
            st.session_state["pending_delete_doc"] = None
            current = _ensure_active_session(session_store)
            if not _is_empty_untitled_session(current):
                fresh = session_store.create_session()
                st.session_state["current_session_id"] = fresh["id"]
            st.session_state["active_page"] = "chat"
            st.rerun()

        if st.button(
            "Artifacts",
            key="nav_artifacts",
            disabled=is_generating,
            width="stretch",
        ):
            st.session_state["pending_delete_doc"] = None
            st.session_state["active_page"] = "artifacts"
            st.rerun()

        if st.button(
            "Tickets",
            key="nav_tickets",
            disabled=is_generating,
            width="stretch",
        ):
            st.session_state["pending_delete_doc"] = None
            st.session_state["active_page"] = "tickets"
            st.rerun()

        if st.button(
            "Connectors",
            key="nav_connectors",
            disabled=is_generating,
            width="stretch",
        ):
            st.session_state["pending_delete_doc"] = None
            st.session_state["active_page"] = "connectors"
            st.rerun()

        st.divider()

        norm_sort = (
            "old"
            if str(st.session_state.get("history_sort", "recent")).lower() == "old"
            else "recent"
        )
        st.session_state["history_sort"] = norm_sort
        sort_order: Any = "old" if norm_sort == "old" else "recent"

        st.subheader("Pinned")
        pinned_list = [
            s
            for s in session_store.list_sessions(pinned=True, sort_order=sort_order)
            if _is_session_visible(s)
        ]
        _render_session_rows(
            pinned_list,
            session_store=session_store,
            pinned_section=True,
            is_generating=is_generating,
        )

        st.subheader("History")
        expected_select = "Old" if norm_sort == "old" else "Recent"
        if st.session_state.get("history_sort_select") != expected_select:
            st.session_state["history_sort_select"] = expected_select

        st.selectbox(
            "Sort history",
            options=["Recent", "Old"],
            label_visibility="collapsed",
            key="history_sort_select",
            on_change=_on_history_sort_change,
            disabled=is_generating,
        )

        history_list = [
            s
            for s in session_store.list_sessions(pinned=False, sort_order=sort_order)
            if _is_session_visible(s)
        ]
        _render_session_rows(
            history_list,
            session_store=session_store,
            pinned_section=False,
            is_generating=is_generating,
        )


def _compute_phase_progress(
    phase: str, done: int, total: int, start_time: float
) -> tuple[float, str, float | None]:
    start_w, end_w, label = _PHASE_WEIGHTS.get(phase, (0.0, 1.0, phase.capitalize()))
    ratio = min(1.0, max(0.0, done / max(1, total)))
    overall = start_w + (end_w - start_w) * ratio
    elapsed = max(0.0, time.monotonic() - start_time)
    eta: float | None = None
    if overall > 0.05 and overall < 0.99:
        eta = elapsed * (1.0 - overall) / overall
    return overall, label, eta


def _handle_artifacts_upload_ingest(
    store: MaintiDocVectorStore, uploaded_file: Any, progress_placeholder: Any
) -> bool:
    raw_bytes = bytes(uploaded_file.getbuffer())
    safe_name = Path(str(uploaded_file.name or "")).name
    valid, detail = validate_pdf_upload(safe_name, raw_bytes)
    if not valid:
        render_inline_alert(detail)
        return False

    RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
    raw_root = RAW_PDFS_DIR.resolve()
    target_path = (raw_root / safe_name).resolve()
    if not target_path.is_relative_to(raw_root) or target_path == raw_root:
        render_inline_alert("Invalid PDF destination path.")
        return False

    target_path.write_bytes(raw_bytes)
    start_ts = time.monotonic()

    def _on_progress(phase: str, done: int, total: int) -> None:
        overall, label, eta = _compute_phase_progress(phase, done, total, start_ts)
        with progress_placeholder.container():
            render_progress_ring(
                overall,
                label,
                done,
                total,
                eta_seconds=eta,
                compact=False,
            )

    try:
        st.session_state["is_generating"] = True
        store.ingest_pdf(
            target_path,
            output_images_dir=EXTRACTED_IMAGES_DIR,
            replace_existing=True,
            progress_callback=_on_progress,
        )
        return True
    except ServiceUnavailableError as exc:
        render_service_error_notice(exc.service)
        return False
    except ValueError as exc:
        render_inline_alert(redact_sensitive_text(str(exc)))
        return False
    finally:
        st.session_state["is_generating"] = False
        progress_placeholder.empty()


def _validate_and_stage_turn(raw_text: str, files: list[Any]) -> dict[str, Any] | None:
    prompt_text = raw_text.strip()
    image_path: str | None = None
    pdf_path: str | None = None
    attachments: list[dict[str, Any]] = []
    thumb_bytes: bytes | None = None

    for uploaded in files[:1]:
        safe_name = Path(str(getattr(uploaded, "name", "") or "")).name
        if not safe_name:
            st.session_state["flash_error"] = "Invalid attachment filename."
            return None

        raw_bytes = bytes(uploaded.getbuffer())
        ext = Path(safe_name).suffix.lower().lstrip(".")

        if ext == "pdf":
            valid, detail = validate_pdf_upload(safe_name, raw_bytes)
            if not valid:
                st.session_state["flash_error"] = detail
                return None

            RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
            raw_root = RAW_PDFS_DIR.resolve()
            target_pdf = (raw_root / safe_name).resolve()
            if not target_pdf.is_relative_to(raw_root) or target_pdf == raw_root:
                st.session_state["flash_error"] = "Invalid PDF destination path."
                return None

            target_pdf.write_bytes(raw_bytes)
            pdf_path = str(target_pdf)
            attachments.append(
                {"name": safe_name, "type": "pdf", "path": str(target_pdf)}
            )
            if not prompt_text:
                prompt_text = (
                    "Summarize the key maintenance procedures and specifications "
                    "in this document."
                )

        elif ext in ALLOWED_IMAGE_EXTENSIONS:
            if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
                max_mb = max(1, MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024))
                st.session_state["flash_error"] = (
                    f"Image exceeds the {max_mb} MB upload limit."
                )
                return None
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.verify()
            except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError):
                st.session_state["flash_error"] = (
                    f"Invalid or corrupt image file: {safe_name}."
                )
                return None

            TMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            tmp_root = TMP_UPLOADS_DIR.resolve()
            staged_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
            staged_path = (tmp_root / staged_name).resolve()
            if not staged_path.is_relative_to(tmp_root) or staged_path == tmp_root:
                st.session_state["flash_error"] = "Invalid image staging path."
                return None

            staged_path.write_bytes(raw_bytes)
            image_path = str(staged_path)
            thumb_bytes = raw_bytes
            attachments.append(
                {"name": safe_name, "type": "image", "path": str(staged_path)}
            )
            if not prompt_text:
                prompt_text = (
                    "Identifie l'équipement ou le schéma correspondant à cette photo "
                    "dans la documentation."
                )
        else:
            st.session_state["flash_error"] = f"Unsupported attachment type: {safe_name}."
            return None

    return {
        "question": prompt_text,
        "image_path": image_path,
        "pdf_path": pdf_path,
        "attachments": attachments,
        "thumb_bytes": thumb_bytes,
    }


def _execute_pending_turn(
    pending: dict[str, Any],
    *,
    session: dict[str, Any],
    session_store: SessionStore,
    store: MaintiDocVectorStore,
    pill_slot: Any,
) -> None:
    sid = str(session["id"])
    prior_history = list(session.get("messages") or [])
    session = session_store.append_message(
        sid,
        "user",
        str(pending["question"]),
        attachments=list(pending.get("attachments") or []),
    )
    render_chat_messages([session["messages"][-1]])

    with st.chat_message("assistant"):
        status_slot = st.empty()
        ingest_failed = False

        pdf_path = pending.get("pdf_path")
        if pdf_path:
            pdf_name = Path(str(pdf_path)).name
            start_ts = time.monotonic()

            def _pdf_progress(phase: str, done: int, total: int) -> None:
                overall, label, eta = _compute_phase_progress(
                    phase, done, total, start_ts
                )
                with pill_slot.container():
                    render_floating_attachment_pill(
                        pdf_name,
                        overall,
                        label,
                        thumbnail_bytes=None,
                        eta_seconds=eta,
                    )

            try:
                _pdf_progress("parsing", 0, 1)
                store.ingest_pdf(
                    pdf_path,
                    output_images_dir=EXTRACTED_IMAGES_DIR,
                    replace_existing=True,
                    progress_callback=_pdf_progress,
                )
                pill_slot.empty()
            except ServiceUnavailableError as exc:
                pill_slot.empty()
                status_slot.empty()
                render_service_error_notice(exc.service)
                session_store.append_message(
                    sid, "assistant", "", error_service=exc.service
                )
                ingest_failed = True
            except ValueError as exc:
                pill_slot.empty()
                status_slot.empty()
                safe_msg = redact_sensitive_text(str(exc))
                render_inline_alert(safe_msg)
                session_store.append_message(
                    sid,
                    "assistant",
                    "Unable to process the uploaded PDF.",
                    error_service=None,
                )
                ingest_failed = True

        if not ingest_failed:
            image_path = pending.get("image_path")
            thumb_bytes = pending.get("thumb_bytes")
            img_name = (
                Path(str(image_path)).name
                if image_path
                else (
                    str((pending.get("attachments") or [{}])[0].get("name") or "")
                )
            )

            def _status_cb(stage: str, detail: str) -> None:
                if image_path:
                    pct = 0.45 if stage == "clip" else (0.8 if stage == "generating" else 0.25)
                    with pill_slot.container():
                        render_floating_attachment_pill(
                            img_name or "image",
                            pct,
                            detail,
                            thumbnail_bytes=thumb_bytes,
                        )
                else:
                    status_slot.caption(detail)

            streamed_chunks: list[str] = []
            ret: dict[str, Any] = {}
            try:
                if image_path:
                    _status_cb("clip", "Matching CLIP diagram")
                ret = stream_maintidoc_fn(
                    str(pending["question"]),
                    image_path=image_path,
                    chat_history=prior_history,
                    vector_store=store,
                    status_callback=_status_cb,
                    allowed_image_roots=[TMP_UPLOADS_DIR, EXTRACTED_IMAGES_DIR],
                )

                def _tee_stream() -> Iterator[str]:
                    for chunk in ret["stream"]:
                        text_chunk = str(chunk)
                        if text_chunk:
                            streamed_chunks.append(text_chunk)
                            yield text_chunk

                st.write_stream(_tee_stream())
                pill_slot.empty()
                status_slot.empty()

                result = dict(ret.get("result") or {})
                full_answer = "".join(streamed_chunks) or str(result.get("answer") or "")
                sources = list(result.get("sources") or [])
                retrieved_images = list(result.get("retrieved_images") or [])
                render_citations(sources)
                render_image_gallery(retrieved_images)
                session_store.append_message(
                    sid,
                    "assistant",
                    full_answer,
                    citations=sources,
                    images=retrieved_images,
                    error_service=None,
                )
            except ServiceUnavailableError as exc:
                pill_slot.empty()
                status_slot.empty()
                partial_answer = "".join(streamed_chunks) or str(
                    (ret.get("result") or {}).get("answer") or ""
                )
                render_service_error_notice(exc.service)
                session_store.append_message(
                    sid,
                    "assistant",
                    partial_answer,
                    error_service=exc.service,
                )


def _render_chat_workspace(
    session: dict[str, Any],
    session_store: SessionStore,
    store: MaintiDocVectorStore,
) -> None:
    is_generating = bool(st.session_state.get("is_generating", False))
    pending_turn = st.session_state.get("pending_turn")

    if len(session.get("messages") or []) == 0 and pending_turn is None:
        clicked_chip = render_empty_chat_state(
            DEFAULT_STARTER_PROMPTS, disabled=is_generating
        )
    else:
        clicked_chip = None
        render_chat_messages(list(session.get("messages") or []))

    pill_slot = st.empty()

    if st.session_state.get("flash_error"):
        render_inline_alert(str(st.session_state["flash_error"]))
        st.session_state["flash_error"] = None

    chat_val = st.chat_input(
        "Ask a technical question or attach a PDF or photo",
        key="maintidoc_chat_input",
        accept_file=True,
        file_type=ALLOWED_CHAT_EXTENSIONS,
        accept_audio=False,
        disabled=is_generating,
        submit_mode="disable",
    )

    if not is_generating and pending_turn is None and (clicked_chip or chat_val is not None):
        raw_text = (
            clicked_chip
            if clicked_chip
            else str(getattr(chat_val, "text", chat_val) or "")
        )
        files = list(getattr(chat_val, "files", None) or []) if chat_val is not None else []
        if raw_text.strip() or files:
            staged_turn = _validate_and_stage_turn(raw_text, files)
            if staged_turn is None:
                st.rerun()
            st.session_state["pending_turn"] = staged_turn
            st.session_state["is_generating"] = True
            st.rerun()

    if st.session_state.get("pending_turn") is not None:
        should_rerun = False
        try:
            _execute_pending_turn(
                st.session_state["pending_turn"],
                session=session,
                session_store=session_store,
                store=store,
                pill_slot=pill_slot,
            )
            should_rerun = True
        finally:
            st.session_state["is_generating"] = False
            st.session_state["pending_turn"] = None
        if should_rerun:
            st.rerun()


def main() -> None:
    """Configure and render the MaintiDoc Streamlit application."""
    st.set_page_config(
        page_title="MaintiDoc",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_styles()
    ensure_directories()

    store = get_vector_store()
    session_store = get_session_manager()
    current_session = _init_session_state(session_store)

    render_sidebar(session_store)

    active_page = st.session_state["active_page"]
    is_generating = bool(st.session_state.get("is_generating", False))

    if active_page == "artifacts":
        render_artifacts_page(
            store,
            is_generating=is_generating,
            on_upload_ingest=lambda f, slot: _handle_artifacts_upload_ingest(
                store, f, slot
            ),
            on_confirm_delete=lambda doc: store.delete_artifact(
                doc,
                raw_pdfs_dir=RAW_PDFS_DIR,
                extracted_images_dir=EXTRACTED_IMAGES_DIR,
            ),
        )
    elif active_page == "tickets":
        render_tickets_page()
    elif active_page == "connectors":
        render_connectors_page()
    else:
        _render_chat_workspace(current_session, session_store, store)


if __name__ == "__main__":
    main()
