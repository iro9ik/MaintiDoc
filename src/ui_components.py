"""Presentation components, CSS styling, and safe rendering helpers for MaintiDoc."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.config import (
    EXTRACTED_IMAGES_DIR,
    MAX_PDF_UPLOAD_BYTES,
    PROJECT_ROOT,
    RAW_PDFS_DIR,
    TMP_UPLOADS_DIR,
    redact_sensitive_text,
)
from src.ingestion.vector_store import ServiceUnavailableError, _validate_doc_name

ALLOWED_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
ALLOWED_CHAT_EXTENSIONS = ["pdf", "png", "jpg", "jpeg", "webp"]
DEFAULT_STARTER_PROMPTS: list[str] = [
    "Summarize the architecture and diagrams in the manual",
    "List key maintenance procedures and operating limits",
    "Check component specifications and parameter tables",
]

_GLOBAL_CSS = """
<style>
.stDeployButton,
.stAppDeployButton,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
footer,
#MainMenu,
[data-testid="stMainMenu"],
[data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
}

[data-testid="stToolbar"] {
    visibility: hidden !important;
    pointer-events: none !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    pointer-events: auto !important;
}

header,
[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {
    max-width: 780px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
}

[data-testid="stMainBlockContainer"] {
    transition: none !important;
}

[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stMetricValue"] {
    font-weight: 600 !important;
}

[data-testid="stAppViewContainer"] button,
[data-testid="stDialog"] button {
    box-shadow: none;
    transition: border-color 150ms ease-out, background-color 150ms ease-out, color 150ms ease-out !important;
}

[data-testid="stAppViewContainer"] button:hover,
[data-testid="stAppViewContainer"] button:active,
[data-testid="stAppViewContainer"] button:focus,
[data-testid="stAppViewContainer"] button:focus-visible {
    box-shadow: none;
}

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
[data-testid="stExpander"] {
    box-shadow: none;
    border-color: #2e323d !important;
}

[data-testid="stChatInput"] {
    border-radius: 28px !important;
    background-color: #181a21 !important;
    border: 1px solid #2e323d !important;
    box-shadow: none;
    transition: border-color 150ms ease-out, background-color 150ms ease-out !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    border-radius: 28px !important;
    background-color: #181a21 !important;
    border-color: #2e323d !important;
    outline: none !important;
    box-shadow: none;
}

[data-testid="stChatInput"]:focus-within,
[data-testid="stChatInput"]:focus-within > div,
[data-testid="stChatInput"]:focus-within [data-baseweb="textarea"],
[data-testid="stChatInput"]:focus-within [data-baseweb="base-input"],
[data-testid="stChatInputTextArea"]:focus,
[data-testid="stChatInputTextArea"]:focus-visible {
    border-color: #5a5f70 !important;
    outline: none !important;
    box-shadow: none;
}

[data-testid="stChatInputSubmitButton"] {
    background-color: #7c6af2 !important;
    color: #eceef2 !important;
    border-radius: 9999px !important;
    border: none !important;
    box-shadow: none;
}

[data-testid="stChatInputSubmitButton"]:disabled {
    background-color: #262932 !important;
    color: #6f7687 !important;
}

[data-testid="stChatInputMicButton"] {
    display: none !important;
}

[data-testid="stChatMessageAvatarUser"] {
    display: none !important;
}

[data-testid="stChatMessage"] {
    box-shadow: none;
    transition: none !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: auto !important;
    width: fit-content !important;
    max-width: 75% !important;
    background-color: #20232b !important;
    border: 1px solid #2e323d !important;
    border-radius: 16px !important;
    padding: 12px 16px !important;
    box-shadow: none;
}

[data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 8px 0 !important;
    box-shadow: none;
}
</style>
"""


def inject_global_styles() -> None:
    """Inject MaintiDoc minimalist dark CSS rules into the Streamlit page."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


def _clamp_progress_parts(
    progress: float, completed: int, total: int
) -> tuple[float, int, int]:
    try:
        clamped_progress = float(progress)
    except (TypeError, ValueError):
        clamped_progress = 0.0
    if not math.isfinite(clamped_progress):
        clamped_progress = 0.0
    clamped_progress = max(0.0, min(1.0, clamped_progress))

    try:
        safe_completed = max(0, int(completed))
    except (TypeError, ValueError):
        safe_completed = 0
    try:
        safe_total = max(0, int(total))
    except (TypeError, ValueError):
        safe_total = 0
    return clamped_progress, safe_completed, safe_total


def _svg_ring_markup(progress: float, *, compact: bool) -> str:
    radius = 14 if compact else 22
    size = 36 if compact else 56
    center = size // 2
    stroke_width = 3 if compact else 4
    circumference = 2.0 * math.pi * radius
    offset = circumference * (1.0 - progress)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        'role="img" aria-label="Progress" style="flex-shrink:0;display:block;">'
        f'<circle cx="{center}" cy="{center}" r="{radius}" fill="none" '
        f'stroke="#2a2d36" stroke-width="{stroke_width}" />'
        f'<circle cx="{center}" cy="{center}" r="{radius}" fill="none" '
        f'stroke="#eceef2" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 {center} {center})" />'
        "</svg>"
    )


def _format_eta_fragment(eta_seconds: float | None) -> str:
    if eta_seconds is None:
        return ""
    try:
        eta_val = float(eta_seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(eta_val) or eta_val <= 0:
        return ""
    rounded = max(1, int(round(eta_val))) if eta_val >= 0.5 else 0
    if rounded <= 0:
        return ""
    return f"{rounded}s"


def render_progress_ring(
    progress: float,
    phase: str,
    completed: int,
    total: int,
    eta_seconds: float | None = None,
    *,
    compact: bool = False,
) -> None:
    """Render a monochrome SVG circular progress ring with escaped phase text and counts."""
    clamped_progress, safe_completed, safe_total = _clamp_progress_parts(
        progress, completed, total
    )
    safe_phase = html.escape(str(phase or "Processing"))
    svg = _svg_ring_markup(clamped_progress, compact=compact)
    eta_txt = _format_eta_fragment(eta_seconds)
    counts_txt = f"{safe_completed} / {safe_total}"
    meta_txt = f"{counts_txt} ({eta_txt})" if eta_txt else counts_txt
    padding = "8px 12px" if compact else "12px 16px"

    markup = (
        f'<div style="display:flex;align-items:center;gap:12px;padding:{padding};'
        'background-color:#16181e;border:1px solid #2e323d;border-radius:12px;">'
        f"{svg}"
        '<div style="display:flex;flex-direction:column;gap:2px;min-width:0;">'
        f'<span style="font-size:14px;font-weight:500;color:#eceef2;">{safe_phase}</span>'
        f'<span style="font-size:12px;color:#9aa1b2;">{html.escape(meta_txt)}</span>'
        "</div></div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def _encode_valid_thumbnail_data_uri(thumbnail_bytes: bytes | None) -> str | None:
    if not thumbnail_bytes:
        return None
    try:
        with Image.open(io.BytesIO(thumbnail_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(thumbnail_bytes)) as img_fmt:
            fmt = (img_fmt.format or "PNG").lower()
            if fmt not in ("png", "jpeg", "jpg", "webp"):
                out_buf = io.BytesIO()
                img_fmt.convert("RGB").save(out_buf, format="PNG")
                raw = out_buf.getvalue()
                mime = "image/png"
            else:
                raw = thumbnail_bytes
                mime = "image/jpeg" if fmt == "jpg" else f"image/{fmt}"
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError):
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_floating_attachment_pill(
    filename: str,
    progress: float,
    phase: str,
    *,
    thumbnail_bytes: bytes | None = None,
    eta_seconds: float | None = None,
) -> None:
    """Render a compact attachment status pill above the prompt bar."""
    clamped_progress, _, _ = _clamp_progress_parts(progress, 0, 1)
    safe_name = html.escape(Path(str(filename or "attachment")).name)
    safe_phase = html.escape(str(phase or "Processing"))
    eta_txt = _format_eta_fragment(eta_seconds)
    status_txt = f"{safe_phase} ({eta_txt})" if eta_txt else safe_phase
    svg = _svg_ring_markup(clamped_progress, compact=True)

    thumb_uri = _encode_valid_thumbnail_data_uri(thumbnail_bytes)
    thumb_html = ""
    if thumb_uri is not None:
        thumb_html = (
            f'<img src="{thumb_uri}" alt="{safe_name}" '
            'style="width:32px;height:32px;object-fit:cover;border-radius:8px;flex-shrink:0;" />'
        )

    markup = (
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;'
        'padding:8px 12px;margin-bottom:8px;background-color:#16181e;'
        'border:1px solid #2e323d;border-radius:16px;">'
        '<div style="display:flex;align-items:center;gap:12px;min-width:0;">'
        f"{thumb_html}"
        '<div style="display:flex;flex-direction:column;gap:2px;min-width:0;">'
        f'<span style="font-size:13px;font-weight:500;color:#eceef2;'
        f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{safe_name}</span>'
        f'<span style="font-size:12px;color:#9aa1b2;">{status_txt}</span>'
        "</div></div>"
        f"{svg}"
        "</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_empty_chat_state(
    starter_prompts: list[str], *, disabled: bool = False
) -> str | None:
    """Render the centered empty chat greeting and clickable starter chips."""
    st.markdown('<div style="padding-top:48px;"></div>', unsafe_allow_html=True)
    st.title("MaintiDoc")
    st.caption("Search indexed maintenance manuals, tables, and diagrams.")

    prompts = list(starter_prompts[:3])
    if not prompts:
        return None

    clicked: str | None = None
    cols = st.columns(len(prompts))
    for idx, (col, prompt_text) in enumerate(zip(cols, prompts)):
        with col:
            if st.button(
                prompt_text,
                key=f"starter_chip_{idx}",
                disabled=disabled,
                width="stretch",
            ):
                clicked = prompt_text
    return clicked


def render_citations(sources: list[dict[str, Any]]) -> None:
    """Render retrieved text/table citations inside collapsed expanders."""
    if not sources:
        return

    for src in sources:
        if not isinstance(src, dict):
            continue
        doc_name = str(src.get("doc_name") or "Unknown document")
        page_number = src.get("page_number", "?")
        content_type = str(src.get("content_type") or "text")
        snippet = src.get("snippet") or src.get("content") or ""
        score = src.get("score")

        label = f"{doc_name}, page {page_number}, {content_type}"
        with st.expander(label, expanded=False):
            if isinstance(score, (int, float)):
                st.caption(f"Score: {float(score):.3f}")
            if snippet:
                st.text(str(snippet))
            else:
                st.caption("No excerpt available.")


def _resolve_allowed_image_path(raw_path: Any) -> Path | None:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    try:
        candidate = (p if p.is_absolute() else (PROJECT_ROOT / p)).resolve()
        extracted_root = EXTRACTED_IMAGES_DIR.resolve()
        tmp_root = TMP_UPLOADS_DIR.resolve()
    except OSError:
        return None

    if not candidate.is_file():
        return None
    if not (candidate.is_relative_to(extracted_root) or candidate.is_relative_to(tmp_root)):
        return None
    return candidate


def render_image_gallery(retrieved_images: list[dict[str, Any]]) -> None:
    """Render validated diagram previews up to 3 columns per row."""
    if not retrieved_images:
        return

    valid_items: list[tuple[Path, dict[str, Any]]] = []
    seen_paths: set[Path] = set()
    for item in retrieved_images:
        if not isinstance(item, dict):
            continue
        resolved = _resolve_allowed_image_path(item.get("image_path"))
        if resolved is None or resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        valid_items.append((resolved, item))

    if not valid_items:
        return

    cols_per_row = min(3, len(valid_items))
    for start in range(0, len(valid_items), cols_per_row):
        batch = valid_items[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (img_path, item) in zip(cols, batch):
            filename = str(item.get("image_filename") or img_path.name)
            page_number = item.get("page_number", "?")
            doc_name = str(item.get("doc_name") or "")
            description = str(item.get("description") or "")

            caption_parts = [doc_name, filename, f"page {page_number}"]
            caption = ", ".join(part for part in caption_parts if part)
            with col:
                st.image(str(img_path), caption=caption, width="stretch")
                if description:
                    with st.expander("Description", expanded=False):
                        st.text(description)


def render_inline_alert(message: str) -> None:
    """Render a plain, redacted inline notice inside role=alert with zero exclamation marks."""
    safe_text = html.escape(redact_sensitive_text(message).replace("!", "."))
    markup = (
        '<div role="alert" style="padding:12px 16px;margin:8px 0;'
        "background-color:#16181e;border:1px solid #2e323d;"
        'border-radius:12px;color:#eceef2;font-size:14px;">'
        f"{safe_text}</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_service_error_notice(service_name: str) -> None:
    """Render an inline service-unavailable notice without leaking credentials or stack traces."""
    clean_service = redact_sensitive_text(str(service_name or "")).strip()
    lowered = clean_service.lower()
    if lowered == "postgresql" or "postgres" in lowered or "docker" in lowered:
        message = (
            "PostgreSQL service (Docker) is unreachable. "
            "Start the container and retry."
        )
    elif lowered == "ollama" or "ollama" in lowered:
        message = "Ollama service is unreachable. Start Ollama and retry."
    else:
        safe_label = clean_service or "Required"
        message = f"{safe_label} service is unreachable. Check the service and retry."
    render_inline_alert(message)


def render_chat_messages(messages: list[dict[str, Any]]) -> None:
    """Render persisted user and assistant chat messages in chronological order."""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "user":
            with st.chat_message("user"):
                for att in msg.get("attachments") or []:
                    if not isinstance(att, dict):
                        continue
                    att_type = str(att.get("type") or "")
                    att_name = str(att.get("name") or "")
                    att_path = att.get("path")
                    if att_type == "image" and att_path:
                        resolved = _resolve_allowed_image_path(att_path)
                        if resolved is not None:
                            st.image(str(resolved), caption=att_name or resolved.name, width=220)
                        elif att_name:
                            st.caption(f"Attached image: {att_name}")
                    elif att_name:
                        st.caption(f"Attached PDF: {att_name}")
                if content:
                    st.markdown(content)
        elif role == "assistant":
            with st.chat_message("assistant"):
                if content:
                    st.markdown(content)
                err_service = msg.get("error_service")
                if err_service:
                    render_service_error_notice(str(err_service))
                citations = msg.get("citations") or []
                if citations:
                    render_citations(citations)
                images = msg.get("images") or []
                if images:
                    render_image_gallery(images)


def _format_created_date(raw_value: Any) -> str:
    if not raw_value:
        return "Unavailable"
    raw_str = str(raw_value).strip()
    if not raw_str:
        return "Unavailable"
    normalized = raw_str[:-1] + "+00:00" if raw_str.endswith("Z") else raw_str
    try:
        dt = datetime.fromisoformat(normalized)
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        if len(raw_str) >= 10 and raw_str[4] == "-" and raw_str[7] == "-":
            return raw_str[:10]
        return "Unavailable"


def _clear_pending_delete_doc() -> None:
    st.session_state["pending_delete_doc"] = None


def validate_pdf_upload(filename: str, raw_bytes: bytes) -> tuple[bool, str]:
    """Validate PDF filename, size limit, and %PDF header before saving to disk."""
    safe_name = Path(str(filename or "")).name
    try:
        _validate_doc_name(safe_name)
    except ValueError:
        return False, "Invalid PDF filename."
    if not safe_name.lower().endswith(".pdf"):
        return False, "Only PDF files are accepted."
    if len(raw_bytes) > MAX_PDF_UPLOAD_BYTES:
        max_mb = max(1, MAX_PDF_UPLOAD_BYTES // (1024 * 1024))
        return False, f"PDF exceeds the {max_mb} MB upload limit."
    if len(raw_bytes) < 32 or not raw_bytes.startswith(b"%PDF"):
        return False, f"Invalid or corrupt PDF file: {safe_name}."
    return True, safe_name


def render_artifacts_page(
    store: Any,
    *,
    is_generating: bool,
    on_upload_ingest: Callable[[Any, Any], Any],
    on_confirm_delete: Callable[[str], Any],
) -> None:
    """Render the Artifacts management view with stats, uploader, list, and delete modal."""
    st.title("Artifacts")

    try:
        stats = store.get_artifact_stats()
        docs = store.list_indexed_documents()
    except ServiceUnavailableError as exc:
        render_service_error_notice(exc.service)
        return
    except Exception as exc:
        try:
            store.init_schema()
            stats = store.get_artifact_stats()
            docs = store.list_indexed_documents()
        except ServiceUnavailableError as svc_exc:
            render_service_error_notice(svc_exc.service)
            return
        except Exception as retry_exc:
            render_inline_alert(
                f"Unable to load indexed artifacts: {redact_sensitive_text(str(retry_exc or exc))}"
            )
            return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Artifacts", int(stats.get("total_artifacts", 0)))
    with c2:
        st.metric("Text chunks", int(stats.get("total_text_chunks", 0)))
    with c3:
        st.metric("Table chunks", int(stats.get("total_table_chunks", 0)))
    with c4:
        st.metric("Extracted diagrams", int(stats.get("total_images", 0)))

    st.divider()
    uploaded_file = st.file_uploader(
        "Add PDF artifact",
        type=["pdf"],
        accept_multiple_files=False,
        disabled=is_generating,
        key="artifacts_pdf_uploader",
    )

    if uploaded_file is None:
        st.session_state["last_ingested_artifact_sig"] = None
    elif not is_generating:
        raw_bytes = bytes(uploaded_file.getbuffer())
        safe_name = Path(str(uploaded_file.name or "")).name
        sig = (safe_name, len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest())
        if sig != st.session_state.get("last_ingested_artifact_sig"):
            valid, detail = validate_pdf_upload(safe_name, raw_bytes)
            if not valid:
                st.session_state["last_ingested_artifact_sig"] = sig
                render_inline_alert(detail)
            else:
                progress_placeholder = st.empty()
                should_rerun = False
                try:
                    outcome = on_upload_ingest(uploaded_file, progress_placeholder)
                    if outcome is not False:
                        should_rerun = True
                finally:
                    st.session_state["last_ingested_artifact_sig"] = sig
                if should_rerun:
                    st.rerun()

    st.divider()
    st.subheader("Indexed manuals")
    if not docs:
        st.caption("No artifacts indexed yet. Upload a PDF above.")
    else:
        for doc in docs:
            doc_name = str(doc.get("doc_name") or "")
            if not doc_name:
                continue
            text_count = int(doc.get("text_chunks", 0))
            table_count = int(doc.get("table_chunks", 0))
            image_count = int(doc.get("image_count", 0))
            created_str = _format_created_date(doc.get("created_at"))

            with st.container(border=True):
                info_col, action_col = st.columns([4, 1])
                with info_col:
                    st.markdown(f"**{doc_name}**")
                    st.caption(
                        f"Text: {text_count} | Tables: {table_count} | "
                        f"Diagrams: {image_count} | Added: {created_str}"
                    )
                with action_col:
                    if st.button(
                        "Delete",
                        key=f"artifact_delete_{doc_name}",
                        disabled=is_generating,
                        width="stretch",
                    ):
                        st.session_state["pending_delete_doc"] = doc_name
                        st.rerun()

    pending_doc = st.session_state.get("pending_delete_doc")
    if pending_doc:

        @st.dialog("Delete artifact", on_dismiss=_clear_pending_delete_doc)
        def _confirm_delete_dialog() -> None:
            st.markdown(
                f"Delete **{pending_doc}** from the vector index and local storage?"
            )
            col_cancel, col_confirm = st.columns(2)
            with col_cancel:
                if st.button(
                    "Cancel",
                    key="confirm_delete_cancel",
                    width="stretch",
                ):
                    st.session_state["pending_delete_doc"] = None
                    st.rerun()
            with col_confirm:
                if st.button(
                    "Confirm delete",
                    key="confirm_delete_confirm",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        on_confirm_delete(str(pending_doc))
                    except ServiceUnavailableError as exc:
                        st.session_state["pending_delete_doc"] = None
                        render_service_error_notice(exc.service)
                        return
                    st.session_state["pending_delete_doc"] = None
                    st.rerun()

        _confirm_delete_dialog()


def render_tickets_page() -> None:
    """Render the Etape 3 Tickets workspace placeholder."""
    st.title("Tickets")
    st.caption("Planned for Étape 3.")

    with st.container(border=True):
        st.subheader("Pending drafts")
        st.caption(
            "Human-in-the-Loop approval before ticket creation. No pending drafts."
        )

    with st.container(border=True):
        st.subheader("Approved tickets")
        st.caption("No approved maintenance tickets.")

    with st.container(border=True):
        st.subheader("Intervention history")
        st.caption("No recorded interventions.")


def render_connectors_page() -> None:
    """Render the Connectors page with strictly Messaging channels and External MCP servers."""
    st.title("Connectors")

    with st.container(border=True):
        st.subheader("Messaging channels")
        st.caption("Planned for Étape 4.")
        st.markdown("- Telegram\n- Discord\n- WhatsApp")

    with st.container(border=True):
        st.subheader("External MCP servers")
        st.caption("Planned for Étape 3.")
        st.markdown("- CMMS / GMAO\n- Custom FastMCP")
