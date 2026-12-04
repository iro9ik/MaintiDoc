"""Tier 1 happy-path E2E tests for sessions, chat UI, streaming, attachments, and errors (F5, F6, F12-F17)."""

from __future__ import annotations

import importlib
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from fakes import (
    FakeE2EVectorStore,
    FakeStreamHarness,
    FakeToolCallingStreamingLLM,
    build_minimal_pdf,
    build_minimal_png,
    collect_all_text,
    collect_main_text,
    collect_sidebar_text,
    consume_stream_result,
    extract_style_blocks,
    find_button,
)
from langchain_core.messages import AIMessage


def _set_history_sort(at: Any, target: str) -> bool:
    """Switch sidebar history sort control to target ('Recent' or 'Old')."""
    for widget_attr in ("selectbox", "radio", "segmented_control", "pills"):
        for ctrl in getattr(at.sidebar, widget_attr, []):
            options = [str(o) for o in getattr(ctrl, "options", [])]
            for opt in options:
                if target.lower() in opt.lower():
                    ctrl.set_value(opt).run()
                    return True
    btn = find_button(at.sidebar, target)
    if btn is not None:
        btn.click().run()
        return True
    return False


def _find_session_action_button(at: Any, session_id: str, title_hint: str, action: str) -> Any | None:
    """Locate a sidebar pin/unpin/delete button by key or label context."""
    action_words = {
        "pin": ("pin", "epingl", "\u00e9pingl"),
        "unpin": ("unpin", "desepingl", "d\u00e9s\u00e9pingl", "pin"),
        "delete": ("delete", "suppr", "del"),
    }[action]
    for btn in at.sidebar.button:
        key = str(getattr(btn, "key", "") or "").lower()
        if key.startswith("session_select_"):
            continue
        if session_id.lower() in key and any(w in key for w in action_words):
            return btn
    for btn in at.sidebar.button:
        key = str(getattr(btn, "key", "") or "").lower()
        lbl = str(getattr(btn, "label", "") or "").lower()
        if key.startswith("session_select_"):
            continue
        if session_id.lower() in key and any(w in lbl for w in action_words):
            return btn
    for btn in at.sidebar.button:
        lbl = str(getattr(btn, "label", "") or "").lower()
        if title_hint.lower() in lbl and any(w in lbl for w in action_words):
            return btn
    return None


# ---------------------------------------------------------------------------
# F5: Chat history sidebar
# ---------------------------------------------------------------------------

def test_f5_sidebar_displays_pinned_and_history_sections(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    s1 = store.create_session("Pompe X200")
    store.append_message(s1["id"], "user", "Verifier pression")
    at = app_factory().run()
    assert not at.exception
    sb_text = collect_sidebar_text(at).lower()
    assert "pinned" in sb_text or "\u00e9pingl" in sb_text
    assert "history" in sb_text or "historique" in sb_text


def test_f5_pin_toggle_moves_session_to_pinned(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    s1 = session_store.create_session("Compresseur A1")
    session_store.append_message(s1["id"], "user", "Diagnostic compresseur")

    at = app_factory().run()
    pin_btn = _find_session_action_button(at, s1["id"], "Compresseur A1", "pin")
    assert pin_btn is not None, "Expected pin toggle button in sidebar"
    pin_btn.click().run()
    assert not at.exception

    reloaded = session_store.load_session(s1["id"])
    assert reloaded is not None and reloaded["pinned"] is True


def test_f5_unpin_toggle_returns_session_to_history(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    s1 = session_store.create_session("Vanne V4")
    session_store.append_message(s1["id"], "user", "Controle vanne")
    session_store.toggle_pin(s1["id"])

    at = app_factory().run()
    unpin_btn = _find_session_action_button(at, s1["id"], "Vanne V4", "unpin")
    assert unpin_btn is not None, "Expected unpin toggle button in sidebar"
    unpin_btn.click().run()
    assert not at.exception

    reloaded = session_store.load_session(s1["id"])
    assert reloaded is not None and reloaded["pinned"] is False


def test_f5_history_sort_switches_recent_and_old_order(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    older = session_store.create_session("Alpha Ancien")
    older["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    older["messages"] = [{"role": "user", "content": "Old turn", "created_at": older["updated_at"]}]
    session_store.save_session(older)

    newer = session_store.create_session("Beta Recent")
    newer["updated_at"] = datetime.now(timezone.utc).isoformat()
    newer["messages"] = [{"role": "user", "content": "New turn", "created_at": newer["updated_at"]}]
    session_store.save_session(newer)

    at = app_factory().run()
    assert _set_history_sort(at, "Recent")
    recent_labels = [b.label for b in at.sidebar.button]
    idx_new = next(i for i, l in enumerate(recent_labels) if "Beta Recent" in l)
    idx_old = next(i for i, l in enumerate(recent_labels) if "Alpha Ancien" in l)
    assert idx_new < idx_old

    assert _set_history_sort(at, "Old")
    old_labels = [b.label for b in at.sidebar.button]
    idx_new_2 = next(i for i, l in enumerate(old_labels) if "Beta Recent" in l)
    idx_old_2 = next(i for i, l in enumerate(old_labels) if "Alpha Ancien" in l)
    assert idx_old_2 < idx_new_2


def test_f5_delete_session_in_sidebar_removes_from_sidebar_and_disk(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    chat_dir = patched_app_env["dirs"]["chat_history"]
    session_store = patched_app_env["session_store_cls"](chat_dir)
    s1 = session_store.create_session("Session Supprimable")
    session_store.append_message(s1["id"], "user", "A supprimer")

    at = app_factory().run()
    del_btn = _find_session_action_button(at, s1["id"], "Session Supprimable", "delete")
    assert del_btn is not None, "Expected delete button in sidebar history"
    del_btn.click().run()
    assert not at.exception
    assert not (chat_dir / f"{s1['id']}.json").exists()
    assert "Session Supprimable" not in collect_sidebar_text(at)


# ---------------------------------------------------------------------------
# F6: Session persistence (src/session_manager.py)
# ---------------------------------------------------------------------------

def test_f6_create_session_writes_schema_compliant_json(isolated_data_dirs: dict[str, Path]) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(isolated_data_dirs["chat_history"])
    session = store.create_session()
    json_path = isolated_data_dirs["chat_history"] / f"{session['id']}.json"
    assert json_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("id", "title", "created_at", "updated_at", "pinned", "messages"):
        assert key in data
    assert data["pinned"] is False
    assert data["messages"] == []


def test_f6_load_session_round_trips_persisted_data(isolated_data_dirs: dict[str, Path]) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(isolated_data_dirs["chat_history"])
    created = store.create_session("Turbine T9")
    loaded = store.load_session(created["id"])
    assert loaded is not None
    assert loaded["id"] == created["id"]
    assert loaded["title"] == "Turbine T9"


def test_f6_save_session_writes_atomically_and_updates_timestamp(
    isolated_data_dirs: dict[str, Path],
) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(isolated_data_dirs["chat_history"])
    session = store.create_session("Moteur M2")
    old_updated = session["updated_at"]
    time.sleep(0.01)
    session["title"] = "Moteur M2 revise"
    saved = store.save_session(session)
    assert saved["updated_at"] >= old_updated
    leftover_tmp = list(isolated_data_dirs["chat_history"].glob("*.tmp"))
    assert leftover_tmp == []


def test_f6_list_sessions_filters_pinned_and_sorts_recent_old(
    isolated_data_dirs: dict[str, Path],
) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(isolated_data_dirs["chat_history"])
    s_old = store.create_session("Older")
    s_old["updated_at"] = "2026-01-01T10:00:00+00:00"
    store.save_session(s_old)

    s_new = store.create_session("Newer")
    s_new["updated_at"] = "2026-02-01T10:00:00+00:00"
    store.save_session(s_new)
    store.toggle_pin(s_new["id"])

    pinned = store.list_sessions(pinned=True)
    unpinned = store.list_sessions(pinned=False)
    assert [s["id"] for s in pinned] == [s_new["id"]]
    assert [s["id"] for s in unpinned] == [s_old["id"]]

    s_mid = store.create_session("Middle")
    s_mid["updated_at"] = "2026-01-15T10:00:00+00:00"
    store.save_session(s_mid)
    recent_ids = [s["id"] for s in store.list_sessions(pinned=False, sort_order="recent")]
    old_ids = [s["id"] for s in store.list_sessions(pinned=False, sort_order="old")]
    assert recent_ids == [s_mid["id"], s_old["id"]]
    assert old_ids == [s_old["id"], s_mid["id"]]


def test_f6_append_message_persists_full_message_metadata(
    isolated_data_dirs: dict[str, Path],
) -> None:
    from src.session_manager import SessionStore

    store = SessionStore(isolated_data_dirs["chat_history"])
    session = store.create_session("Diagnostic")
    updated = store.append_message(
        session["id"],
        "assistant",
        "Check oil pressure.",
        attachments=[{"name": "gauge.png", "type": "image", "path": "tmp/gauge.png"}],
        citations=[{"doc_name": "manual.pdf", "page_number": 4, "content_type": "text"}],
        images=[{"image_path": "extracted/page_4_img_1.png", "page_number": 4}],
        error_service=None,
    )
    assert len(updated["messages"]) == 1
    msg = updated["messages"][0]
    assert msg["role"] == "assistant"
    assert msg["content"] == "Check oil pressure."
    assert msg["attachments"][0]["name"] == "gauge.png"
    assert msg["citations"][0]["doc_name"] == "manual.pdf"
    assert msg["images"][0]["page_number"] == 4
    assert msg["error_service"] is None


# ---------------------------------------------------------------------------
# F12: Centered workspace & empty state
# ---------------------------------------------------------------------------

def test_f12_css_constrains_workspace_to_780px_centered(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "780px" in css
    assert "max-width" in css


def test_f12_empty_session_renders_maintidoc_title(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    assert "MaintiDoc" in collect_main_text(at)


def test_f12_empty_session_renders_factual_subtitle(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    main_text = collect_main_text(at)
    lines = [ln.strip() for ln in main_text.splitlines() if ln.strip() and "<style" not in ln]
    assert len(lines) >= 2


def test_f12_empty_session_renders_three_starter_prompt_chips(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert len(at.main.button) == 3
    for chip in at.main.button:
        assert len(chip.label.strip()) > 5


def test_f12_clicking_starter_chip_submits_and_hides_empty_state(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    chip_label = at.main.button[0].label
    at.main.button[0].click().run()
    assert not at.exception
    assert len(patched_app_env["stream"].calls) == 1
    assert patched_app_env["stream"].calls[0]["question"] == chip_label
    assert len(at.chat_message) >= 2


# ---------------------------------------------------------------------------
# F13: Pill chat input
# ---------------------------------------------------------------------------

def test_f13_chat_input_accepts_files_in_proto(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert len(at.chat_input) == 1
    assert at.chat_input[0].proto.accept_file > 0


def test_f13_chat_input_allows_required_extensions(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    allowed = {ext.lower().lstrip(".") for ext in at.chat_input[0].proto.file_type}
    assert {"pdf", "png", "jpg", "jpeg", "webp"}.issubset(allowed)


def test_f13_chat_input_disables_audio_input(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert at.chat_input[0].proto.accept_audio is False


def test_f13_css_styles_28px_pill_and_neutral_border_override(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "28px" in css
    assert "stChatInput" in css


def test_f13_submitting_text_appends_user_and_assistant_messages(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    at.chat_input[0].set_value("Quel est le couple de serrage ?").run()
    assert not at.exception
    assert len(at.chat_message) == 2
    assert "couple de serrage" in collect_main_text(at).lower()


# ---------------------------------------------------------------------------
# F14: Attachment security, routing & preview pill
# ---------------------------------------------------------------------------

def test_f14_match_uploaded_photo_allows_valid_staged_image(
    isolated_data_dirs: dict[str, Path],
    fake_store: FakeE2EVectorStore,
) -> None:
    from src.agent.tools import match_uploaded_photo, retrieval_session

    img_path = build_minimal_png(isolated_data_dirs["tmp_uploads"] / "panel.png")
    with retrieval_session(vector_store=fake_store) as trace:
        output = match_uploaded_photo.invoke({"image_path": str(img_path)})

    assert "page_1_img_1.png" in output
    assert len(trace.retrieved_images) == 1


def test_f14_chat_pdf_attachment_auto_ingests_to_artifacts(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    pdf_path = build_minimal_pdf(tmp_path / "pump_manual.pdf", num_images=1)
    at = app_factory().run()
    at.chat_input[0].upload("pump_manual.pdf", pdf_path.read_bytes(), "application/pdf")
    at.chat_input[0].set_value("Resume ce manuel").run()

    assert not at.exception
    store: FakeE2EVectorStore = patched_app_env["store"]
    assert any(c["doc_name"] == "pump_manual.pdf" for c in store.ingest_calls)
    assert "pump_manual.pdf" in store.docs
    assert patched_app_env["stream"].calls[0]["image_path"] is None


def test_f14_chat_image_attachment_stages_in_tmp_uploads_and_routes_to_stream(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    png_path = build_minimal_png(tmp_path / "sensor.png")
    at = app_factory().run()
    at.chat_input[0].upload("sensor.png", png_path.read_bytes(), "image/png")
    at.chat_input[0].set_value("Identifie ce capteur").run()

    assert not at.exception
    calls = patched_app_env["stream"].calls
    assert len(calls) == 1
    passed_img = calls[0]["image_path"]
    assert passed_img is not None
    assert Path(passed_img).resolve().is_relative_to(patched_app_env["dirs"]["tmp_uploads"].resolve())


def test_f14_render_floating_attachment_pill_shows_filename_and_svg_ring() -> None:
    from src.ui_components import render_floating_attachment_pill

    # Should execute cleanly without raising outside/inside Streamlit context or return/emit HTML
    # Verify callable contract and parameters directly.
    import inspect

    sig = inspect.signature(render_floating_attachment_pill)
    assert "filename" in sig.parameters
    assert "progress" in sig.parameters
    assert "phase" in sig.parameters

    from streamlit.testing.v1 import AppTest

    code = """
from src.ui_components import render_floating_attachment_pill
render_floating_attachment_pill("diagram_a.png", 0.5, "embedding", thumbnail_bytes=None, eta_seconds=3.0)
"""
    at = AppTest.from_string(code, default_timeout=10).run()
    assert not at.exception
    rendered = "\n".join(m.value for m in list(at.markdown) + list(at.html))
    assert "diagram_a.png" in rendered
    assert "<svg" in rendered.lower()
    assert "stroke-dasharray" in rendered


def test_f14_staged_upload_stays_inside_isolated_tmp_uploads_dir(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    png_path = build_minimal_png(tmp_path / "gauge.png")
    at = app_factory().run()
    at.chat_input[0].upload("gauge.png", png_path.read_bytes(), "image/png")
    at.chat_input[0].set_value("Analyse").run()

    staged_files = list(patched_app_env["dirs"]["tmp_uploads"].iterdir())
    assert len(staged_files) >= 1


# ---------------------------------------------------------------------------
# F15: Message bubbles & citations
# ---------------------------------------------------------------------------

def test_f15_user_bubble_css_right_aligned_dark_charcoal_max_75_percent(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "margin-left: auto" in css or "margin-left:auto" in css
    assert "75%" in css


def test_f15_css_hides_default_user_avatar(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "stChatMessageAvatarUser" in css


def test_f15_user_message_with_photo_renders_thumbnail(
    tmp_path: Path,
    app_factory: Callable[[], Any],
) -> None:
    png_path = build_minimal_png(tmp_path / "valve_photo.png")
    at = app_factory().run()
    at.chat_input[0].upload("valve_photo.png", png_path.read_bytes(), "image/png")
    at.chat_input[0].set_value("Quel est ce composant ?").run()

    assert not at.exception
    assert len(at.chat_message) >= 2
    assert len(at.chat_message[0].image) >= 1 or "valve_photo.png" in collect_all_text(at.chat_message[0])


def test_f15_assistant_message_renders_expandable_citations(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["stream"].sources = [
        {
            "doc_name": "manual_pump.pdf",
            "page_number": 7,
            "content_type": "text",
            "content": "Bleed air from housing before startup.",
            "score": 0.95,
        }
    ]
    at = app_factory().run()
    at.chat_input[0].set_value("Procedure demarrage").run()
    assert not at.exception
    assert len(at.expander) >= 1
    exp_text = "\n".join(e.label + "\n" + collect_all_text(e) for e in at.expander)
    assert "manual_pump.pdf" in exp_text


def test_f15_assistant_message_renders_retrieved_diagram_previews(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    img_path = build_minimal_png(patched_app_env["dirs"]["extracted_images"] / "pump" / "page_2_img_1.png")
    patched_app_env["stream"].retrieved_images = [
        {
            "doc_name": "pump.pdf",
            "page_number": 2,
            "image_filename": "page_2_img_1.png",
            "image_path": str(img_path),
            "description": "Pump schematic",
            "score": 0.91,
        }
    ]
    at = app_factory().run()
    at.chat_input[0].set_value("Montre le schema").run()
    assert not at.exception
    assert len(at.image) >= 1


# ---------------------------------------------------------------------------
# F16: Streaming agent & UI
# ---------------------------------------------------------------------------

def test_f16_stream_maintidoc_forwards_chat_history_to_llm(fake_store: FakeE2EVectorStore) -> None:
    from src.agent import rag_agent

    llm = FakeToolCallingStreamingLLM(
        invoke_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "search_text_and_tables", "args": {"query": "pression pompe X200"}, "id": "tc_hist"}],
            ),
        ],
        stream_chunks=[
            "La pression nominale est 12 bar. ",
            "Notice de securite : lecture seule, validation par un technicien qualifie requise.",
        ],
    )
    history = [
        {"role": "user", "content": "Parle moi de la pompe X200"},
        {"role": "assistant", "content": "La pompe X200 est une pompe centrifuge."},
    ]
    ret = rag_agent.stream_maintidoc(
        "Quelle est sa pression ?",
        chat_history=history,
        vector_store=fake_store,
        llm=llm,
    )
    text, _ = consume_stream_result(ret)
    assert "12 bar" in text
    assert len(llm.invoke_calls) == 1
    assert len(llm.stream_calls) == 1
    for call_msgs in (llm.invoke_calls[0], llm.stream_calls[0]):
        joined = "\n".join(str(getattr(m, "content", m)) for m in call_msgs)
        assert "pompe X200" in joined


def test_f16_stream_maintidoc_invokes_status_callback(fake_store: FakeE2EVectorStore) -> None:
    from src.agent import rag_agent

    llm = FakeToolCallingStreamingLLM(
        invoke_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "search_text_and_tables", "args": {"query": "valve"}, "id": "t1"}],
            ),
            AIMessage(content=""),
        ],
        stream_chunks=["Valve inspected. Lecture seule, technicien qualifie requis."],
    )
    statuses: list[tuple[str, str]] = []
    ret = rag_agent.stream_maintidoc(
        "Inspect valve",
        vector_store=fake_store,
        llm=llm,
        status_callback=lambda stage, label: statuses.append((stage, label)),
    )
    consume_stream_result(ret)
    assert len(statuses) >= 1


def test_f16_stream_maintidoc_streams_tokens_and_appends_safety_notice(
    fake_store: FakeE2EVectorStore,
) -> None:
    from src.agent import rag_agent

    llm = FakeToolCallingStreamingLLM(
        invoke_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "search_text_and_tables", "args": {"query": "resume"}, "id": "tc_stream"}],
            ),
        ],
        stream_chunks=["Token one ", "token two."],
    )
    ret = rag_agent.stream_maintidoc("Resume", vector_store=fake_store, llm=llm)
    text, result = consume_stream_result(ret)
    assert "Token one" in text
    assert "token two." in text
    lowered = text.lower()
    assert "technicien qualifi" in lowered or "qualified technician" in lowered
    assert "lecture seule" in lowered or "read-only" in lowered
    assert "answer" in result


def test_f16_apptest_streams_assistant_response_without_errors(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["stream"].tokens = ["Etape 1: couper l'alimentation. ", "Etape 2: purger le circuit."]
    at = app_factory().run()
    at.chat_input[0].set_value("Comment purger ?").run()
    assert not at.exception
    assistant_text = collect_main_text(at.chat_message[1])
    assert "Etape 1" in assistant_text
    assert "Etape 2" in assistant_text


def test_f16_completed_turn_persists_answer_citations_and_images_to_json(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    img_path = build_minimal_png(patched_app_env["dirs"]["extracted_images"] / "m1" / "page_1_img_1.png")
    patched_app_env["stream"].retrieved_images = [
        {"doc_name": "m1.pdf", "page_number": 1, "image_path": str(img_path), "image_filename": "page_1_img_1.png"}
    ]
    at = app_factory().run()
    at.chat_input[0].set_value("Diagnostic complet").run()

    sid = at.session_state["current_session_id"]
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    saved = session_store.load_session(sid)
    assert saved is not None
    assert len(saved["messages"]) == 2
    assert saved["messages"][0]["role"] == "user"
    assert saved["messages"][1]["role"] == "assistant"
    assert len(saved["messages"][1]["citations"]) >= 1
    assert len(saved["messages"][1]["images"]) >= 1


# ---------------------------------------------------------------------------
# F17: Connection error classification & inline notice
# ---------------------------------------------------------------------------

def test_f17_postgres_connect_timeout_defaults_to_3_and_is_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.config as cfg

    try:
        monkeypatch.delenv("POSTGRES_CONNECT_TIMEOUT", raising=False)
        reloaded = importlib.reload(cfg)
        assert reloaded.POSTGRES_CONNECT_TIMEOUT == 3

        monkeypatch.setenv("POSTGRES_CONNECT_TIMEOUT", "7")
        reloaded = importlib.reload(cfg)
        assert reloaded.POSTGRES_CONNECT_TIMEOUT == 7
    finally:
        monkeypatch.delenv("POSTGRES_CONNECT_TIMEOUT", raising=False)
        importlib.reload(cfg)


def test_f17_database_unavailable_error_sets_service_postgresql_and_safe_message(
    fake_store: FakeE2EVectorStore,
) -> None:
    import psycopg
    from src.ingestion.vector_store import (
        DatabaseUnavailableError,
        MaintiDocVectorStore,
        ServiceUnavailableError,
    )

    default_err = DatabaseUnavailableError()
    assert isinstance(default_err, ServiceUnavailableError)
    assert default_err.service == "PostgreSQL"
    assert "postgresql" in default_err.user_message.lower() or "docker" in default_err.user_message.lower()

    def _failing_connect(*args: Any, **kwargs: Any) -> Any:
        raise psycopg.OperationalError("postgresql://maintidoc:secret@localhost:5433/maintidoc refused")

    store = MaintiDocVectorStore(
        database_url="postgresql://maintidoc:secret@localhost:5433/maintidoc",
        connect_fn=_failing_connect,
    )
    with pytest.raises(DatabaseUnavailableError) as exc_info:
        store.list_indexed_documents()
    assert exc_info.value.service == "PostgreSQL"
    assert "secret" not in exc_info.value.user_message
    assert "postgresql://" not in exc_info.value.user_message
    assert "postgresql" in exc_info.value.user_message.lower() or "docker" in exc_info.value.user_message.lower()


def test_f17_ollama_unavailable_error_sets_service_ollama_and_safe_message(
    fake_store: FakeE2EVectorStore,
) -> None:
    import httpx
    from src.agent import rag_agent
    from src.ingestion.vector_store import OllamaUnavailableError, ServiceUnavailableError

    default_err = OllamaUnavailableError()
    assert isinstance(default_err, ServiceUnavailableError)
    assert default_err.service == "Ollama"
    assert "ollama" in default_err.user_message.lower()

    llm = FakeToolCallingStreamingLLM(
        raise_on_invoke=httpx.ConnectError("[WinError 10061] No connection could be made to http://127.0.0.1:11434")
    )
    with pytest.raises(OllamaUnavailableError) as exc_info:
        ret = rag_agent.stream_maintidoc("Question test", vector_store=fake_store, llm=llm)
        consume_stream_result(ret)
    assert exc_info.value.service == "Ollama"
    assert "ollama" in exc_info.value.user_message.lower()
    assert "WinError 10061" not in exc_info.value.user_message


def test_f17_apptest_ollama_error_renders_inline_notice_and_reenables_input(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["stream"].raise_before_stream = "ollama"
    at = app_factory().run()
    at.chat_input[0].set_value("Question avec Ollama coupe").run()

    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    assert len(at.chat_message) >= 2
    notice_text = collect_main_text(at.chat_message[-1]).lower()
    assert "ollama" in notice_text
    assert "traceback" not in notice_text


def test_f17_apptest_database_error_renders_inline_notice_and_reenables_input(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["stream"].raise_before_stream = "db"
    at = app_factory().run()
    at.chat_input[0].set_value("Question avec PGVector coupe").run()

    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    notice_text = collect_main_text(at.chat_message[-1]).lower()
    assert "postgresql" in notice_text or "docker" in notice_text
