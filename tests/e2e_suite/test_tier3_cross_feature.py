"""Tier 3 cross-feature pairwise E2E workflows (C1-C8) for MaintiDoc."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from fakes import (
    FakeE2EVectorStore,
    FakeStreamHarness,
    build_minimal_pdf,
    build_minimal_png,
    collect_all_text,
    collect_main_text,
    collect_sidebar_text,
    find_button,
    find_emojis,
)


def _navigate(at: Any, page_label: str) -> Any:
    btn = find_button(at.sidebar, page_label, exact=True)
    assert btn is not None, f"Missing sidebar navigation button {page_label!r}"
    return btn.click().run()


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
        lbl = str(getattr(btn, "label", "") or "").lower()
        if session_id.lower() in key and any(w in key or w in lbl for w in action_words):
            return btn
    hint_low = title_hint.lower().strip()
    for btn in at.sidebar.button:
        lbl = str(getattr(btn, "label", "") or "").lower()
        if hint_low and hint_low in lbl and any(w in lbl for w in action_words):
            return btn
    return None


def _find_session_select_button(at: Any, session_id: str, title_hint: str) -> Any | None:
    """Locate the sidebar button that opens/selects an existing conversation."""
    nav_labels = {"new chat", "artifacts", "tickets", "connectors"}
    action_words = ("pin", "unpin", "desepingl", "d\u00e9s\u00e9pingl", "epingl", "\u00e9pingl", "delete", "suppr", "del")
    sid_low = session_id.lower()
    for btn in at.sidebar.button:
        key = str(getattr(btn, "key", "") or "").lower()
        lbl = (getattr(btn, "label", "") or "").strip()
        lbl_low = lbl.lower()
        if lbl_low in nav_labels:
            continue
        if sid_low in key and not any(w in key for w in action_words):
            return btn
    hint_low = title_hint.lower().strip()[:18]
    for btn in at.sidebar.button:
        key = str(getattr(btn, "key", "") or "").lower()
        lbl = (getattr(btn, "label", "") or "").strip()
        lbl_low = lbl.lower()
        if lbl_low in nav_labels:
            continue
        if any(w in key or w in lbl_low for w in action_words):
            continue
        if hint_low and hint_low in lbl_low:
            return btn
    return None


def _click_dialog_button(at: Any, *words: str) -> Any:
    """Click a matching button inside the open @st.dialog or lifted root buttons."""
    dialogs = at.get("dialog")
    assert len(dialogs) >= 1, "Expected an open @st.dialog"
    btn = find_button(dialogs[0], *words)
    if btn is None:
        lowered = [w.lower() for w in words]
        for candidate in at.button:
            lbl = (getattr(candidate, "label", "") or "").lower()
            if any(w in lbl for w in lowered):
                btn = candidate
                break
    assert btn is not None, f"Dialog button matching {words!r} not found"
    return btn.click().run()


def _assert_artifact_stat_values(at: Any, expected: tuple[str, ...], *strip_strings: str) -> None:
    """Assert artifact summary stats via at.metric values directly, with date/filename-stripped fallback."""
    metric_values = [str(m.value).strip() for m in at.metric]
    if metric_values:
        for val in expected:
            assert val in metric_values, f"Expected stat {val!r} in at.metric={metric_values!r}"
        return
    cleaned = collect_main_text(at)
    for s in strip_strings:
        if s:
            cleaned = cleaned.replace(s, " ")
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?", " ", cleaned)
    cleaned = re.sub(r"\b\d{2}/\d{2}/\d{4}\b", " ", cleaned)
    tokens = set(re.findall(r"\b\d+\b", cleaned))
    for val in expected:
        assert val in tokens, f"Expected stat token {val!r} in cleaned artifact tokens={sorted(tokens)!r}"


def _upload_artifact_pdf(at: Any, store: FakeE2EVectorStore, filename: str, pdf_bytes: bytes) -> None:
    """Upload a PDF on Artifacts page and click ingest button if auto-ingest did not run."""
    assert len(at.file_uploader) >= 1
    before_count = len(store.ingest_calls)
    at.file_uploader[0].upload(filename, pdf_bytes, "application/pdf").run()
    if len(store.ingest_calls) == before_count:
        ingest_btn = find_button(at.main, "ingest", "index", "import", "ajouter", "analyser")
        if ingest_btn is not None:
            ingest_btn.click().run()


def _find_artifact_delete_button(at: Any, store: FakeE2EVectorStore, doc_name: str) -> Any | None:
    """Locate the Delete button for a specific artifact row by key or listed order."""
    doc_low = doc_name.lower()
    for btn in at.main.button:
        key = str(getattr(btn, "key", "") or "").lower()
        lbl = str(getattr(btn, "label", "") or "").lower()
        if doc_low in key and any(w in key or w in lbl for w in ("delete", "suppr")):
            return btn
    del_buttons = [
        b for b in at.main.button
        if any(w in (getattr(b, "label", "") or "").lower() for w in ("delete", "suppr"))
    ]
    if len(del_buttons) == 1:
        return del_buttons[0]
    docs = store.list_indexed_documents()
    for idx, doc in enumerate(docs):
        if doc["doc_name"] == doc_name and idx < len(del_buttons):
            return del_buttons[idx]
    return del_buttons[0] if del_buttons else None


# ---------------------------------------------------------------------------
# C1: Starter chip -> streamed answer -> pin -> reload AppTest -> sort Old/Recent
# ---------------------------------------------------------------------------

def test_t3_c1_starter_chip_stream_pin_reload_and_sort_order(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])
    stream: FakeStreamHarness = patched_app_env["stream"]

    older = session_store.create_session("Alpha Baseline")
    older["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    older["messages"] = [{"role": "user", "content": "Old check", "created_at": older["updated_at"]}]
    session_store.save_session(older, touch_updated_at=False)

    at = app_factory().run()
    assert not at.exception
    assert len(at.main.button) >= 3
    chip_label = at.main.button[0].label
    at.main.button[0].click().run()
    assert not at.exception
    assert len(stream.calls) == 1
    assert stream.calls[0]["question"] == chip_label

    s1 = at.session_state["current_session_id"]
    s1_saved = session_store.load_session(s1)
    assert s1_saved is not None and len(s1_saved["messages"]) == 2

    at = _navigate(at, "New chat")
    at.chat_input[0].set_value("Zeta Nouvelle Session").run()
    assert not at.exception
    s2 = at.session_state["current_session_id"]
    assert s2 != s1
    assert len(stream.calls) == 2

    s1_title = session_store.load_session(s1)["title"]
    pin_btn = _find_session_action_button(at, s1, s1_title, "pin")
    assert pin_btn is not None, "Expected pin button for session s1"
    pin_btn.click().run()
    assert not at.exception

    # Simulate full app reload while sharing tmp_path chat_history
    at_reloaded = app_factory().run()
    assert not at_reloaded.exception
    s1_reloaded = session_store.load_session(s1)
    assert s1_reloaded is not None and s1_reloaded["pinned"] is True
    assert s1_title[:16] in collect_sidebar_text(at_reloaded)

    assert _set_history_sort(at_reloaded, "Old")
    old_labels = [b.label for b in at_reloaded.sidebar.button]
    s2_title = session_store.load_session(s2)["title"]
    idx_old = next(i for i, lbl in enumerate(old_labels) if "Alpha Baseline" in lbl)
    idx_new = next(i for i, lbl in enumerate(old_labels) if s2_title[:14] in lbl)
    assert idx_old < idx_new

    assert _set_history_sort(at_reloaded, "Recent")
    recent_labels = [b.label for b in at_reloaded.sidebar.button]
    idx_old_2 = next(i for i, lbl in enumerate(recent_labels) if "Alpha Baseline" in lbl)
    idx_new_2 = next(i for i, lbl in enumerate(recent_labels) if s2_title[:14] in lbl)
    assert idx_new_2 < idx_old_2


# ---------------------------------------------------------------------------
# C2: Chat .pdf attachment -> auto-ingest -> Artifacts stats -> dialog confirm
# ---------------------------------------------------------------------------

def test_t3_c2_chat_pdf_attachment_ingest_artifacts_stats_and_dialog_delete(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    stream: FakeStreamHarness = patched_app_env["stream"]
    dirs = patched_app_env["dirs"]

    pdf_path = build_minimal_pdf(tmp_path / "pump_x200_guide.pdf", num_images=2)
    at = app_factory().run()
    at.chat_input[0].upload("pump_x200_guide.pdf", pdf_path.read_bytes(), "application/pdf")
    at.chat_input[0].set_value("Resumer la maintenance").run()

    assert not at.exception
    assert any(c["doc_name"] == "pump_x200_guide.pdf" for c in store.ingest_calls)
    assert (dirs["raw_pdfs"] / "pump_x200_guide.pdf").is_file()
    assert len(list((dirs["extracted_images"] / "pump_x200_guide").glob("*.png"))) == 2
    assert len(stream.calls) == 1
    assert stream.calls[0]["image_path"] is None

    at = _navigate(at, "Artifacts")
    assert not at.exception
    main_text = collect_main_text(at)
    assert "pump_x200_guide.pdf" in main_text
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_fr = datetime.now(timezone.utc).strftime("%d/%m/%Y")
    assert today_iso in main_text or today_fr in main_text
    _assert_artifact_stat_values(at, ("1", "2"), "pump_x200_guide.pdf")

    del_btn = _find_artifact_delete_button(at, store, "pump_x200_guide.pdf")
    assert del_btn is not None
    del_btn.click().run()
    assert len(at.get("dialog")) == 1
    assert "pump_x200_guide.pdf" in collect_all_text(at)

    at = _click_dialog_button(at, "confirm", "supprimer", "oui", "delete", "valider")
    assert not at.exception
    assert "pump_x200_guide.pdf" not in store.docs
    assert not (dirs["raw_pdfs"] / "pump_x200_guide.pdf").exists()
    assert not (dirs["extracted_images"] / "pump_x200_guide").exists()
    _assert_artifact_stat_values(at, ("0",), "pump_x200_guide.pdf")


# ---------------------------------------------------------------------------
# C3: Chat image -> CLIP -> OllamaUnavailableError -> unlock -> retry success
# ---------------------------------------------------------------------------

def test_t3_c3_chat_image_clip_ollama_error_unlock_and_retry_success(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    stream: FakeStreamHarness = patched_app_env["stream"]
    dirs = patched_app_env["dirs"]
    session_store = patched_app_env["session_store_cls"](dirs["chat_history"])

    store.seed_document("hydraulic_manual.pdf", image_count=1)
    stream.raise_before_stream = "ollama"
    png_path = build_minimal_png(tmp_path / "field_gauge.png")
    png_bytes = png_path.read_bytes()

    at = app_factory().run()
    at.chat_input[0].upload("field_gauge.png", png_bytes, "image/png")
    at.chat_input[0].set_value("Analyser ce manometre").run()

    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    assert "ollama" in collect_main_text(at.chat_message[-1]).lower()
    assert len(list(dirs["tmp_uploads"].iterdir())) >= 1

    stream.raise_before_stream = None
    at.chat_input[0].upload("field_gauge.png", png_bytes, "image/png")
    at.chat_input[0].set_value("Reessayer analyse manometre").run()

    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert len(stream.calls) == 2
    retry_img = stream.calls[1]["image_path"]
    assert retry_img is not None
    assert Path(retry_img).resolve().is_relative_to(dirs["tmp_uploads"].resolve())
    assert len(at.image) >= 1 or len(at.chat_message[-1].image) >= 1

    sid = at.session_state["current_session_id"]
    saved = session_store.load_session(sid)
    assert saved is not None
    error_services = [m.get("error_service") for m in saved["messages"] if m["role"] == "assistant"]
    assert error_services[0] == "Ollama"
    assert error_services[-1] is None


# ---------------------------------------------------------------------------
# C4: Multi-turn chat -> Tickets & Connectors -> return -> history preserved
# ---------------------------------------------------------------------------

def test_t3_c4_multiturn_chat_visit_tickets_connectors_return_preserves_history(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    stream: FakeStreamHarness = patched_app_env["stream"]
    session_store = patched_app_env["session_store_cls"](patched_app_env["dirs"]["chat_history"])

    at = app_factory().run()
    at.chat_input[0].set_value("Turn 1: Quelle est la pression nominale ?").run()
    at.chat_input[0].set_value("Turn 2: Et le debit maximal ?").run()
    assert not at.exception
    s1 = at.session_state["current_session_id"]
    s1_title = session_store.load_session(s1)["title"]
    assert len(at.chat_message) == 4

    at = _navigate(at, "Tickets")
    assert not at.exception
    tickets_txt = collect_main_text(at).lower()
    assert "pending drafts" in tickets_txt or "brouillons" in tickets_txt
    assert "approved tickets" in tickets_txt or "tickets approuv" in tickets_txt

    at = _navigate(at, "Connectors")
    assert not at.exception
    conn_txt = collect_main_text(at).lower()
    assert "telegram" in conn_txt
    assert "fastmcp" in conn_txt
    assert "multimodal rag" not in conn_txt

    sel_btn = _find_session_select_button(at, s1, s1_title)
    assert sel_btn is not None, "Expected sidebar session select button for s1"
    sel_btn.click().run()
    assert not at.exception
    assert str(at.session_state["active_page"]).lower() in {"chat", "accueil"}
    assert at.session_state["current_session_id"] == s1
    assert len(at.chat_message) == 4

    at.chat_input[0].set_value("Turn 3: Verifier les joints").run()
    assert not at.exception
    assert len(at.chat_message) == 6
    last_history = stream.calls[-1]["chat_history"]
    joined_history = "\n".join(str(m.get("content", "")) for m in last_history)
    assert "pression nominale" in joined_history
    assert "debit maximal" in joined_history


# ---------------------------------------------------------------------------
# C5: Re-ingest existing PDF with fewer images -> stale PNG cleanup -> stats
# ---------------------------------------------------------------------------

def test_t3_c5_reingest_pdf_fewer_images_cleans_stale_pngs_and_updates_artifacts(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    stem_dir = patched_app_env["dirs"]["extracted_images"] / "valve_spec"

    pdf_3 = build_minimal_pdf(tmp_path / "valve_spec.pdf", num_images=3)
    at = _navigate(app_factory().run(), "Artifacts")
    _upload_artifact_pdf(at, store, "valve_spec.pdf", pdf_3.read_bytes())
    assert not at.exception
    assert len(list(stem_dir.glob("*.png"))) == 3
    assert store.docs["valve_spec.pdf"]["image_count"] == 3

    pdf_1 = build_minimal_pdf(tmp_path / "valve_spec.pdf", num_images=1)
    _upload_artifact_pdf(at, store, "valve_spec.pdf", pdf_1.read_bytes())
    assert not at.exception
    assert not (stem_dir / "page_2_img_1.png").exists()
    assert not (stem_dir / "page_3_img_1.png").exists()
    assert len(list(stem_dir.glob("*.png"))) == 1
    assert store.docs["valve_spec.pdf"]["image_count"] == 1
    _assert_artifact_stat_values(at, ("1",), "valve_spec.pdf")


# ---------------------------------------------------------------------------
# C6: Delete active session in sidebar -> clean fallback without FileNotFoundError
# ---------------------------------------------------------------------------

def test_t3_c6_delete_active_session_fallback_without_file_not_found(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    chat_dir = patched_app_env["dirs"]["chat_history"]
    session_store = patched_app_env["session_store_cls"](chat_dir)

    at = app_factory().run()
    at.chat_input[0].set_value("Verification filtre huile").run()
    assert not at.exception
    s1 = at.session_state["current_session_id"]
    s1_title = session_store.load_session(s1)["title"]
    assert (chat_dir / f"{s1}.json").is_file()

    del_btn = _find_session_action_button(at, s1, s1_title, "delete")
    assert del_btn is not None, "Expected delete button for active session in sidebar"
    del_btn.click().run()

    assert not at.exception
    assert not (chat_dir / f"{s1}.json").exists()
    assert at.session_state["current_session_id"] != s1
    assert len(at.chat_message) == 0
    assert len(at.main.button) == 3

    at.chat_input[0].set_value("Nouvelle question apres suppression").run()
    assert not at.exception
    assert len(at.chat_message) == 2


# ---------------------------------------------------------------------------
# C7: DB down on Artifacts -> switch to New chat -> query -> inline notice + unlock
# ---------------------------------------------------------------------------

def test_t3_c7_db_down_on_artifacts_switch_to_new_chat_notice_and_unlock(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["store"].raise_on_list = "db"
    patched_app_env["stream"].raise_before_stream = "db"

    at = _navigate(app_factory().run(), "Artifacts")
    assert not at.exception
    art_txt = collect_main_text(at).lower()
    assert "postgresql" in art_txt or "docker" in art_txt
    assert "traceback" not in art_txt
    assert "postgresql://" not in art_txt

    at = _navigate(at, "New chat")
    assert not at.exception
    assert at.chat_input[0].proto.disabled is False

    at.chat_input[0].set_value("Etat de la vanne principale").run()
    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False
    notice = collect_main_text(at.chat_message[-1]).lower()
    assert "postgresql" in notice or "docker" in notice


# ---------------------------------------------------------------------------
# C8: @st.dialog Cancel vs cross-page nav vs Confirm
# ---------------------------------------------------------------------------

def test_t3_c8_dialog_cancel_vs_confirm_across_page_navigation(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    store.seed_document("doc_keep.pdf", image_count=1)
    store.seed_document("doc_remove.pdf", image_count=1)

    at = _navigate(app_factory().run(), "Artifacts")
    keep_del_btn = _find_artifact_delete_button(at, store, "doc_keep.pdf")
    assert keep_del_btn is not None
    keep_del_btn.click().run()
    assert len(at.get("dialog")) == 1

    at = _click_dialog_button(at, "cancel", "annuler", "non")
    assert not at.exception
    assert len(at.get("dialog")) == 0
    assert "doc_keep.pdf" in store.docs
    assert "doc_remove.pdf" in store.docs

    at = _navigate(at, "Tickets")
    at = _navigate(at, "New chat")
    at = _navigate(at, "Artifacts")
    assert not at.exception
    assert len(at.get("dialog")) == 0

    remove_del_btn = _find_artifact_delete_button(at, store, "doc_remove.pdf")
    assert remove_del_btn is not None
    remove_del_btn.click().run()
    assert len(at.get("dialog")) == 1
    assert "doc_remove.pdf" in collect_all_text(at)

    at = _click_dialog_button(at, "confirm", "supprimer", "oui", "delete", "valider")
    assert not at.exception
    assert "doc_remove.pdf" not in store.docs
    assert "doc_keep.pdf" in store.docs

    at = _navigate(at, "Connectors")
    at = _navigate(at, "Artifacts")
    assert not at.exception
    assert len(at.get("dialog")) == 0
    assert find_emojis(collect_all_text(at)) == []
