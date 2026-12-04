"""Tier 1 happy-path E2E tests for navigation, chrome, locking, placeholders, and design (F1-F4, F10, F11, F18)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any, Callable

from fakes import (
    LEGACY_FORM_STRINGS,
    collect_all_text,
    collect_main_text,
    collect_sidebar_text,
    extract_style_blocks,
    find_button,
    find_emojis,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# F1: Remove legacy QA form
# ---------------------------------------------------------------------------

def test_f1_initial_chat_has_no_question_technique_label(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    text = collect_all_text(at)
    assert "Question technique" not in text


def test_f1_initial_chat_has_no_photo_ou_schema_label(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    text = collect_all_text(at)
    assert "Photo ou schema" not in text
    assert "Photo ou sch\u00e9ma" not in text


def test_f1_initial_chat_has_no_rechercher_button(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert all("Rechercher une r" not in lbl for lbl in labels)


def test_f1_initial_chat_has_zero_st_form_elements(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    assert len(at.get("form")) == 0
    assert len(at.form_submit_button) == 0


def test_f1_chat_submit_and_rerun_never_renders_legacy_form(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    at.chat_input[0].set_value("Verifier la pression nominale").run()
    assert not at.exception
    assert len(at.get("form")) == 0
    text = collect_all_text(at)
    for forbidden in LEGACY_FORM_STRINGS:
        assert forbidden not in text


# ---------------------------------------------------------------------------
# F2: Generation locking (is_generating)
# ---------------------------------------------------------------------------

def test_f2_initial_is_generating_is_false(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False


def test_f2_is_generating_true_disables_chat_input(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    at.session_state["is_generating"] = True
    at.run()
    assert not at.exception
    assert at.chat_input[0].proto.disabled is True


def test_f2_is_generating_true_disables_sidebar_nav_buttons(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    at.session_state["is_generating"] = True
    at.run()
    assert not at.exception
    for nav_label in ("New chat", "Artifacts", "Tickets", "Connectors"):
        btn = find_button(at.sidebar, nav_label, exact=True)
        assert btn is not None, f"Missing sidebar nav button {nav_label!r}"
        assert btn.proto.disabled is True


def test_f2_is_generating_true_disables_starter_chips(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert len(at.main.button) >= 3
    at.session_state["is_generating"] = True
    at.run()
    assert not at.exception
    assert len(at.main.button) >= 3
    for chip in at.main.button[:3]:
        assert chip.proto.disabled is True


def test_f2_normal_stream_completion_resets_is_generating_and_reenables_input(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    at.chat_input[0].set_value("Procedure de purge").run()
    assert not at.exception
    assert at.session_state["is_generating"] is False
    assert at.chat_input[0].proto.disabled is False


# ---------------------------------------------------------------------------
# F3: Sidebar & multi-view navigation
# ---------------------------------------------------------------------------

def test_f3_initial_sidebar_expanded_and_default_chat_page(app_factory: Callable[[], Any]) -> None:
    app_source = (PROJECT_ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert 'initial_sidebar_state="expanded"' in app_source or "initial_sidebar_state='expanded'" in app_source
    at = app_factory().run()
    assert not at.exception
    active = str(at.session_state["active_page"]).lower()
    assert active in {"chat", "accueil"}


def test_f3_sidebar_top_nav_buttons_exact_order(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    assert not at.exception
    labels = [b.label.strip() for b in at.sidebar.button]
    expected = ["New chat", "Artifacts", "Tickets", "Connectors"]
    assert labels[:4] == expected


def test_f3_click_artifacts_switches_to_artifacts_view(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    btn = find_button(at.sidebar, "Artifacts", exact=True)
    assert btn is not None
    btn.click().run()
    assert not at.exception
    assert str(at.session_state["active_page"]).lower() == "artifacts"
    assert "artifacts" in collect_main_text(at).lower()


def test_f3_click_tickets_and_connectors_switches_views(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    tickets_btn = find_button(at.sidebar, "Tickets", exact=True)
    assert tickets_btn is not None
    tickets_btn.click().run()
    assert not at.exception
    assert str(at.session_state["active_page"]).lower() == "tickets"

    connectors_btn = find_button(at.sidebar, "Connectors", exact=True)
    assert connectors_btn is not None
    connectors_btn.click().run()
    assert not at.exception
    assert str(at.session_state["active_page"]).lower() == "connectors"


def test_f3_click_new_chat_from_subpage_creates_fresh_session_and_returns_to_chat(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    at.chat_input[0].set_value("Question initiale").run()
    first_session_id = at.session_state["current_session_id"]

    artifacts_btn = find_button(at.sidebar, "Artifacts", exact=True)
    assert artifacts_btn is not None
    artifacts_btn.click().run()

    new_chat_btn = find_button(at.sidebar, "New chat", exact=True)
    assert new_chat_btn is not None
    new_chat_btn.click().run()
    assert not at.exception
    assert str(at.session_state["active_page"]).lower() == "chat"
    assert at.session_state["current_session_id"] != first_session_id
    assert len(at.chat_message) == 0


# ---------------------------------------------------------------------------
# F4: Chrome hiding preserving stSidebarCollapseButton
# ---------------------------------------------------------------------------

def test_f4_css_hides_deploy_buttons(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert any(sel in css for sel in (".stDeployButton", ".stAppDeployButton", "stAppDeployButton"))


def test_f4_css_hides_st_toolbar(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "stToolbar" in css


def test_f4_css_hides_footer_and_main_menu(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "footer" in css
    assert "#MainMenu" in css or "stMainMenu" in css


def test_f4_css_hides_st_decoration(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert "stDecoration" in css


def test_f4_css_never_hides_header_preserving_sidebar_collapse(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    assert not re.search(r"(?:^|[\s,])header\s*\{[^}]*display\s*:\s*none", css, flags=re.IGNORECASE | re.MULTILINE)
    assert not re.search(r"(?:^|[\s,])header\s*\{[^}]*visibility\s*:\s*hidden", css, flags=re.IGNORECASE | re.MULTILINE)


# ---------------------------------------------------------------------------
# F10: Tickets placeholder page
# ---------------------------------------------------------------------------

def test_f10_tickets_page_renders_without_exceptions(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Tickets", exact=True).click().run()
    assert not at.exception
    assert "tickets" in collect_main_text(at).lower()


def test_f10_tickets_displays_pending_drafts_hitl_section(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Tickets", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "pending drafts" in text or "brouillons" in text
    assert "human-in-the-loop" in text or "hitl" in text or "approbation" in text or "approval" in text


def test_f10_tickets_displays_approved_tickets_section(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Tickets", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "approved tickets" in text or "tickets approuv" in text


def test_f10_tickets_displays_intervention_history_section(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Tickets", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "intervention history" in text or "historique" in text


def test_f10_tickets_mentions_etape_3_clean_empty_state_without_emojis(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Tickets", exact=True).click().run()
    text = collect_main_text(at)
    assert "\u00e9tape 3" in text.lower() or "etape 3" in text.lower()
    assert find_emojis(text) == []


# ---------------------------------------------------------------------------
# F11: Connectors placeholder page
# ---------------------------------------------------------------------------

def test_f11_connectors_page_renders_without_exceptions(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Connectors", exact=True).click().run()
    assert not at.exception
    assert "connectors" in collect_main_text(at).lower() or "connecteurs" in collect_main_text(at).lower()


def test_f11_connectors_displays_messaging_channels_etape_4(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Connectors", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "messaging channels" in text or "canaux de messagerie" in text
    assert "\u00e9tape 4" in text or "etape 4" in text


def test_f11_connectors_lists_telegram_discord_whatsapp(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Connectors", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "telegram" in text
    assert "discord" in text
    assert "whatsapp" in text


def test_f11_connectors_displays_external_mcp_servers_etape_3(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Connectors", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "external mcp" in text or "serveurs mcp" in text
    assert "cmms" in text or "gmao" in text
    assert "fastmcp" in text


def test_f11_connectors_excludes_multimodal_rag_section(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    find_button(at.sidebar, "Connectors", exact=True).click().run()
    text = collect_main_text(at).lower()
    assert "multimodal rag" not in text
    assert "rag multimodal" not in text


# ---------------------------------------------------------------------------
# F18: Design standards, unslop-ui & constraints
# ---------------------------------------------------------------------------

def test_f18_streamlit_config_sets_dark_theme() -> None:
    cfg_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    assert cfg_path.is_file()
    data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert data.get("theme", {}).get("base") == "dark"


def test_f18_zero_emojis_in_rendered_ui_and_src(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    for page in ("Artifacts", "Tickets", "Connectors", "New chat"):
        assert find_emojis(collect_all_text(at)) == []
        find_button(at.sidebar, page, exact=True).click().run()
    assert find_emojis(collect_all_text(at)) == []

    for py_file in (PROJECT_ROOT / "src").rglob("*.py"):
        assert find_emojis(py_file.read_text(encoding="utf-8")) == [], f"Emoji found in {py_file}"


def test_f18_css_has_zero_drop_shadows(app_factory: Callable[[], Any]) -> None:
    at = app_factory().run()
    css = extract_style_blocks(at)
    for match in re.finditer(r"box-shadow\s*:\s*([^;]+);", css, flags=re.IGNORECASE):
        assert match.group(1).strip().lower() == "none"


def test_f18_rendered_ui_has_zero_slop_badges_or_decorative_numbers(
    app_factory: Callable[[], Any],
) -> None:
    at = app_factory().run()
    for nav in ("New chat", "Artifacts", "Tickets", "Connectors"):
        find_button(at.sidebar, nav, exact=True).click().run()
        text = collect_main_text(at)
        assert not re.search(r"\b(?:01|02|03)\s*//", text)
        assert not re.search(r"\b(?:LIVE|BETA|PRO|POPULAR)\b", text)


def test_f18_no_git_directory_created_in_project() -> None:
    assert not (PROJECT_ROOT / ".git").exists()
