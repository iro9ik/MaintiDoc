"""Tier 1 happy-path E2E tests for Artifacts, ingestion progress, and atomic delete (F7, F8, F9)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable

from fakes import (
    FakeE2EVectorStore,
    build_minimal_pdf,
    build_minimal_png,
    collect_all_text,
    collect_main_text,
    find_button,
)


def _navigate_to_artifacts(at: Any) -> Any:
    btn = find_button(at.sidebar, "Artifacts", exact=True)
    assert btn is not None
    return btn.click().run()


# ---------------------------------------------------------------------------
# F7: Artifacts backend stats, created_at & page UI
# ---------------------------------------------------------------------------

def test_f7_get_artifact_stats_returns_exact_contracted_keys(fake_store: FakeE2EVectorStore) -> None:
    fake_store.seed_document("manual_a.pdf", text_chunks=5, table_chunks=2, image_count=3)
    fake_store.seed_document("manual_b.pdf", text_chunks=3, table_chunks=1, image_count=2)

    stats = fake_store.get_artifact_stats()
    assert stats == {
        "total_artifacts": 2,
        "total_text_chunks": 8,
        "total_table_chunks": 3,
        "total_images": 5,
    }


def test_f7_list_indexed_documents_includes_created_at(fake_store: FakeE2EVectorStore) -> None:
    fake_store.seed_document("manual_a.pdf", created_at="2026-11-20T12:00:00+00:00")
    docs = fake_store.list_indexed_documents()
    assert len(docs) == 1
    assert docs[0]["doc_name"] == "manual_a.pdf"
    assert docs[0]["created_at"] == "2026-11-20T12:00:00+00:00"


def test_f7_artifacts_page_uses_artifacts_terminology_not_documents_pdf(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["store"].seed_document("pompe_h100.pdf")
    at = _navigate_to_artifacts(app_factory().run())
    assert not at.exception
    text = collect_main_text(at)
    assert "Artifacts" in text
    assert "Documents PDF" not in text
    assert "Documents index\u00e9s" not in text
    assert "PDFs / Documents" not in text


def test_f7_artifacts_page_displays_all_four_summary_stats(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["store"].seed_document("alpha.pdf", text_chunks=7, table_chunks=2, image_count=4)
    patched_app_env["store"].seed_document("beta.pdf", text_chunks=5, table_chunks=1, image_count=3)
    at = _navigate_to_artifacts(app_factory().run())
    assert not at.exception

    # Values could appear in st.metric or HTML/markdown stat cards
    metric_vals = [str(m.value) for m in at.metric]
    joined = " ".join(metric_vals) + "\n" + collect_main_text(at)
    for expected_num in ("2", "12", "3", "7"):
        assert expected_num in joined


def test_f7_artifacts_page_lists_each_indexed_manual_with_counts_and_date(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["store"].seed_document(
        "compressor_c40.pdf",
        text_chunks=9,
        table_chunks=2,
        image_count=3,
        created_at="2026-11-25T14:30:00+00:00",
    )
    at = _navigate_to_artifacts(app_factory().run())
    assert not at.exception
    text = collect_main_text(at)
    assert "compressor_c40.pdf" in text
    assert "2026-11-25" in text or "25/11/2026" in text or "25 nov" in text.lower()


# ---------------------------------------------------------------------------
# F8: Ingestion progress hooks & monochrome SVG progress ring
# ---------------------------------------------------------------------------

def test_f8_parse_pdf_accepts_progress_callback_without_fitz_warning(tmp_path: Path) -> None:
    from src.ingestion.pdf_parser import parse_pdf

    parser_path = Path(__file__).resolve().parents[2] / "src" / "ingestion" / "pdf_parser.py"
    tree = ast.parse(parser_path.read_text(encoding="utf-8"))
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_from = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "pymupdf" in imported_modules
    assert "fitz" not in imported_modules
    assert "fitz" not in imported_from

    pdf_path = build_minimal_pdf(tmp_path / "turbine.pdf", num_images=1)
    events: list[tuple[str, int, int]] = []
    chunks, images = parse_pdf(
        pdf_path,
        output_images_dir=tmp_path / "out_imgs",
        progress_callback=lambda phase, done, total: events.append((phase, done, total)),
    )

    assert len(chunks) >= 1
    assert len(images) >= 1
    assert any(phase == "parsing" for phase, _, _ in events)


def test_f8_ingest_pdf_emits_progress_phases_done_total(
    tmp_path: Path,
    fake_store: FakeE2EVectorStore,
) -> None:
    pdf_path = build_minimal_pdf(tmp_path / "chiller_v2.pdf", num_images=2)
    events: list[tuple[str, int, int]] = []
    stats = fake_store.ingest_pdf(
        pdf_path,
        progress_callback=lambda phase, done, total: events.append((phase, done, total)),
    )
    assert stats["doc_name"] == "chiller_v2.pdf"
    phases_seen = {phase for phase, _, _ in events}
    assert {"parsing", "images", "embedding", "storing"}.issubset(phases_seen)


def test_f8_render_progress_ring_emits_monochrome_svg_circle_with_dasharray() -> None:
    from streamlit.testing.v1 import AppTest

    code = """
from src.ui_components import render_progress_ring
render_progress_ring(0.5, "embedding", 5, 10, eta_seconds=4.2)
"""
    at = AppTest.from_string(code, default_timeout=10).run()
    assert not at.exception
    rendered = "\n".join(m.value for m in list(at.markdown) + list(at.html))
    assert "<svg" in rendered.lower()
    assert "<circle" in rendered.lower()
    assert "stroke-dasharray" in rendered
    assert "stroke-dashoffset" in rendered


def test_f8_render_progress_ring_displays_phase_chunks_and_eta() -> None:
    from streamlit.testing.v1 import AppTest

    code = """
from src.ui_components import render_progress_ring
render_progress_ring(0.4, "embedding", 4, 10, eta_seconds=6.0)
"""
    at = AppTest.from_string(code, default_timeout=10).run()
    assert not at.exception
    rendered = "\n".join(m.value for m in list(at.markdown) + list(at.html))
    assert "embedding" in rendered.lower()
    assert "4 / 10" in rendered or "4/10" in rendered
    assert "6" in rendered


def test_f8_artifacts_file_uploader_accepts_pdf_and_triggers_ingestion(
    tmp_path: Path,
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    pdf_path = build_minimal_pdf(tmp_path / "boiler_manual.pdf", num_images=1)
    at = _navigate_to_artifacts(app_factory().run())
    assert len(at.file_uploader) >= 1
    uploader = at.file_uploader[0]
    assert "pdf" in [ext.lower().lstrip(".") for ext in uploader.allowed_type]

    uploader.upload("boiler_manual.pdf", pdf_path.read_bytes(), "application/pdf").run()
    # If an explicit ingest button exists alongside uploader, click it; otherwise auto-ingest already ran
    if not any(c["doc_name"] == "boiler_manual.pdf" for c in patched_app_env["store"].ingest_calls):
        ingest_btn = find_button(at.main, "ingest", "index", "import", "ajouter", "analyser")
        if ingest_btn is not None:
            ingest_btn.click().run()

    assert not at.exception
    assert any(c["doc_name"] == "boiler_manual.pdf" for c in patched_app_env["store"].ingest_calls)
    assert "boiler_manual.pdf" in collect_main_text(at)


# ---------------------------------------------------------------------------
# F9: Atomic artifact delete backend & @st.dialog confirmation modal
# ---------------------------------------------------------------------------

def test_f9_delete_artifact_removes_db_entry_and_raw_pdf(fake_store: FakeE2EVectorStore) -> None:
    fake_store.seed_document("obsolete.pdf", image_count=1)
    raw_pdf = fake_store.raw_pdfs_dir / "obsolete.pdf"
    assert raw_pdf.is_file()

    result = fake_store.delete_artifact("obsolete.pdf")
    assert result["deleted"] is True
    assert "obsolete.pdf" not in fake_store.docs
    assert not raw_pdf.exists()


def test_f9_delete_artifact_removes_extracted_images_dir(fake_store: FakeE2EVectorStore) -> None:
    fake_store.seed_document("obsolete_img.pdf", image_count=2)
    img_dir = fake_store.extracted_images_dir / "obsolete_img"
    assert img_dir.is_dir()
    assert len(list(img_dir.glob("*.png"))) == 2

    fake_store.delete_artifact("obsolete_img.pdf")
    assert not img_dir.exists()


def test_f9_clicking_artifact_delete_opens_confirmation_dialog(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    patched_app_env["store"].seed_document("valve_guide.pdf")
    at = _navigate_to_artifacts(app_factory().run())
    del_btn = find_button(at.main, "delete", "suppr")
    assert del_btn is not None
    del_btn.click().run()

    assert not at.exception
    assert len(at.get("dialog")) == 1
    assert "valve_guide.pdf" in collect_all_text(at)


def test_f9_confirming_dialog_calls_delete_artifact_and_cleans_disk(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    store.seed_document("target_doc.pdf", image_count=1)
    at = _navigate_to_artifacts(app_factory().run())

    find_button(at.main, "delete", "suppr").click().run()
    assert len(at.get("dialog")) == 1

    confirm_btn = find_button(at.get("dialog")[0], "confirm", "supprimer", "oui", "delete")
    if confirm_btn is None:
        # Fallback if dialog widgets are lifted into root button list
        confirm_btn = [b for b in at.button if any(w in b.label.lower() for w in ("confirm", "oui", "valider"))][0]
    confirm_btn.click().run()

    assert not at.exception
    assert "target_doc.pdf" in store.delete_calls
    assert "target_doc.pdf" not in store.docs
    assert not (store.raw_pdfs_dir / "target_doc.pdf").exists()


def test_f9_cancelling_dialog_keeps_artifact_on_db_and_disk(
    patched_app_env: dict[str, Any],
    app_factory: Callable[[], Any],
) -> None:
    store: FakeE2EVectorStore = patched_app_env["store"]
    store.seed_document("keep_doc.pdf", image_count=1)
    at = _navigate_to_artifacts(app_factory().run())

    find_button(at.main, "delete", "suppr").click().run()
    assert len(at.get("dialog")) == 1

    cancel_btn = find_button(at.get("dialog")[0], "cancel", "annuler", "non")
    if cancel_btn is None:
        cancel_btn = [b for b in at.button if any(w in b.label.lower() for w in ("cancel", "annuler"))][0]
    cancel_btn.click().run()

    assert not at.exception
    assert "keep_doc.pdf" in store.docs
    assert (store.raw_pdfs_dir / "keep_doc.pdf").is_file()
    assert len(at.get("dialog")) == 0
