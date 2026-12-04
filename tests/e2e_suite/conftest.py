"""Pytest configuration and offline AppTest isolation fixtures for MaintiDoc E2E suite."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Callable, Generator

import pytest
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = Path(__file__).resolve().parent
APP_PATH = PROJECT_ROOT / "src" / "app.py"

for path_entry in (str(PROJECT_ROOT), str(SUITE_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from fakes import FakeE2EVectorStore, FakeStreamHarness  # noqa: E402


@pytest.fixture
def isolated_data_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Redirect all MaintiDoc filesystem paths to per-test tmp_path directories."""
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
    monkeypatch.setattr(cfg, "DATA_DIR", dirs["data"], raising=False)
    monkeypatch.setattr(cfg, "CHAT_HISTORY_DIR", dirs["chat_history"], raising=False)
    monkeypatch.setattr(cfg, "RAW_PDFS_DIR", dirs["raw_pdfs"], raising=False)
    monkeypatch.setattr(cfg, "EXTRACTED_IMAGES_DIR", dirs["extracted_images"], raising=False)
    monkeypatch.setattr(cfg, "TMP_UPLOADS_DIR", dirs["tmp_uploads"], raising=False)
    monkeypatch.setattr(cfg, "POSTGRES_CONNECT_TIMEOUT", 1, raising=False)

    module_attr_map = (
        ("src.session_manager", {"CHAT_HISTORY_DIR": dirs["chat_history"]}),
        (
            "src.ingestion.vector_store",
            {
                "RAW_PDFS_DIR": dirs["raw_pdfs"],
                "EXTRACTED_IMAGES_DIR": dirs["extracted_images"],
                "POSTGRES_CONNECT_TIMEOUT": 1,
            },
        ),
        (
            "src.agent.tools",
            {
                "TMP_UPLOADS_DIR": dirs["tmp_uploads"],
                "EXTRACTED_IMAGES_DIR": dirs["extracted_images"],
            },
        ),
        (
            "src.ui_components",
            {
                "RAW_PDFS_DIR": dirs["raw_pdfs"],
                "EXTRACTED_IMAGES_DIR": dirs["extracted_images"],
                "TMP_UPLOADS_DIR": dirs["tmp_uploads"],
            },
        ),
        (
            "src.app",
            {
                "CHAT_HISTORY_DIR": dirs["chat_history"],
                "RAW_PDFS_DIR": dirs["raw_pdfs"],
                "EXTRACTED_IMAGES_DIR": dirs["extracted_images"],
                "TMP_UPLOADS_DIR": dirs["tmp_uploads"],
            },
        ),
    )
    for mod_name, attr_map in module_attr_map:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            for attr, val in attr_map.items():
                monkeypatch.setattr(mod, attr, val, raising=False)

    session_mod = importlib.import_module("src.session_manager")
    real_session_store = getattr(session_mod, "SessionStore", None)
    if real_session_store is not None:

        class IsolatedSessionStore(real_session_store):  # type: ignore[misc, valid-type]
            def __init__(self, sessions_dir: Path | None = None) -> None:
                super().__init__(sessions_dir=sessions_dir or dirs["chat_history"])

        monkeypatch.setattr(session_mod, "SessionStore", IsolatedSessionStore)

    return dirs


@pytest.fixture
def clear_streamlit_caches() -> Generator[None, None, None]:
    """Ensure st.cache_resource and st.cache_data never leak across tests."""
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def fake_store(isolated_data_dirs: dict[str, Path]) -> FakeE2EVectorStore:
    """Provide an isolated FakeE2EVectorStore bound to tmp_path directories."""
    return FakeE2EVectorStore(
        raw_pdfs_dir=isolated_data_dirs["raw_pdfs"],
        extracted_images_dir=isolated_data_dirs["extracted_images"],
    )


@pytest.fixture
def fake_stream(fake_store: FakeE2EVectorStore) -> FakeStreamHarness:
    """Provide a deterministic FakeStreamHarness wired to fake_store."""
    return FakeStreamHarness(vector_store=fake_store)


@pytest.fixture
def patched_app_env(
    isolated_data_dirs: dict[str, Path],
    clear_streamlit_caches: None,
    fake_store: FakeE2EVectorStore,
    fake_stream: FakeStreamHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Patch contracted backend seams so AppTest runs completely offline."""
    vs_mod = importlib.import_module("src.ingestion.vector_store")
    rag_mod = importlib.import_module("src.agent.rag_agent")
    session_mod = importlib.import_module("src.session_manager")

    real_vector_store_cls = vs_mod.MaintiDocVectorStore
    real_stream_maintidoc = rag_mod.stream_maintidoc
    real_ask_maintidoc = rag_mod.ask_maintidoc

    monkeypatch.setattr(vs_mod, "MaintiDocVectorStore", lambda *a, **kw: fake_store)
    monkeypatch.setattr(rag_mod, "stream_maintidoc", fake_stream.stream_maintidoc, raising=False)
    monkeypatch.setattr(rag_mod, "ask_maintidoc", fake_stream.ask_maintidoc, raising=False)

    app_mod = sys.modules.get("src.app")
    if app_mod is not None:
        monkeypatch.setattr(app_mod, "get_vector_store", lambda: fake_store, raising=False)
        monkeypatch.setattr(
            app_mod,
            "get_session_manager",
            lambda: session_mod.SessionStore(isolated_data_dirs["chat_history"]),
            raising=False,
        )
        monkeypatch.setattr(app_mod, "stream_maintidoc_fn", fake_stream.stream_maintidoc, raising=False)

    return {
        "dirs": isolated_data_dirs,
        "store": fake_store,
        "stream": fake_stream,
        "session_store_cls": getattr(session_mod, "SessionStore", None),
        "real_vector_store_cls": real_vector_store_cls,
        "real_stream_maintidoc": real_stream_maintidoc,
        "real_ask_maintidoc": real_ask_maintidoc,
        "app_path": APP_PATH,
    }


@pytest.fixture
def app_factory(patched_app_env: dict[str, Any]) -> Callable[[], Any]:
    """Factory creating isolated AppTest instances targeting APP_PATH."""
    from streamlit.testing.v1 import AppTest

    def _create() -> Any:
        st.cache_resource.clear()
        return AppTest.from_file(APP_PATH, default_timeout=15)

    return _create
