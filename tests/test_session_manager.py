"""Unit tests for local JSON session persistence in src/session_manager.py."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from src import session_manager
from src.session_manager import DEFAULT_SESSION_TITLE, SessionStore


def test_create_and_load_session_matches_schema(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    created = store.create_session()

    assert len(created["id"]) == 12
    int(created["id"], 16)
    assert created["title"] == DEFAULT_SESSION_TITLE
    assert created["pinned"] is False
    assert created["messages"] == []
    assert datetime.fromisoformat(created["created_at"]).tzinfo is not None
    assert datetime.fromisoformat(created["updated_at"]).tzinfo is not None

    loaded = store.load_session(created["id"])
    assert loaded == created

    sample_path = tmp_path / "f0203e6be2b3.json"
    sample_path.write_text(
        json.dumps(
            {
                "id": "f0203e6be2b3",
                "title": "Nouvelle discussion",
                "created_at": "2026-11-27T22:58:33.395419+00:00",
                "updated_at": "2026-11-27T22:58:33.395419+00:00",
                "pinned": False,
                "messages": [],
            }
        ),
        encoding="utf-8",
    )
    sample_loaded = store.load_session("f0203e6be2b3")
    assert sample_loaded is not None
    assert sample_loaded["id"] == "f0203e6be2b3"
    assert store.load_session("missing_session") is None

    corrupt_path = tmp_path / "corrupt1234.json"
    corrupt_path.write_text("{not-valid-json", encoding="utf-8")
    assert store.load_session("corrupt1234") is None


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "abc",
        "a" * 65,
        "../evil",
        "a/b",
        "a\\b",
        "a:b",
        "abcd\n",
        "bad.id",
        "bad id",
    ],
)
def test_session_id_validation_rejects_traversal_and_bad_ids(tmp_path: Path, bad_id: str) -> None:
    store = SessionStore(tmp_path)
    with pytest.raises(ValueError):
        store.load_session(bad_id)
    with pytest.raises(ValueError):
        store.save_session({"id": bad_id, "title": "Test", "messages": []})
    with pytest.raises(ValueError):
        store.toggle_pin(bad_id)
    with pytest.raises(ValueError):
        store.delete_session(bad_id)


def test_atomic_save_cleans_up_temp_files_on_failure(tmp_path: Path, monkeypatch: Any) -> None:
    store = SessionStore(tmp_path)
    session = store.create_session("Initial title")
    session_file = tmp_path / f"{session['id']}.json"
    original_raw = session_file.read_text(encoding="utf-8")

    def fail_replace(src: Any, dst: Any) -> None:
        raise OSError("Simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)

    session["title"] = "Modified title"
    with pytest.raises(OSError, match="Simulated replace failure"):
        store.save_session(session)

    assert session_file.read_text(encoding="utf-8") == original_raw
    assert list(tmp_path.glob("*.tmp")) == []


def test_list_sessions_filtering_and_sorting(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    s1 = store.create_session("Older unpinned")
    s2 = store.create_session("Newer pinned")
    s3 = store.create_session("Middle unpinned")

    s1["updated_at"] = "2026-11-27T10:00:00+00:00"
    s2["updated_at"] = "2026-11-27T12:00:00+00:00"
    s2["pinned"] = True
    s3["updated_at"] = "2026-11-27T11:00:00+00:00"

    store.save_session(s1, touch_updated_at=False)
    store.save_session(s2, touch_updated_at=False)
    store.save_session(s3, touch_updated_at=False)

    (tmp_path / "ignore.tmp").write_text("{}", encoding="utf-8")
    (tmp_path / "bad.name.json").write_text("{}", encoding="utf-8")

    all_recent = store.list_sessions(sort_order="recent")
    assert [s["id"] for s in all_recent] == [s2["id"], s3["id"], s1["id"]]

    all_old = store.list_sessions(sort_order="old")
    assert [s["id"] for s in all_old] == [s1["id"], s3["id"], s2["id"]]

    pinned_only = store.list_sessions(pinned=True)
    assert [s["id"] for s in pinned_only] == [s2["id"]]

    unpinned_only = store.list_sessions(pinned=False, sort_order="recent")
    assert [s["id"] for s in unpinned_only] == [s3["id"], s1["id"]]

    with pytest.raises(ValueError):
        store.list_sessions(sort_order="invalid")  # type: ignore[arg-type]


def test_toggle_pin_and_delete_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create_session()
    assert session["pinned"] is False

    toggled = store.toggle_pin(session["id"])
    assert toggled is not None
    assert toggled["pinned"] is True

    toggled_back = store.toggle_pin(session["id"])
    assert toggled_back is not None
    assert toggled_back["pinned"] is False

    assert store.toggle_pin("missing1234") is None
    assert store.delete_session(session["id"]) is True
    assert store.delete_session(session["id"]) is False


def test_append_message_preserves_timestamps_and_auto_titles(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    s_text = store.create_session()
    original_created = s_text["created_at"]
    long_prompt = "Comment verifier la pression hydraulique sur la pompe principale P-104 avant demarrage ?"
    updated = store.append_message(
        s_text["id"],
        "user",
        long_prompt,
        attachments=[{"name": "pompe.png", "type": "image", "path": "data/tmp_uploads/pompe.png"}],
    )
    assert updated["created_at"] == original_created
    assert updated["updated_at"] >= s_text["updated_at"]
    assert updated["title"] != DEFAULT_SESSION_TITLE
    assert len(updated["title"]) <= 60
    assert updated["title"].endswith("...")
    assert len(updated["messages"]) == 1
    assert updated["messages"][0]["attachments"][0]["name"] == "pompe.png"

    first_title = updated["title"]
    updated2 = store.append_message(
        s_text["id"],
        "assistant",
        "Verification terminee.",
        citations=[{"doc_name": "manual.pdf", "page_number": 2}],
        images=[{"image_path": "data/extracted_images/manual/page_2_img_1.png"}],
        error_service=None,
    )
    assert updated2["title"] == first_title
    assert updated2["messages"][1]["citations"][0]["doc_name"] == "manual.pdf"

    # Whitespace-only prompt without attachments keeps default title
    s_ws = store.create_session()
    after_ws = store.append_message(s_ws["id"], "user", "   \n\t  ")
    assert after_ws["title"] == DEFAULT_SESSION_TITLE

    # Attachment-only prompt derives title from attachment filename
    s_att = store.create_session()
    after_att = store.append_message(
        s_att["id"],
        "user",
        "   ",
        attachments=[{"name": "C:/tmp/schema_electrique.png", "type": "image", "path": "x"}],
    )
    assert after_att["title"] == "schema_electrique.png"

    # Custom title is not overwritten
    s_custom = store.create_session("Mon titre personnalise")
    after_custom = store.append_message(s_custom["id"], "user", "Premier message")
    assert after_custom["title"] == "Mon titre personnalise"

    with pytest.raises(ValueError):
        store.append_message(s_text["id"], "system", "Should reject")
    with pytest.raises(FileNotFoundError):
        store.append_message("missing1234", "user", "Hello")


def test_convenience_functions_respect_monkeypatched_dir(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(session_manager, "CHAT_HISTORY_DIR", tmp_path)

    created = session_manager.create_session()
    appended = session_manager.append_message(created["id"], "user", "Question pompe")
    assert appended["title"] == "Question pompe"

    pinned = session_manager.toggle_pin(created["id"])
    assert pinned is not None and pinned["pinned"] is True

    listed = session_manager.list_sessions(pinned=True)
    assert len(listed) == 1 and listed[0]["id"] == created["id"]

    loaded = session_manager.load_session(created["id"])
    assert loaded is not None and len(loaded["messages"]) == 1

    assert session_manager.delete_session(created["id"]) is True
    assert session_manager.load_session(created["id"]) is None


def test_load_session_normalizes_null_message_content_to_empty_string(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session_file = tmp_path / "nullmsg1.json"
    session_file.write_text(
        json.dumps(
            {
                "id": "nullmsg1",
                "title": "Null content test",
                "created_at": "2026-11-28T00:00:00+00:00",
                "updated_at": "2026-11-28T00:00:00+00:00",
                "pinned": False,
                "messages": [
                    {"role": "user", "content": None},
                    {"role": "assistant"},
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = store.load_session("nullmsg1")
    assert loaded is not None
    assert len(loaded["messages"]) == 2
    assert loaded["messages"][0]["content"] == ""
    assert loaded["messages"][1]["content"] == ""
