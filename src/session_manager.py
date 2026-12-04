"""Local JSON session persistence for MaintiDoc chat history."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
import threading
import uuid
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.config import CHAT_HISTORY_DIR

DEFAULT_SESSION_TITLE = "Nouvelle discussion"
_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{4,64}\Z")
_WINDOWS_RESERVED_IDS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_ALLOWED_ROLES = {"user", "assistant"}
_ALLOWED_SORT_ORDERS = {"recent", "old"}
_MAX_TITLE_LEN = 60
_MAX_SESSION_FILE_BYTES = 10 * 1024 * 1024
_logger = logging.getLogger(__name__)


class _DirLockBox:
    """Weakly-cacheable container holding a re-entrant lock per session directory."""

    def __init__(self) -> None:
        self.lock = threading.RLock()


_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: weakref.WeakValueDictionary[Path, _DirLockBox] = weakref.WeakValueDictionary()


def _acquire_dir_lock_box(sessions_dir: Path) -> _DirLockBox:
    key = sessions_dir.resolve()
    with _DIR_LOCKS_GUARD:
        box = _DIR_LOCKS.get(key)
        if box is None:
            box = _DirLockBox()
            _DIR_LOCKS[key] = box
        return box


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_timestamp(value: Any) -> datetime:
    if isinstance(value, str) and value.strip():
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(normalized)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return datetime.min.replace(tzinfo=timezone.utc)


def _truncate_title(raw_text: str, max_len: int = _MAX_TITLE_LEN) -> str:
    cleaned = " ".join(raw_text.split())
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _normalize_dict_list(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    return [copy.deepcopy(item) for item in items if isinstance(item, dict)]


def _normalize_message(raw: dict[str, Any], default_ts: str) -> dict[str, Any]:
    role = str(raw.get("role", "")).strip()
    if role not in _ALLOWED_ROLES:
        raise ValueError(f"Invalid message role: {role!r}")

    raw_error_service = raw.get("error_service")
    if isinstance(raw_error_service, str):
        error_service: str | None = raw_error_service.strip() or None
    elif raw_error_service is None:
        error_service = None
    else:
        error_service = str(raw_error_service).strip() or None

    created_at = raw.get("created_at")
    created_at_str = str(created_at) if isinstance(created_at, str) and created_at.strip() else default_ts

    raw_content = raw.get("content")
    content = "" if raw_content is None else str(raw_content)

    return {
        "role": role,
        "content": content,
        "created_at": created_at_str,
        "attachments": _normalize_dict_list(raw.get("attachments")),
        "citations": _normalize_dict_list(raw.get("citations")),
        "images": _normalize_dict_list(raw.get("images")),
        "error_service": error_service,
    }


def _derive_auto_title(content: str, attachments: list[dict[str, Any]] | None) -> str:
    text_title = _truncate_title(content or "")
    if text_title:
        return text_title

    if attachments:
        for att in attachments:
            if not isinstance(att, dict):
                continue
            raw_name = str(att.get("name", "")).strip()
            if raw_name:
                safe_name = Path(raw_name).name.strip()
                att_title = _truncate_title(safe_name)
                if att_title:
                    return att_title

    return DEFAULT_SESSION_TITLE


class SessionStore:
    """Deep repository managing chat sessions under data/chat_history/<session_id>.json."""

    def __init__(self, sessions_dir: Path | str = CHAT_HISTORY_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)
        self._lock_box = _acquire_dir_lock_box(self.sessions_dir)
        self._lock = self._lock_box.lock

    def _validate_session_id(self, session_id: Any) -> str:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        if session_id.upper() in _WINDOWS_RESERVED_IDS:
            raise ValueError(f"Invalid session_id (reserved name): {session_id!r}")
        return session_id

    def _session_path(self, session_id: str) -> Path:
        valid_id = self._validate_session_id(session_id)
        base = self.sessions_dir.resolve()
        raw_target = base / f"{valid_id}.json"
        if raw_target.is_symlink():
            raise ValueError(f"Session path must not be a symlink: {session_id!r}")
        target = raw_target.resolve()
        if not target.is_relative_to(base) or target.parent != base:
            raise ValueError(f"Session path escapes sessions directory: {session_id!r}")
        return target

    def _normalize_session(self, raw: dict[str, Any]) -> dict[str, Any]:
        session_id = self._validate_session_id(raw.get("id"))
        now = _utc_now_iso()

        raw_created = raw.get("created_at")
        created_at = str(raw_created) if isinstance(raw_created, str) and raw_created.strip() else now
        raw_updated = raw.get("updated_at")
        updated_at = str(raw_updated) if isinstance(raw_updated, str) and raw_updated.strip() else created_at

        raw_title = raw.get("title")
        title = " ".join(str(raw_title).split()) if isinstance(raw_title, str) else ""
        if not title:
            title = DEFAULT_SESSION_TITLE

        raw_messages = raw.get("messages")
        messages: list[dict[str, Any]] = []
        if isinstance(raw_messages, list):
            for msg in raw_messages:
                if isinstance(msg, dict):
                    messages.append(_normalize_message(msg, created_at))

        return {
            "id": session_id,
            "title": title,
            "created_at": created_at,
            "updated_at": updated_at,
            "pinned": bool(raw.get("pinned", False)),
            "messages": messages,
        }

    def _atomic_write_json(self, target: Path, payload: dict[str, Any]) -> None:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.sessions_dir,
                prefix=f".{target.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(payload, tmp, ensure_ascii=False, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def create_session(self, title: str = DEFAULT_SESSION_TITLE) -> dict[str, Any]:
        with self._lock:
            session_id = uuid.uuid4().hex[:12]
            now = _utc_now_iso()
            cleaned_title = " ".join((title or "").split()) or DEFAULT_SESSION_TITLE
            session = {
                "id": session_id,
                "title": cleaned_title,
                "created_at": now,
                "updated_at": now,
                "pinned": False,
                "messages": [],
            }
            target = self._session_path(session_id)
            self._atomic_write_json(target, session)
            return copy.deepcopy(session)

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            path = self._session_path(session_id)
            if path.is_symlink():
                raise ValueError(f"Session path must not be a symlink: {session_id!r}")
            if not path.is_file():
                return None
            try:
                if path.stat().st_size > _MAX_SESSION_FILE_BYTES:
                    _logger.warning("Skipping oversized session file: %s", path.name)
                    return None
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if not isinstance(raw, dict):
                return None
            if raw.get("id") != session_id:
                return None
            try:
                return self._normalize_session(raw)
            except ValueError:
                return None

    def save_session(
        self,
        session: dict[str, Any],
        *,
        touch_updated_at: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(session, dict):
            raise ValueError("session must be a dictionary")
        with self._lock:
            normalized = self._normalize_session(session)
            if touch_updated_at:
                normalized["updated_at"] = _utc_now_iso()
            target = self._session_path(normalized["id"])
            self._atomic_write_json(target, normalized)
            return copy.deepcopy(normalized)

    def list_sessions(
        self,
        pinned: bool | None = None,
        sort_order: Literal["recent", "old"] = "recent",
    ) -> list[dict[str, Any]]:
        if sort_order not in _ALLOWED_SORT_ORDERS:
            raise ValueError(f"Invalid sort_order: {sort_order!r}")
        with self._lock:
            if not self.sessions_dir.is_dir():
                return []

            sessions: list[dict[str, Any]] = []
            for path in self.sessions_dir.glob("*.json"):
                if path.is_symlink():
                    continue
                if not _SESSION_ID_RE.fullmatch(path.stem):
                    continue
                try:
                    session = self.load_session(path.stem)
                except ValueError:
                    continue
                if session is None:
                    continue
                if pinned is not None and bool(session.get("pinned", False)) is not pinned:
                    continue
                sessions.append(session)

            sessions.sort(
                key=lambda s: (
                    _parse_iso_timestamp(s.get("updated_at") or s.get("created_at")),
                    str(s.get("id", "")),
                ),
                reverse=(sort_order == "recent"),
            )
            return sessions

    def toggle_pin(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self.load_session(session_id)
            if session is None:
                return None
            session["pinned"] = not bool(session.get("pinned", False))
            return self.save_session(session)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            path = self._session_path(session_id)
            if not path.is_file():
                return False
            path.unlink()
            return True

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        error_service: str | None = None,
    ) -> dict[str, Any]:
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"Invalid message role: {role!r}")

        with self._lock:
            session = self.load_session(session_id)
            if session is None:
                raise FileNotFoundError(f"Session not found: {session_id}")

            now = _utc_now_iso()
            message = _normalize_message(
                {
                    "role": role,
                    "content": content,
                    "created_at": now,
                    "attachments": attachments or [],
                    "citations": citations or [],
                    "images": images or [],
                    "error_service": error_service,
                },
                now,
            )

            if role == "user" and session.get("title") == DEFAULT_SESSION_TITLE:
                session["title"] = _derive_auto_title(message["content"], message["attachments"])

            session["messages"].append(message)
            session["updated_at"] = now
            return self.save_session(session, touch_updated_at=False)


def _get_store(sessions_dir: Path | str | None = None) -> SessionStore:
    return SessionStore(CHAT_HISTORY_DIR if sessions_dir is None else sessions_dir)


def create_session(
    title: str = DEFAULT_SESSION_TITLE,
    *,
    sessions_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Create and persist a new chat session."""
    return _get_store(sessions_dir).create_session(title=title)


def load_session(
    session_id: str,
    *,
    sessions_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Load an existing chat session by ID, or return None if missing."""
    return _get_store(sessions_dir).load_session(session_id)


def save_session(
    session: dict[str, Any],
    *,
    touch_updated_at: bool = True,
    sessions_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Persist a session dictionary atomically."""
    return _get_store(sessions_dir).save_session(session, touch_updated_at=touch_updated_at)


def list_sessions(
    pinned: bool | None = None,
    sort_order: Literal["recent", "old"] = "recent",
    *,
    sessions_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List persisted sessions filtered by pin state and ordered by timestamp."""
    return _get_store(sessions_dir).list_sessions(pinned=pinned, sort_order=sort_order)


def toggle_pin(
    session_id: str,
    *,
    sessions_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Toggle the pinned flag for a persisted session."""
    return _get_store(sessions_dir).toggle_pin(session_id)


def delete_session(
    session_id: str,
    *,
    sessions_dir: Path | str | None = None,
) -> bool:
    """Delete a persisted session JSON file if it exists."""
    return _get_store(sessions_dir).delete_session(session_id)


def append_message(
    session_id: str,
    role: str,
    content: str,
    *,
    attachments: list[dict[str, Any]] | None = None,
    citations: list[dict[str, Any]] | None = None,
    images: list[dict[str, Any]] | None = None,
    error_service: str | None = None,
    sessions_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Append a message to a session and auto-title from the first user turn."""
    return _get_store(sessions_dir).append_message(
        session_id,
        role,
        content,
        attachments=attachments,
        citations=citations,
        images=images,
        error_service=error_service,
    )
