"""Session model, atomic JSON persistence and per-session locking."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import InvalidSession, SessionNotFound

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_MAX_TITLE = 80
_MAX_MESSAGES = 2000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def derive_title(text: str, limit: int = 26) -> str:
    clean = " ".join(text.split())
    if not clean:
        return "新会话"
    return clean[:limit] + ("…" if len(clean) > limit else "")


@dataclass(slots=True)
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    turn_count: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    compressed_events: int = 0
    version: int = 1

    @classmethod
    def create(cls, title: str | None = None) -> "Session":
        now = utc_now()
        clean_title = " ".join((title or "新会话").split())[:_MAX_TITLE] or "新会话"
        return cls(
            id=new_id("s"),
            title=clean_title,
            created_at=now,
            updated_at=now,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        if not isinstance(data, dict):
            raise InvalidSession("会话数据格式不合法")
        session_id = data.get("id")
        if not isinstance(session_id, str) or not _SESSION_RE.fullmatch(session_id):
            raise InvalidSession("会话 ID 不合法")
        messages = data.get("messages", [])
        if not isinstance(messages, list):
            raise InvalidSession("会话消息格式不合法")
        return cls(
            id=session_id,
            title=str(data.get("title") or "新会话")[:_MAX_TITLE],
            created_at=str(data.get("created_at") or utc_now()),
            updated_at=str(data.get("updated_at") or utc_now()),
            turn_count=int(data.get("turn_count") or 0),
            messages=[message for message in messages if isinstance(message, dict)],
            summary=str(data.get("summary") or ""),
            compressed_events=max(0, int(data.get("compressed_events") or 0)),
            version=int(data.get("version") or 1),
        )

    def to_dict(self, *, include_messages: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "turn_count": self.turn_count,
            "summary": self.summary,
            "compressed_events": self.compressed_events,
            "message_count": len(self.messages),
        }
        if include_messages:
            payload["messages"] = self.messages
        return payload

    def public_dict(self, *, include_messages: bool = True) -> dict[str, Any]:
        payload = self.to_dict(include_messages=include_messages)
        payload["memory"] = {
            "message_count": len(self.messages),
            "compressed_events": min(self.compressed_events, len(self.messages)),
            "summary_chars": len(self.summary),
            "has_summary": bool(self.summary),
        }
        return payload

    def add_message(
        self,
        role: str,
        content: str = "",
        *,
        thought: str = "",
        kind: str = "message",
        tool_call: dict[str, Any] | None = None,
        tool_result: dict[str, Any] | None = None,
        tool_name: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if len(self.messages) >= _MAX_MESSAGES:
            raise InvalidSession("会话消息数量已达上限，请新建会话")
        message: dict[str, Any] = {
            "id": new_id("m"),
            "role": role,
            "kind": kind,
            "content": content,
            "thought": thought,
            "tool_call": tool_call,
            "tool_result": tool_result,
            "tool_name": tool_name,
            "created_at": utc_now(),
            "turn": self.turn_count,
        }
        if meta:
            message["meta"] = meta
        self.messages.append(message)
        self.updated_at = message["created_at"]
        return message

    def set_title_if_default(self, text: str) -> None:
        if self.title in {"新会话", "未命名会话", ""}:
            self.title = derive_title(text)
            self.updated_at = utc_now()


class SessionStore:
    """Atomic, file-backed sessions with per-session in-process locks."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    @staticmethod
    def validate_id(session_id: str) -> str:
        if not isinstance(session_id, str) or not _SESSION_RE.fullmatch(session_id):
            raise InvalidSession("会话 ID 必须为 4-64 位字母、数字、_ 或 -")
        return session_id

    def _path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{self.validate_id(session_id)}.json"

    def lock(self, session_id: str) -> threading.RLock:
        self.validate_id(session_id)
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.RLock())

    def create(self, title: str | None = None) -> Session:
        session = Session.create(title)
        self.save(session)
        return session

    def load(self, session_id: str) -> Session:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(f"会话不存在：{session_id}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidSession("会话文件损坏，无法读取") from exc
        return Session.from_dict(raw)

    def save(self, session: Session) -> None:
        self.validate_id(session.id)
        session.updated_at = utc_now()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.sessions_dir / f"{session.id}.json"
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise InvalidSession("会话保存失败") from exc

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(f"会话不存在：{session_id}")
        try:
            path.unlink()
        except OSError as exc:
            raise InvalidSession("会话删除失败") from exc

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        for path in self.sessions_dir.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                session = Session.from_dict(raw)
            except (OSError, json.JSONDecodeError, InvalidSession, ValueError):
                continue
            sessions.append(
                {
                    "id": session.id,
                    "title": session.title,
                    "created_at": session.created_at,
                    "updated_at": session.updated_at,
                    "message_count": len(session.messages),
                    "turn_count": session.turn_count,
                    "has_summary": bool(session.summary),
                }
            )
        sessions.sort(key=lambda item: item["updated_at"], reverse=True)
        return sessions[:limit]
