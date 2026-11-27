"""Application composition shared by the CLI and HTTP server."""

from __future__ import annotations

import json
from typing import Any

from .config import Config
from .errors import AgentError
from .llm import ChatModel, OpenAICompatibleClient, create_chat_model
from .runtime import AgentRuntime, RunResult
from .session import Session, SessionStore
from .tools import TodoStore, build_registry


class AgentApplication:
    def __init__(
        self,
        config: Config,
        *,
        llm: ChatModel | None = None,
        system_prompt: str | None = None,
    ) -> None:
        config.ensure_directories()
        self.config = config
        self.store = SessionStore(config.data_dir)
        self.registry, self.todo_store = build_registry(
            config.data_dir, config.knowledge_dir
        )
        self.llm = llm or create_chat_model(config)
        self.runtime = AgentRuntime(
            config,
            self.store,
            self.registry,
            self.llm,
            todo_store=self.todo_store,
            system_prompt=system_prompt,
        )
        if isinstance(self.llm, OpenAICompatibleClient):
            self.llm_configured = config.llm_configured
        else:
            self.llm_configured = True

    # ------------------------------------------------------------------ health

    def health(self) -> dict[str, Any]:
        from . import __version__

        return {
            "ok": True,
            "name": "光尘 MiniAgent",
            "version": __version__,
            "llm": {
                **self.config.public_dict(),
                "active": getattr(self.llm, "name", "unknown"),
                "configured": self.llm_configured,
                "mock": getattr(self.llm, "name", "") == "mock-rules",
            },
            "tools": [
                {
                    "name": schema["name"],
                    "description": schema["description"],
                }
                for schema in self.registry.schemas()
            ],
        }

    # ---------------------------------------------------------------- sessions

    def create_session(self, title: str | None = None) -> dict[str, Any]:
        session = self.store.create(title)
        return self.get_session(session.id)

    def list_sessions(self) -> list[dict[str, Any]]:
        return self.store.list()

    def get_session(self, session_id: str) -> dict[str, Any]:
        session = self.store.load(session_id)
        return {
            "session": session.public_dict(include_messages=True),
            "todos": self.todo_store.snapshot(session.id),
        }

    def rename_session(self, session_id: str, title: str) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            raise AgentError("标题不能为空")
        clean = " ".join(title.split())
        if len(clean) > 80:
            raise AgentError("标题不能超过 80 字符")
        with self.store.lock(session_id):
            session = self.store.load(session_id)
            session.title = clean
            self.store.save(session)
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> None:
        with self.store.lock(session_id):
            self.store.delete(session_id)

    def session_todos(self, session_id: str) -> dict[str, Any]:
        self.store.load(session_id)  # 404 cleanly before touching tool state
        return self.todo_store.snapshot(session_id)

    def run(self, session_id: str, text: str) -> tuple[RunResult, dict[str, Any]]:
        result = self.runtime.run(session_id, text)
        return result, self.get_session(session_id)

    def tools(self) -> list[dict[str, Any]]:
        return self.registry.schemas()

    def export_markdown(self, session_id: str) -> tuple[str, str]:
        session = self.store.load(session_id)
        filename = f"{_safe_filename(session.title)}-{session.id}.md"
        return filename, self._to_markdown(session)

    @staticmethod
    def _to_markdown(session: Session) -> str:
        lines = [
            f"# {session.title}",
            "",
            f"- Session: `{session.id}`",
            f"- Created: {session.created_at}",
            f"- Updated: {session.updated_at}",
            f"- Turns: {session.turn_count}",
            f"- Messages: {len(session.messages)}",
            f"- Compressed events: {session.compressed_events}",
            "",
        ]
        if session.summary:
            lines.extend(["## 较早对话摘要", "", session.summary, ""])
        for message in session.messages:
            role = message.get("role")
            kind = message.get("kind")
            turn = message.get("turn")
            if role == "user" and kind == "user":
                lines.extend([f"## 用户 · Turn {turn}", "", str(message.get("content", "")), ""])
            elif role == "assistant" and kind == "final":
                thought = str(message.get("thought") or "").strip()
                if thought:
                    lines.extend(["<details><summary>思考摘要</summary>", "", thought, "", "</details>", ""])
                lines.extend(["### 助手", "", str(message.get("content", "")), ""])
            elif role == "assistant" and kind == "tool_call":
                call = message.get("tool_call") or {}
                lines.extend(
                    [
                        f"### 工具调用 · {call.get('name', '?')}",
                        "",
                        "```json",
                        json.dumps(call.get("arguments", {}), ensure_ascii=False, indent=2),
                        "```",
                        "",
                    ]
                )
            elif role == "tool":
                result = message.get("tool_result") or {}
                content = result.get("content") if result.get("ok") else result.get("error")
                lines.extend(
                    [
                        f"结果：{'成功' if result.get('ok') else '失败'}",
                        "",
                        "```json",
                        json.dumps(content, ensure_ascii=False, indent=2, default=str),
                        "```",
                        "",
                    ]
                )
            elif role == "assistant" and kind == "error":
                lines.extend(["### 错误", "", str(message.get("content", "")), ""])
        return "\n".join(lines).strip() + "\n"


def _safe_filename(title: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char in {"-", "_", " "} else "_"
        for char in title
    )
    return (cleaned.strip().replace(" ", "-")[:40] or "session").strip("-_") or "session"
