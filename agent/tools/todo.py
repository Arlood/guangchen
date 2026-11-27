"""Session-scoped todo list persisted as JSON.

Isolation is enforced by using one file per ``session_id``.  The todo state is
externalised rather than relying on the LLM to remember it, so it survives
context compression, reloads and process restarts.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_VALID_STATUSES = {"pending", "done"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TodoStore:
    """Small file-backed store; one JSON document per session."""

    def __init__(self, data_dir: Path) -> None:
        self.directory = Path(data_dir) / "todos"
        self._lock = threading.RLock()

    def _path(self, session_id: str) -> Path:
        if not _SESSION_RE.fullmatch(session_id):
            raise ToolExecutionError("非法会话 ID，无法访问待办")
        return self.directory / f"{session_id}.json"

    def _empty(self) -> dict[str, Any]:
        return {"version": 1, "next_id": 1, "items": []}

    def _load(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        if not path.is_file():
            return self._empty()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ToolExecutionError("待办数据损坏，无法读取") from exc
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ToolExecutionError("待办数据格式不合法")
        data.setdefault("next_id", 1)
        return data

    def _save(self, session_id: str, data: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(session_id)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise ToolExecutionError("待办保存失败") from exc

    @staticmethod
    def _counts(items: list[dict[str, Any]]) -> dict[str, int]:
        done = sum(1 for item in items if item.get("status") == "done")
        return {"total": len(items), "pending": len(items) - done, "done": done}

    def snapshot(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            data = self._load(session_id)
        return {
            "items": data["items"],
            "counts": self._counts(data["items"]),
        }

    def mutate(self, session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        action = arguments.get("action")
        with self._lock:
            data = self._load(session_id)
            all_items: list[dict[str, Any]] = data["items"]
            items: list[dict[str, Any]] = all_items

            if action == "add":
                text = arguments.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ToolExecutionError("add 操作必须提供非空 text")
                text = text.strip()
                if len(text) > 300:
                    raise ToolExecutionError("待办内容不能超过 300 字符")
                if len(items) >= 100:
                    raise ToolExecutionError("单个会话最多 100 条待办")
                item = {
                    "id": int(data.get("next_id", 1)),
                    "text": text,
                    "status": "pending",
                    "created_at": _now(),
                    "updated_at": _now(),
                }
                data["next_id"] = item["id"] + 1
                items.append(item)
                message = f"已添加待办 #{item['id']}"

            elif action == "list":
                status = arguments.get("status", "all")
                if status != "all":
                    items = [item for item in all_items if item.get("status") == status]
                message = f"共 {len(items)} 条待办"
                return {
                    "action": action,
                    "items": items,
                    "counts": self._counts(all_items),
                    "message": message,
                }

            elif action == "complete":
                item = self._find(all_items, arguments.get("id"))
                item["status"] = "done"
                item["updated_at"] = _now()
                message = f"已完成待办 #{item['id']}"

            elif action == "delete":
                item = self._find(all_items, arguments.get("id"))
                all_items.remove(item)
                message = f"已删除待办 #{item['id']}"

            elif action == "clear":
                target = arguments.get("status", "done")
                if target == "all":
                    removed = len(all_items)
                    all_items.clear()
                elif target == "done":
                    before = len(all_items)
                    all_items[:] = [item for item in all_items if item.get("status") != "done"]
                    removed = before - len(all_items)
                else:
                    raise ToolExecutionError("clear 的 status 只能是 done 或 all")
                message = f"已清理 {removed} 条待办"

            else:
                raise ToolExecutionError(f"不支持的 todo 操作：{action!r}")

            data["items"] = all_items
            self._save(session_id, data)
            return {
                "action": action,
                "items": all_items,
                "counts": self._counts(all_items),
                "message": message,
            }

    @staticmethod
    def _find(items: list[dict[str, Any]], raw_id: Any) -> dict[str, Any]:
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise ToolExecutionError("该操作必须提供整数 id")
        for item in items:
            if item.get("id") == raw_id:
                return item
        raise ToolExecutionError(f"找不到待办 #{raw_id}")


def make_todo_tool(store: TodoStore) -> ToolSpec:
    def todo(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
        result = store.mutate(context.session_id, arguments)
        counts = result["counts"]
        return ToolResult(
            content={"session_id": context.session_id, **result},
            display=f"{result['message']}（待完成 {counts['pending']}）",
        )

    return ToolSpec(
        name="todo",
        description=(
            "管理当前会话的待办清单，状态持久化且不会与其他会话混用。"
            "action=add 需要 text；complete/delete 需要 id；list 可选 status；"
            "clear 可清理 done（默认）或 all。每次操作都会返回最新完整清单。"
            "用户提到“记一下/待办/完成了/删掉”时使用本工具，不要只在回复里声称已记录。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "complete", "delete", "clear"],
                    "description": "要执行的待办操作",
                },
                "text": {
                    "type": "string",
                    "description": "待办内容（add 时必填）",
                    "minLength": 1,
                    "maxLength": 300,
                },
                "id": {
                    "type": "integer",
                    "description": "待办编号（complete/delete 时必填）",
                    "minimum": 1,
                },
                "status": {
                    "type": "string",
                    "enum": ["all", "pending", "done"],
                    "description": "list 的筛选状态；clear 也可使用 done/all",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=todo,
    )
