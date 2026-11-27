"""按 session 隔离、持久化为 JSON 的待办工具。

教学导读
========
这是“工具管理外部状态”的最佳例子。待办不依赖 LLM 记忆，而是存在磁盘：

* 每个 session 一个文件：``data/todos/<session_id>.json``；
* 即使 context 被压缩、页面刷新、进程重启，待办仍存在；
* 下次模型调用前，Runtime 会自动读取快照放进工作记忆。

为什么用独立文件而不是全局列表？
因为 window1 和 window2 可能属于同一个用户，但它们的待办必须互不影响。
隔离键就是 ``session_id``，而不是用户账号。

并发安全
--------
``TodoStore`` 内部有一把进程级 RLock。Runtime 已按 session 串行，但
API 的“刷新待办”可能同时读，因此存储层再保护一次。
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

# 与 SessionStore 相同的 ID 白名单，防止通过 session_id 做路径穿越。
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TodoStore:
    """每个 session 一个 JSON 文档的小型存储。"""

    def __init__(self, data_dir: Path) -> None:
        self.directory = Path(data_dir) / "todos"
        # 保护同一个 TodoStore 实例的所有读写；当前应用只创建一个实例。
        self._lock = threading.RLock()

    def _path(self, session_id: str) -> Path:
        """session_id -> 文件路径，先做安全校验。"""

        if not _SESSION_RE.fullmatch(session_id):
            raise ToolExecutionError("非法会话 ID，无法访问待办")
        return self.directory / f"{session_id}.json"

    def _empty(self) -> dict[str, Any]:
        """新 session 的初始文档。next_id 用于生成稳定、可引用的编号。"""

        return {"version": 1, "next_id": 1, "items": []}

    def _load(self, session_id: str) -> dict[str, Any]:
        """读取 JSON；文件不存在视为空清单，格式错误则报错。"""

        path = self._path(session_id)
        if not path.is_file():
            return self._empty()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ToolExecutionError("待办数据损坏，无法读取") from exc
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ToolExecutionError("待办数据格式不合法")
        # 兼容早期数据：没有 next_id 时补上。
        data.setdefault("next_id", 1)
        return data

    def _save(self, session_id: str, data: dict[str, Any]) -> None:
        """原子写入，逻辑同 SessionStore.save。"""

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
        """只读快照，供 Runtime 工作记忆 / Web UI 使用。"""

        with self._lock:
            data = self._load(session_id)
        return {
            "items": data["items"],
            "counts": self._counts(data["items"]),
        }

    def mutate(self, session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """执行 add/list/complete/delete/clear。

        重要细节：``list`` 是只读操作，绝不保存；否则带 status 过滤的
        读取会把未过滤项从磁盘上“删掉”。这是一个已经修复的真实 bug，
        见 AI_PROMPTS_AND_PROBLEMS.md。
        """

        action = arguments.get("action")
        with self._lock:
            data = self._load(session_id)
            # all_items 是磁盘上的完整清单；items 是本次返回的视图。
            # 对 list 来说二者可能不同；对修改操作，二者始终是同一引用。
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
    """用闭包把 TodoStore 注入 handler，同时返回可注册的 ToolSpec。

    为什么用工厂函数？
    ToolSpec 的 handler 只接收 (context, arguments)，不能额外传 store。
    闭包把 store “记住”，这样每个应用实例可以有自己的数据目录，也方便
    测试时注入临时目录。
    """

    def todo(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
        # context.session_id 是隔离的唯一依据；模型无法通过参数指定别人的 id。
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
