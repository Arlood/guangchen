"""会话模型、原子 JSON 持久化与按会话加锁。

教学导读
========
“一个窗口一个 session”在本项目里不是前端假象，而是后端真实隔离：

* 每个 session 是一个独立 JSON 文件：``data/sessions/<id>.json``；
* 每个 session 有自己的消息、摘要、压缩指针和轮次；
* 写文件采用“临时文件 + os.replace”的原子替换，避免断电留下半个 JSON；
* 同一个 session 用一把 ``RLock`` 串行处理，不同 session 可以并行。

为什么不用数据库？
本题是最小可用实现，JSON 文件足够直观、方便教学和调试。生产环境可以
把 SessionStore 替换成 SQLite/Postgres，Runtime 不需要改。

给初学者的重点
--------------
1. ``Session`` 是内存中的数据结构；
2. ``SessionStore`` 负责文件 I/O 和锁；
3. ``lock()`` 不是装饰器，而是返回锁对象供 Runtime ``with`` 使用；
4. 锁只解决“同一进程内”的并发；多进程部署需要跨进程锁。
"""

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

# 会话 ID 同时会变成文件名，所以必须是严格白名单，杜绝路径穿越。
# 例：../../etc/passwd、a/b、带空格的字符串都不允许。
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_MAX_TITLE = 80
# 防止单个会话无限增长；达到上限时明确报错，提示用户新建会话。
_MAX_MESSAGES = 2000


def utc_now() -> str:
    """统一使用 UTC ISO-8601 时间，前端再按浏览器时区显示。"""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    """生成带前缀的短随机 ID，例如 s_1a2b3c4d5e6f7788。"""

    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def derive_title(text: str, limit: int = 26) -> str:
    """用用户第一句话生成会话标题。

    ``" ".join(text.split())`` 会压平换行和连续空格；超长时加省略号，
    保证侧边栏不会因为长标题撑破布局。
    """

    clean = " ".join(text.split())
    if not clean:
        return "新会话"
    return clean[:limit] + ("…" if len(clean) > limit else "")


@dataclass(slots=True)
class Session:
    """一个独立对话窗口的全部持久化状态。

    字段解释：
    * ``messages``：完整事件流（user/assistant/tool/system），永不删除；
    * ``summary``：较早轮次的摘要，只用于构造 prompt；
    * ``compressed_events``：messages 中前多少条已经计入 summary；
    * ``turn_count``：用户发过多少轮，用于 UI 和统计。

    为什么 summary 不替换 messages？
    因为 UI 要展示完整历史，recall_memory 也要检索原文。压缩只影响
    “下一次发给 LLM 的内容”，不破坏存档。
    """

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
        """从 JSON dict 恢复对象，并对关键字段做防御性校验。

        读取用户可控文件时必须假设数据可能损坏或被手工改过；这里至少
        校验 id 和 messages 类型，避免后续逻辑拿到奇怪结构。
        """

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
        """提供给 Web API 的序列化结果。

        除了基础字段，额外计算 ``memory`` 统计，前端可以显示“已压缩多少
        条历史”。这里对 compressed_events 做 min 保护，避免损坏数据让
        前端显示“压缩了未来消息”的荒谬数字。
        """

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
        """追加一条事件并返回它。

        设计成宽松的 dict 而不是强类型多态，是为了让日志、UI、LLM 投影
        都能共享同一条记录。``role`` 表示说话者，``kind`` 进一步区分
        final/tool_call/tool_result/error/invalid_output 等业务类型。

        注意：这里只改内存，不写磁盘；持久化由 ``SessionStore.save`` 完成。
        Runtime 会在关键节点显式 save，避免每追加一条就重复写文件。
        """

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
            # tool_name 是工具结果消息的冗余字段，方便 context 渲染和调试。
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
    """文件版会话仓库，负责加载/保存/删除和每会话互斥锁。

    为什么锁要放在 Store 而不是 Runtime？
    任何入口（CLI、HTTP、测试）只要通过 Store 访问同一个 session，就应该
    受同一把锁保护；把锁和存储绑定，语义更集中。
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        # _locks_guard 只保护“锁字典”本身，粒度很小；真正的会话锁是每个
        # session 一个 RLock。RLock 允许同一线程重复进入（Runtime 里可能
        # 有嵌套调用），比普通 Lock 更安全。
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    @staticmethod
    def validate_id(session_id: str) -> str:
        """校验 ID；失败时抛 InvalidSession，HTTP 层会映射为 400。"""

        if not isinstance(session_id, str) or not _SESSION_RE.fullmatch(session_id):
            raise InvalidSession("会话 ID 必须为 4-64 位字母、数字、_ 或 -")
        return session_id

    def _path(self, session_id: str) -> Path:
        """把 ID 映射到文件路径。先校验，绝不直接拼用户输入。"""

        return self.sessions_dir / f"{self.validate_id(session_id)}.json"

    def lock(self, session_id: str) -> threading.RLock:
        """获取（必要时创建）某会话的进程内互斥锁。

        这里用了“双重检查”：锁字典由 _locks_guard 保护，但每个会话锁
        独立存在，所以 A/B 两个会话可以同时执行。
        """

        self.validate_id(session_id)
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.RLock())

    def create(self, title: str | None = None) -> Session:
        session = Session.create(title)
        self.save(session)
        return session

    def load(self, session_id: str) -> Session:
        """从磁盘读取并反序列化；不存在/损坏都转成可读异常。"""

        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(f"会话不存在：{session_id}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidSession("会话文件损坏，无法读取") from exc
        return Session.from_dict(raw)

    def save(self, session: Session) -> None:
        """原子写入，避免进程崩溃留下半个 JSON。

        步骤：
        1. 在同目录创建唯一临时文件（同目录才能保证 os.replace 原子）；
        2. 完整写入并关闭；
        3. os.replace 原子替换目标文件。

        如果第 2 步失败，尽力删除临时文件，但不掩盖原始异常。
        """

        self.validate_id(session.id)
        session.updated_at = utc_now()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.sessions_dir / f"{session.id}.json"

        # 文件名以 "." 开头 + 随机 uuid，避免并发写互相覆盖临时文件。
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
        """扫描目录返回会话摘要，按最近更新时间倒序。

        任何单个损坏文件都跳过，不让一条坏数据拖垮整个会话列表。
        """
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
