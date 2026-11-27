"""单轮运行的内存 trace + 追加式 JSONL 执行日志。

教学导读
========
Agent 比普通函数难调试：一次回答可能经历多次模型调用和工具调用。
Trace 把这些步骤按时间顺序记录成结构化事件：

    run_start -> context_built -> llm_request -> llm_response
    -> decision -> tool_call -> tool_result -> ... -> final

同一轮事件共享 ``trace_id`` 和 ``session_id``，可以据此还原执行路径。
日志采用 JSONL（每行一个 JSON），方便 grep/程序读取，不需要数据库。

安全边界：本类**不会**收到完整 prompt、HTTP header 或 API Key；只记录
统计、决策、工具参数/结果和错误。这样既能排障，又不会泄漏密钥。
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 多个 HTTP 线程可能同时写同一个日志文件；进程级锁保证每行完整。
_WRITE_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _safe(value: Any) -> Any:
    """保证值可 JSON 序列化；失败就退化为 str，日志不能因此报错。"""

    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


class TraceRecorder:
    """收集单轮事件，同时可选写入 JSONL 文件。

    一个 TraceRecorder 只服务一次 ``run``，因此 trace_id 唯一；
    ``turn_id`` 对应用户的第几轮消息。
    """

    def __init__(
        self,
        *,
        session_id: str,
        turn_id: int,
        log_path: Path | None = None,
    ) -> None:
        self.trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        self.session_id = session_id
        self.turn_id = turn_id
        self.log_path = Path(log_path) if log_path else None
        self.events: list[dict[str, Any]] = []
        self._sequence = 0

    def emit(self, event: str, data: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        """追加一个事件：先组装公共字段，再合并业务 data/fields。"""

        self._sequence += 1
        record: dict[str, Any] = {
            "ts": _now(),
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn": self.turn_id,
            "seq": self._sequence,
            "event": event,
        }
        if data:
            record.update(_safe(data))
        if fields:
            record.update(_safe(fields))

        # 内存副本用于 API 响应；文件副本用于长期排查。
        self.events.append(record)
        self._append(record)
        return record

    def _append(self, record: dict[str, Any]) -> None:
        """追加一行 JSON；任何 I/O 失败都静默忽略。

        日志是辅助功能，不能因为磁盘满/权限问题让对话失败。
        """

        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, default=str)
            with _WRITE_LOCK:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError:
            pass

    def summary(self) -> dict[str, Any]:
        """给调用方一个简短元信息（当前 UI 主要直接用 events）。"""

        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn": self.turn_id,
            "event_count": len(self.events),
        }
