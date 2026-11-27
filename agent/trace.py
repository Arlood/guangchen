"""Per-run in-memory trace plus an append-only JSONL execution log."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_WRITE_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


class TraceRecorder:
    """Collects structured events for one ``run`` and appends them to JSONL.

    Deliberately never receives prompts, headers or API keys.  It records
    decisions, tool arguments/results and errors, which is enough to debug an
    agent loop without leaking credentials.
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
        self.events.append(record)
        self._append(record)
        return record

    def _append(self, record: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, default=str)
            with _WRITE_LOCK:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError:
            # Logging must never take down a conversation.
            pass

    def summary(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn": self.turn_id,
            "event_count": len(self.events),
        }
