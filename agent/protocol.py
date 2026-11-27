"""Parsing for the agent's single-JSON-object output protocol.

Models are asked to emit exactly one of::

    {"thought": "...", "tool_call": {"name": "...", "arguments": {...}}}
    {"thought": "...", "final": "..."}

Real providers occasionally wrap JSON in markdown fences or add a sentence
around it.  The parser is intentionally forgiving about the *transport* while
strict about the *semantics*: an object must contain exactly one terminal
action (one tool call or one final answer).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .errors import ProtocolError


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass(frozen=True, slots=True)
class AgentTurn:
    thought: str
    final: str | None = None
    tool_call: ToolCall | None = None
    raw: str = ""

    @property
    def kind(self) -> str:
        return "tool_call" if self.tool_call is not None else "final"

    def to_dict(self) -> dict[str, Any]:
        return {
            "thought": self.thought,
            "final": self.final,
            "tool_call": self.tool_call.to_dict() if self.tool_call else None,
        }


def _candidate_objects(text: str) -> list[Any]:
    """Return possible JSON values without depending on a JSON repair library."""

    candidates: list[Any] = []
    stripped = text.strip().lstrip("\ufeff")
    if not stripped:
        return candidates

    def attempt(value: str) -> None:
        value = value.strip()
        if not value:
            return
        try:
            candidates.append(json.loads(value))
        except (json.JSONDecodeError, ValueError):
            pass

    attempt(stripped)
    for match in _FENCE_RE.finditer(stripped):
        attempt(match.group(1))

    decoder = json.JSONDecoder()
    # Scan for balanced objects starting at each opening brace.  raw_decode
    # correctly handles nested braces and braces inside strings.
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append(value)
    return candidates


def _pick_field(obj: dict[str, Any], names: tuple[str, ...]) -> tuple[bool, Any]:
    for name in names:
        if name in obj:
            return True, obj[name]
    return False, None


def _normalise_thought(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    # A few models return a list of content parts.  Keep textual parts only.
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(value).strip()


def _normalise_arguments(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ProtocolError("tool_call.arguments 不是合法 JSON 字符串") from exc
        value = parsed
    if not isinstance(value, dict):
        raise ProtocolError("tool_call.arguments 必须是 JSON 对象")
    return value


def _from_object(obj: dict[str, Any], raw: str) -> AgentTurn:
    has_final, final_value = _pick_field(obj, ("final", "answer", "response"))
    has_call, call_value = _pick_field(obj, ("tool_call", "action", "tool"))
    if has_final and has_call:
        raise ProtocolError("同一轮不能同时包含 final 和 tool_call")
    if not has_final and not has_call:
        raise ProtocolError("JSON 中必须包含 final 或 tool_call")

    has_thought, thought_value = _pick_field(obj, ("thought", "reasoning", "thinking"))
    thought = _normalise_thought(thought_value) if has_thought else ""

    if has_final:
        if not isinstance(final_value, str):
            raise ProtocolError("final 必须是字符串")
        final = final_value.strip()
        if not final:
            raise ProtocolError("final 不能为空")
        return AgentTurn(thought=thought, final=final, raw=raw)

    if isinstance(call_value, str):
        # Some models emit {"tool_call": "calculator", "arguments": {...}}.
        name = call_value
        arguments = obj.get("arguments", obj.get("args", {}))
    elif isinstance(call_value, dict):
        name = call_value.get("name")
        arguments = call_value.get(
            "arguments",
            call_value.get("args", call_value.get("parameters", {})),
        )
    else:
        raise ProtocolError("tool_call 必须是对象或工具名字符串")

    if not isinstance(name, str) or not _NAME_RE.match(name.strip()):
        raise ProtocolError("tool_call.name 缺失或格式不合法")
    return AgentTurn(
        thought=thought,
        tool_call=ToolCall(name=name.strip(), arguments=_normalise_arguments(arguments)),
        raw=raw,
    )


def parse_agent_turn(text: str) -> AgentTurn:
    """Parse a model response into a thought plus one terminal action.

    Raises :class:`ProtocolError` with a model-friendly message on malformed
    output.  The runtime feeds that message back to the model for a bounded
    retry.
    """

    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("模型返回为空，期望一个 JSON 对象")
    if len(text) > 200_000:
        raise ProtocolError("模型返回内容过长")

    last_error: ProtocolError | None = None
    for candidate in _candidate_objects(text):
        if not isinstance(candidate, dict):
            continue
        try:
            return _from_object(candidate, text)
        except ProtocolError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ProtocolError(
        "无法从模型输出中解析 JSON。请只输出一个 JSON 对象，"
        '例如 {"thought": "...", "final": "..."}。'
    )


def render_assistant_message(thought: str, *, final: str | None = None,
                             tool_call: ToolCall | None = None) -> str:
    """Serialise an assistant turn back into protocol JSON for history."""

    payload: dict[str, Any] = {"thought": thought or ""}
    if tool_call is not None:
        payload["tool_call"] = tool_call.to_dict()
    else:
        payload["final"] = final or ""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
