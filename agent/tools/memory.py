"""Keyword recall over a session's full, uncompressed transcript."""

from __future__ import annotations

import re
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_ASCII_WORD = re.compile(r"[a-zA-Z0-9_]{2,}")
_CJK = re.compile(r"[\u4e00-\u9fff]+")


def _query_terms(query: str) -> list[str]:
    lowered = query.casefold()
    terms = set(_ASCII_WORD.findall(lowered))
    for chunk in _CJK.findall(lowered):
        if len(chunk) <= 3:
            terms.add(chunk)
        else:
            terms.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    terms.add(lowered)
    return [term for term in terms if term]


def _event_text(message: dict[str, Any]) -> str:
    parts = [
        str(message.get("content") or ""),
        str(message.get("thought") or ""),
    ]
    tool_call = message.get("tool_call")
    if isinstance(tool_call, dict):
        parts.append(f"{tool_call.get('name', '')} {tool_call.get('arguments', '')}")
    tool_result = message.get("tool_result")
    if isinstance(tool_result, dict):
        parts.append(str(tool_result.get("content", "")))
    return "\n".join(part for part in parts if part)


def recall_session(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    session = context.session
    if session is None or not getattr(session, "messages", None):
        raise ToolExecutionError("当前会话没有可召回的历史")
    query = str(arguments["query"]).strip()
    limit = int(arguments.get("limit", 5))
    terms = _query_terms(query)
    matches: list[tuple[float, dict[str, Any]]] = []
    for message in session.messages:
        text = _event_text(message)
        if not text:
            continue
        lowered = text.casefold()
        score = 0.0
        if query.casefold() in lowered:
            score += 8
        for term in terms:
            if term in lowered:
                score += 2 if len(term) > 2 else 1
        if score <= 0:
            continue
        index = lowered.find(query.casefold())
        if index < 0:
            index = max(lowered.find(term) for term in terms if term in lowered)
        start = max(0, index - 80)
        end = min(len(text), index + 260)
        snippet = text[start:end].replace("\n", " ").strip()
        matches.append(
            (
                score,
                {
                    "turn": message.get("turn"),
                    "role": message.get("role"),
                    "kind": message.get("kind"),
                    "created_at": message.get("created_at"),
                    "snippet": ("…" if start else "") + snippet + ("…" if end < len(text) else ""),
                    "score": round(score, 2),
                },
            )
        )
    matches.sort(key=lambda pair: (-pair[0], str(pair[1].get("created_at", ""))))
    results = [item for _, item in matches[:limit]]
    return ToolResult(
        content={
            "query": query,
            "results": results,
            "total_matches": len(matches),
            "hint": "召回结果来自完整历史原文，可能包含已被上下文压缩的早期信息。",
        },
        display=f"召回“{query}” {len(results)} 条历史",
    )


MEMORY_TOOL = ToolSpec(
    name="recall_memory",
    description=(
        "按关键词检索当前会话的完整历史原文（包括已被上下文压缩的早期对话）。"
        "当用户追问很久以前说过的细节，而当前上下文没有时使用；不要用它读取其他会话。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要召回的关键词或短语",
                "minLength": 1,
                "maxLength": 100,
            },
            "limit": {
                "type": "integer",
                "description": "最多返回多少条，默认 5",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    handler=recall_session,
)
