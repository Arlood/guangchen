"""在当前会话的完整原文中做关键词召回。

教学导读
========
Context 压缩后，模型只能看到摘要和最近消息。如果用户追问很久以前的
细节，摘要可能不够。本工具提供“按需回查完整原文”的能力：

* 只读当前 ``ToolContext.session``，不能跨会话；
* 按关键词打分，返回命中片段（带 turn/role/时间）；
* 结果作为普通 ``TOOL_RESULT`` 放回本轮，模型再据此回答。

这是“摘要 + 原文检索”的混合记忆，不需要向量数据库。
"""

from __future__ import annotations

import re
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_ASCII_WORD = re.compile(r"[a-zA-Z0-9_]{2,}")
_CJK = re.compile(r"[\u4e00-\u9fff]+")


def _query_terms(query: str) -> list[str]:
    """英文按词、中文按二元组拆分查询词。"""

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
    """把一条事件中所有可检索文本拼起来。

    不仅搜用户/助手正文，也搜 thought、工具参数、工具结果；这样用户问
    “当时算的那个数”也能命中 calculator 的结果。
    """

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
    """在当前 session 全量消息中做简单关键词打分。"""

    session = context.session
    # 关键安全点：只读 context.session，绝不读取其他 session 的文件。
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

        # 精确短语权重最高；二元组/单词命中累加。简单但有效。
        score = 0.0
        if query.casefold() in lowered:
            score += 8
        for term in terms:
            if term in lowered:
                score += 2 if len(term) > 2 else 1
        if score <= 0:
            continue

        # 以命中位置为中心截取一段上下文，返回给模型阅读。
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
