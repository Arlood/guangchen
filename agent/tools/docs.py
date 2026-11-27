"""Read-only access to a whitelisted local docs directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_ALLOWED_SUFFIXES = {".md", ".txt", ".rst", ".json"}


def _resolve(context: ToolContext, relative: str) -> Path:
    candidate = (context.knowledge_dir / relative).resolve()
    root = context.knowledge_dir.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ToolExecutionError("拒绝访问知识库之外的路径") from exc
    if candidate.suffix.lower() not in _ALLOWED_SUFFIXES:
        raise ToolExecutionError("只允许读取 .md/.txt/.rst/.json 文档")
    if not candidate.is_file():
        raise ToolExecutionError(f"文档不存在：{relative}")
    return candidate


def read_docs(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    relative = str(arguments["path"]).strip().lstrip("/\\")
    max_chars = int(arguments.get("max_chars", 4000))
    path = _resolve(context, relative)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolExecutionError("文档不是 UTF-8 文本") from exc
    except OSError as exc:
        raise ToolExecutionError("读取文档失败") from exc
    truncated = len(text) > max_chars
    content = text[:max_chars]
    return ToolResult(
        content={
            "path": relative.replace("\\", "/"),
            "title": _title_of(content, path.name),
            "content": content,
            "truncated": truncated,
            "total_chars": len(text),
        },
        display=f"读取 {relative}（{len(content)} 字符）",
    )


def _title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


DOCS_TOOL = ToolSpec(
    name="read_docs",
    description=(
        "读取本地知识库中的一篇文档。path 必须是知识库内的相对路径。"
        "当用户询问产品、架构、部署等内部资料时，先用 search 找到 path，再读取全文。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "知识库相对路径，例如 agent-design.md",
                "minLength": 1,
                "maxLength": 200,
            },
            "max_chars": {
                "type": "integer",
                "description": "最多返回的字符数，默认 4000",
                "minimum": 200,
                "maximum": 8000,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    handler=read_docs,
)
