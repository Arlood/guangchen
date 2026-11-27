"""只读访问白名单内的本地知识库文档。

教学导读
========
文件读取是 Agent 的高危工具。如果直接 ``open(user_path)``，模型可以读到
``/etc/passwd``、项目源码或密钥文件。本工具采用三重限制：

1. 路径必须解析到 ``knowledge_dir`` 之内；
2. 只允许 .md/.txt/.rst/.json 等文本后缀；
3. 单次读取有字符上限，避免把巨型文件塞进 context。

关键安全点是 ``Path.resolve()`` + ``relative_to()``：前者消除 ``..`` 和
符号链接，后者确认最终路径仍在根目录内。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_ALLOWED_SUFFIXES = {".md", ".txt", ".rst", ".json"}


def _resolve(context: ToolContext, relative: str) -> Path:
    """把用户提供的相对路径安全地解析成知识库内的真实文件路径。"""

    # resolve() 会展开 ".."、"." 和符号链接，得到规范化的绝对路径。
    candidate = (context.knowledge_dir / relative).resolve()
    root = context.knowledge_dir.resolve()

    # 如果最终路径不是 root 的子路径，说明发生越界，立即拒绝。
    # 注意必须在 resolve 之后做，否则 "knowledge/../secret" 会绕过检查。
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
