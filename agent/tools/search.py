"""A deterministic, mock search engine over the local knowledge base.

The tool is intentionally offline: it demonstrates retrieval / citation shape
without adding an external search API or another secret.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

_ASCII_WORD = re.compile(r"[a-zA-Z0-9_]{2,}")
_CJK = re.compile(r"[\u4e00-\u9fff]+")
_MARKDOWN_NOISE = re.compile(r"[`*_>#\[\]()]")
_ALLOWED_SUFFIXES = {".md", ".txt", ".rst"}


def _read_corpus(root: Path) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    docs: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _ALLOWED_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 512_000:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        relative = path.relative_to(root).as_posix()
        title = path.stem
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        docs.append(
            {
                "path": relative,
                "title": title,
                "text": text,
                "plain": re.sub(r"\s+", " ", _MARKDOWN_NOISE.sub(" ", text)).strip(),
            }
        )
    return docs


def _terms(query: str) -> list[str]:
    lowered = query.casefold().strip()
    terms: set[str] = set()
    for word in _ASCII_WORD.findall(lowered):
        terms.add(word)
    for chunk in _CJK.findall(lowered):
        if len(chunk) <= 3:
            terms.add(chunk)
        else:
            terms.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    # The whole query is still useful for an exact phrase bonus.
    terms.add(lowered)
    return sorted((term for term in terms if term), key=len, reverse=True)


def _snippet(text: str, needle: str, width: int = 180) -> str:
    index = text.casefold().find(needle.casefold())
    if index < 0:
        return text[:width].strip()
    start = max(0, index - width // 3)
    end = min(len(text), index + width)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


def search_docs(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    query = str(arguments["query"]).strip()
    top_k = int(arguments.get("top_k", 3))
    docs = _read_corpus(context.knowledge_dir)
    if not docs:
        raise ToolExecutionError("知识库为空，请先在 knowledge/ 目录放入 .md 文档")
    terms = _terms(query)
    scored: list[tuple[float, dict[str, Any]]] = []
    for doc in docs:
        title = doc["title"].casefold()
        body = doc["text"].casefold()
        score = 0.0
        matched = 0
        if query.casefold() in title:
            score += 12
        if query.casefold() in body:
            score += 6
        for term in terms:
            in_title = term in title
            count = body.count(term)
            if in_title:
                score += 4
            if count:
                matched += 1
                score += min(count, 4) * 0.8
        if matched:
            score += 1
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: (-item[0], item[1]["path"]))
    results = []
    for score, doc in scored[:top_k]:
        results.append(
            {
                "title": doc["title"],
                "path": doc["path"],
                "snippet": _snippet(doc["plain"], query),
                "score": round(score, 2),
                "source": f"mock-search://knowledge/{doc['path']}",
            }
        )
    return ToolResult(
        content={
            "query": query,
            "engine": "mock-local-knowledge",
            "results": results,
            "hint": "结果来自本地知识库；如需原文，请使用 read_docs 并传入 path。",
        },
        display=f"搜索“{query}”，命中 {len(results)} 条",
    )


SEARCH_TOOL = ToolSpec(
    name="search",
    description=(
        "搜索本地知识库（离线 mock 检索），返回标题、摘要和文档 path。"
        "适合查找产品说明、架构文档和常见问题；不要用它查询实时新闻或天气。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，中文或英文均可",
                "minLength": 2,
                "maxLength": 100,
            },
            "top_k": {
                "type": "integer",
                "description": "返回结果数量，默认 3",
                "minimum": 1,
                "maximum": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    handler=search_docs,
)
