"""基于本地知识库的确定性 mock 搜索引擎。

教学导读
========
真正的 Web 搜索需要外部 API 和密钥，不适合最小项目。这里用本地
``knowledge/*.md`` 模拟“检索 -> 返回标题/摘要/path”的形状：

* 搜索：返回排序后的文档摘要；
* 阅读：模型再调用 read_docs 按 path 读全文。

这是最朴素的 RAG（Retrieval-Augmented Generation）前半段。它没有
embedding，只做关键词/中文二元组打分，优点是离线、可测试、可解释。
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
    """扫描知识库目录，读入受支持的文本文件。

    为了演示环境的稳定性，跳过超大文件（>512KB）和无法解码的文件；
    搜索是“尽力而为”，不应该因为某篇坏文档而完全不可用。
    """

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
    """把查询拆成检索词。

    英文按词；中文没有空格，用“二元组”近似分词：
    ``上下文记忆`` -> 上下/下文/文记/记忆。这样即使没有分词库，也能
    匹配大部分中文短语。整句仍然保留，用于精确短语加分。
    """

    lowered = query.casefold().strip()
    terms: set[str] = set()
    for word in _ASCII_WORD.findall(lowered):
        terms.add(word)
    for chunk in _CJK.findall(lowered):
        if len(chunk) <= 3:
            terms.add(chunk)
        else:
            terms.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    terms.add(lowered)
    return sorted((term for term in terms if term), key=len, reverse=True)


def _snippet(text: str, needle: str, width: int = 180) -> str:
    """截取命中词附近的文本，前后加省略号。"""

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

        # 整句命中权重最高：说明查询短语直接出现在标题/正文里。
        if query.casefold() in title:
            score += 12
        if query.casefold() in body:
            score += 6

        # 单词/二元组命中；标题命中额外加权，正文出现次数封顶，
        # 防止一个词重复 100 次把排序拉爆。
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

    # 分数降序；同分时按路径稳定排序，保证测试可重复。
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
