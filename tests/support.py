"""共享测试替身与临时目录工具。

教学导读
========
Agent 测试最怕两件事：依赖真实模型、依赖网络。这里用两个假模型解决：

* ``ScriptedLLM``：按队列依次返回预设 JSON，可精确测试多轮工具循环；
* ``EchoLLM``：只返回最终答案，用于 API/UI 测试。

所有测试都通过依赖注入把假模型传给 ``AgentApplication``，所以 Runtime
本身完全不需要知道“这是测试”。
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable

from agent.config import Config
from agent.llm import LLMResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_ROOT = PROJECT_ROOT / "data" / "_test"
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"


def make_temp_dir() -> Path:
    TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    # tempfile.mkdtemp uses mode 0700.  Under the Windows DSH file sandbox,
    # newly created 0700 directories are not writable by the confined process,
    # so create the test directory with normal directory permissions instead.
    path = TEST_TMP_ROOT / f"case_{uuid.uuid4().hex[:12]}"
    os.mkdir(path, 0o777)
    return path


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def make_config(tmp: Path, **overrides: Any) -> Config:
    config = Config(
        llm_provider="openai",
        base_url="http://127.0.0.1:1/v1",
        api_key="sk-test-not-a-real-key",
        model="test-model",
        temperature=0.0,
        llm_retries=0,
        data_dir=tmp / "data",
        knowledge_dir=KNOWLEDGE_DIR,
        project_root=PROJECT_ROOT,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    config.ensure_directories()
    return config


def final(text: str, thought: str = "直接回答。") -> str:
    return json.dumps({"thought": thought, "final": text}, ensure_ascii=False)


def call(name: str, arguments: dict[str, Any] | None = None, thought: str = "调用工具。") -> str:
    return json.dumps(
        {
            "thought": thought,
            "tool_call": {"name": name, "arguments": arguments or {}},
        },
        ensure_ascii=False,
    )


class ScriptedLLM:
    """按剧本返回响应，并记录每次收到的 messages。

    ``calls`` 是关键断言工具：测试可以检查第二次模型调用是否真的看到了
    上一次的 TOOL_RESULT，而不是只检查最终回答。
    """

    name = "scripted-test-model"

    def __init__(self, responses: list[str | Exception | Callable[[list[dict[str, Any]]], str]]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of queued responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(messages)
        return LLMResponse(
            content=response,
            model=self.name,
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            latency_ms=1.0,
            finish_reason="stop",
        )


class EchoLLM:
    """只返回 final 的假模型，用于 HTTP API / 前端相关测试。"""

    name = "echo-test-model"

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user" and not str(message.get("content", "")).startswith("TOOL_RESULT"):
                user_text = str(message.get("content", ""))
                break
        return LLMResponse(
            content=final(f"ECHO: {user_text}", "测试回声。"),
            model=self.name,
            latency_ms=0.1,
        )


def user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user" and not str(message.get("content", "")).startswith("TOOL_RESULT"):
            return str(message.get("content", ""))
    return ""


def all_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(message.get("content", "")) for message in messages)
