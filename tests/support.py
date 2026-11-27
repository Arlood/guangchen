"""Shared deterministic test doubles and temporary workspace helpers."""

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
    """Returns queued responses and records every prompt it receives."""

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
    """Final-answer-only model used by HTTP tests."""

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
