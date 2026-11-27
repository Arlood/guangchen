"""聊天模型适配层：OpenAI 兼容 HTTP 客户端 + 离线 Mock。

教学导读
========
Agent 不应该绑定某一家模型 SDK。本文件定义了最小接口 ``ChatModel``：
只要一个对象有 ``name`` 和 ``complete(messages) -> LLMResponse``，就能
被 Runtime 使用。

* ``OpenAICompatibleClient``：真正请求 ``/chat/completions``，只依赖
  Python 标准库 ``urllib``，方便看清 HTTP 细节；
* ``MockChatModel``：规则匹配的离线替身，仅用于没 Key 时演示 UI 和
  工具循环，**不是 LLM**。

为什么不用 ``requests`` 或 openai SDK？
为了零第三方依赖，也为了教学时能直接看到鉴权头、请求体、状态码、
重试和响应解析的每一步。生产项目当然可以替换成官方 SDK。
"""

from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Config
from .errors import ConfigError, LLMError


@dataclass(slots=True)
class LLMResponse:
    """一次模型调用的统一结果，Runtime 只依赖这个结构。

    ``usage`` 保留供应商返回的 token 统计，trace 会记录它，方便算成本。
    """

    content: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    finish_reason: str | None = None


class ChatModel(Protocol):
    """鸭子类型接口：测试可以用脚本模型替换真实客户端。

    不需要继承某个基类；只要实现 name 和 complete 即可。这就是依赖注入
    在 Python 中的轻量用法。
    """

    name: str

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse: ...


class OpenAICompatibleClient:
    """调用任意兼容 OpenAI Chat Completions 的服务。

    典型配置：
    * base_url = ``https://api.openai.com/v1``
    * endpoint = ``.../v1/chat/completions``

    密钥只放在 Authorization 请求头里，不进入 body、不写日志。
    """

    def __init__(self, config: Config) -> None:
        self.base_url = config.base_url.rstrip("/")
        self.api_key = config.api_key
        self.model = config.model
        self.temperature = config.temperature
        self.timeout = config.llm_timeout
        self.retries = config.llm_retries
        self.max_tokens = config.llm_max_tokens
        self.name = f"openai-compatible:{self.model}"

    @property
    def endpoint(self) -> str:
        """允许 base_url 已经带 /chat/completions，避免重复拼接。"""

        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _check_config(self) -> None:
        if not self.base_url:
            raise ConfigError("未配置 AGENT_LLM_BASE_URL")
        if not self.model:
            raise ConfigError("未配置 AGENT_LLM_MODEL")
        if not self.api_key:
            raise ConfigError(
                "未配置 LLM API Key。请复制 .env.example 为 .env 并设置 "
                "AGENT_LLM_API_KEY（不要把 Key 写入源码或提交到 Git）。"
            )

    def _redact(self, text: str) -> str:
        """如果上游错误消息意外回显了 Key，替换成 [redacted]。"""

        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[redacted]")
        return text

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        """发送一次 Chat Completions 请求（含有限重试）。

        重试策略：
        * 401/403/404 等确定性错误不重试，立即返回可读错误；
        * 408/409/429/5xx 和网络错误可重试；
        * 指数退避 0.4s、0.8s、1.6s…，封顶 3 秒。
        """

        self._check_config()

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            # 唯一出现 Key 的地方。日志/trace/异常都不会记录这个 header。
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "guangchen-miniagent/0.1",
        }

        attempts = self.retries + 1
        last_error: LLMError | None = None

        for attempt in range(attempts):
            started = time.perf_counter()
            request = urllib.request.Request(
                self.endpoint, data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    # 多读 1 字节用于判断是否超过 5MB，防止异常服务返回
                    # 巨量数据把内存打爆。
                    raw = response.read(5_000_001)
                if len(raw) > 5_000_000:
                    raise LLMError("LLM 响应过大")

                data = self._decode_response(raw)
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                return self._to_response(data, elapsed)
            except urllib.error.HTTPError as exc:
                # HTTPError 是服务器明确返回了 4xx/5xx；读取其 body 中的
                # error.message，转换成可操作的中文提示。
                detail = self._redact(self._read_http_error(exc))
                status = exc.code
                message = self._http_message(status, detail)
                retryable = status in {408, 409, 429} or status >= 500
                last_error = LLMError(
                    message,
                    retryable=retryable,
                    details={"status": status},
                )
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                # 连接失败/超时属于瞬时问题，可以重试。
                reason = self._redact(str(getattr(exc, "reason", exc)))
                last_error = LLMError(
                    f"无法连接 LLM 服务：{reason}",
                    retryable=True,
                )
            except LLMError as exc:
                # 响应解析错误：若是明确标记为可重试的才重试，
                # 否则立即上抛，避免浪费配额。
                last_error = exc
                if not exc.retryable:
                    raise

            if attempt + 1 < attempts and last_error and last_error.retryable:
                # 指数退避：给上游恢复时间，也避免连续打爆限流。
                time.sleep(min(3.0, 0.4 * (2**attempt)))
                continue
            break
        raise last_error or LLMError("LLM 调用失败")

    @staticmethod
    def _decode_response(raw: bytes) -> dict[str, Any]:
        """解码 HTTP body，并给出比 JSONDecodeError 更可操作的提示。"""

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LLMError("LLM 响应不是 UTF-8") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            # 常见原因：BASE_URL 填成了网页地址，而不是 /v1 接口。
            raise LLMError("LLM 返回的不是合法 JSON（接口地址可能不正确）") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM 响应格式不合法")
        return data

    @staticmethod
    def _read_http_error(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read(8192)
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(parsed, dict):
                error = parsed.get("error")
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    return error["message"][:300]
                if isinstance(error, str):
                    return error[:300]
                if isinstance(parsed.get("message"), str):
                    return parsed["message"][:300]
        except (OSError, ValueError):
            pass
        return ""

    @staticmethod
    def _http_message(status: int, detail: str) -> str:
        """把 HTTP 状态码翻译成用户能采取行动的提示。"""

        prefix = {
            401: "LLM 鉴权失败，请检查 AGENT_LLM_API_KEY",
            403: "LLM 拒绝访问，请检查 Key 权限",
            404: "LLM 接口或模型不存在，请检查 BASE_URL 与 MODEL",
            429: "LLM 请求频率超限，请稍后重试",
        }.get(status, f"LLM 服务返回 HTTP {status}")
        return f"{prefix}：{detail}" if detail else prefix

    def _to_response(self, data: dict[str, Any], elapsed: float) -> LLMResponse:
        """从 OpenAI 兼容响应中取出 content。

        这里只依赖最小响应形状：
            {"choices":[{"message":{"content":"..."},"finish_reason":"stop"}],
             "usage": {...}, "model": "..."}
        任何缺失都转成 LLMError，而不是 KeyError。
        """

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("LLM 响应缺少 choices")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise LLMError("LLM 响应缺少 message")

        content = self._content_text(message.get("content"))
        if not content.strip():
            if message.get("tool_calls"):
                raise LLMError("模型返回了原生 tool_calls，但本项目要求 JSON 文本协议")
            raise LLMError("LLM 返回了空内容")

        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        finish = first.get("finish_reason")
        return LLMResponse(
            content=content,
            model=str(data.get("model") or self.model),
            usage=usage,
            latency_ms=elapsed,
            finish_reason=str(finish) if finish else None,
        )

    @staticmethod
    def _content_text(content: Any) -> str:
        """兼容 content 为字符串或“内容分段数组”的供应商。"""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            pieces: list[str] = []
            for item in content:
                if isinstance(item, str):
                    pieces.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        pieces.append(text)
            return "\n".join(pieces)
        return ""


# --------------------------------------------------------------------------- mock


_CITY_NAMES = [
    "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京",
    "Beijing", "Shanghai", "Shenzhen", "Hangzhou",
]


class MockChatModel:
    """规则匹配的“假模型”，只用于无 Key 演示。

    它不是 AI，也不参与自动测试的语义判断；自动化测试使用 tests/support.py
    里的 ScriptedLLM，按剧本返回固定 JSON。这里的规则只是让 UI 在没有
    Key 时也能演示“模型 -> 工具 -> 结果 -> 最终回答”的循环。

    设计上故意简单：识别天气、待办、计算器、搜索等关键词并输出符合协议
    的 JSON，绝不假装自己具备真正推理能力。
    """

    name = "mock-rules"

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        started = time.perf_counter()
        content = self._next(messages)
        return LLMResponse(
            content=content,
            model=self.name,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            finish_reason="stop",
        )

    def _next(self, messages: list[dict[str, Any]]) -> str:
        # 从整段 messages 中恢复“本轮真实用户输入”和已发生的工具结果。
        prompt, tool_events = self._conversation_state(messages)
        wants_todo = any(word in prompt for word in ("待办", "记一下", "记下", "记录"))
        weather_events = [e for e in tool_events if e.get("tool") == "weather"]
        todo_events = [e for e in tool_events if e.get("tool") == "todo"]

        # 已经有工具结果：演示“根据观察继续决策”。
        if tool_events:
            last = tool_events[-1]
            if last.get("ok") is False:
                return self._final(f"工具调用失败：{last.get('error', {}).get('message', '未知错误')}")

            # “查天气 + 记待办”需要连续两次工具调用：第一次天气完成后，
            # 这里检测到用户还要待办，于是再调用 todo。
            if weather_events and wants_todo and not todo_events:
                text = self._todo_text(prompt)
                return self._call("todo", {"action": "add", "text": text})
            return self._final(self._summarise(prompt, tool_events))

        if not prompt:
            return self._final("你好，我是 MiniAgent。请告诉我你想做什么。")
        if "天气" in prompt:
            city = next((c for c in _CITY_NAMES if c.lower() in prompt.lower()), "北京")
            return self._call("weather", {"city": city})
        if any(word in prompt for word in ("待办", "todo", "记一下", "记下")):
            if any(word in prompt for word in ("查看", "列出", "有什么", "清单", "列表")):
                return self._call("todo", {"action": "list"})
            return self._call("todo", {"action": "add", "text": self._todo_text(prompt)})
        expression = self._expression(prompt)
        if expression:
            return self._call("calculator", {"expression": expression})
        if any(word in prompt for word in ("搜索", "查找", "文档", "知识库", "资料")):
            query = prompt
            for marker in ("搜索", "查找", "查一下", "文档", "知识库", "资料"):
                query = query.replace(marker, " ")
            query = " ".join(query.split())[:60] or "Agent"
            return self._call("search", {"query": query})
        if any(word in prompt for word in ("之前", "上次", "刚才", "记得", "说过")):
            return self._call("recall_memory", {"query": prompt[:50], "limit": 5})
        return self._final(
            "我当前运行在离线 Mock 模式，只能演示工具循环，不能进行真正的自然语言推理。"
            "请配置 AGENT_LLM_API_KEY 后重启服务，或尝试“计算 12*(3+4)”、"
            "“北京天气”、“添加待办 买牛奶”。"
        )

    @staticmethod
    def _conversation_state(
        messages: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        last_user_index = -1
        for index, message in enumerate(messages):
            if message.get("role") != "user":
                continue
            content = str(message.get("content") or "")
            if not content.startswith("TOOL_RESULT"):
                last_user_index = index
        if last_user_index < 0:
            return "", []
        prompt = str(messages[last_user_index].get("content") or "")
        events: list[dict[str, Any]] = []
        for message in messages[last_user_index + 1 :]:
            content = str(message.get("content") or "")
            if not content.startswith("TOOL_RESULT"):
                continue
            index = content.find("{")
            if index < 0:
                continue
            try:
                payload = json.loads(content[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                events.append(payload)
        return prompt, events

    @staticmethod
    def _call(name: str, arguments: dict[str, Any]) -> str:
        return json.dumps(
            {"thought": f"使用 {name} 获取信息后再回答。", "tool_call": {"name": name, "arguments": arguments}},
            ensure_ascii=False,
        )

    @staticmethod
    def _final(text: str) -> str:
        return json.dumps({"thought": "已有足够信息，直接总结。", "final": text}, ensure_ascii=False)

    @staticmethod
    def _todo_text(prompt: str) -> str:
        cleaned = re.sub(r"^(请|帮我|麻烦)?\s*", "", prompt)
        match = re.search(
            r"(?:待办(?:事项)?|记一下|记下|记录)[：:，,\s]*(?:一条)?(?:待办[：:，,\s]*)?(.+)$",
            cleaned,
        )
        text = match.group(1).strip("，,。；; ") if match else ""
        return (text or "查看天气")[:300]

    @staticmethod
    def _expression(prompt: str) -> str:
        normalized = (
            prompt.replace("×", "*")
            .replace("÷", "/")
            .replace("（", "(")
            .replace("）", ")")
            .replace(" ", "")
        )
        # Prefer text explicitly following "计算", so a leading parenthesis is
        # preserved for inputs such as "计算 (128 + 72) / 4".
        for marker in ("计算", "算一下", "帮我算", "求"):
            if marker not in normalized:
                continue
            candidate = normalized.split(marker, 1)[1]
            candidate = re.split(r"(?:等于|是多少|结果|多少|[？?])", candidate, maxsplit=1)[0]
            candidate = candidate.strip("：:，,。;；")
            if re.search(r"\d", candidate) and re.search(r"[+\-*/%^]", candidate):
                return candidate.replace("^", "**")
        candidates = re.findall(r"[0-9][0-9+\-*/%().^]*", normalized)
        for candidate in sorted(candidates, key=len, reverse=True):
            candidate = candidate.replace("^", "**")
            if any(op in candidate for op in "+-*/%") and len(candidate) >= 3:
                return candidate.rstrip(".")
        return ""

    def _summarise(self, prompt: str, tool_events: list[dict[str, Any]]) -> str:
        weather = next(
            (e.get("result") for e in reversed(tool_events) if e.get("tool") == "weather" and e.get("ok")),
            None,
        )
        todo = next(
            (e.get("result") for e in reversed(tool_events) if e.get("tool") == "todo" and e.get("ok")),
            None,
        )
        calc = next(
            (e.get("result") for e in reversed(tool_events) if e.get("tool") == "calculator" and e.get("ok")),
            None,
        )
        weather_text = ""
        if isinstance(weather, dict):
            weather_text = (
                f"{weather.get('city')} {weather.get('date')}：{weather.get('condition')}，"
                f"{weather.get('temperature_c')}°C，湿度 {weather.get('humidity_percent')}%。"
                "（注意：这是离线模拟天气，不是实时预报）"
            )
        if isinstance(todo, dict):
            pending = todo.get("counts", {}).get("pending", 0)
            text = f"待办已更新：{todo.get('message', '完成')}；当前待完成 {pending} 条。"
            return " ".join(part for part in (weather_text, text) if part)
        if isinstance(calc, dict):
            return f"{calc.get('expression')} = {calc.get('result')}。"
        if weather_text:
            return weather_text
        last = tool_events[-1]
        result = last.get("result")
        if isinstance(result, dict) and "results" in result:
            titles = [str(item.get("title")) for item in result.get("results", [])[:3]]
            return "找到这些资料：" + "、".join(titles) if titles else "没有找到匹配的资料。"
        if isinstance(result, dict) and "content" in result:
            return str(result["content"])[:800]
        return f"工具 {last.get('tool')} 已返回结果：" + json.dumps(result, ensure_ascii=False)[:600]


def create_chat_model(config: Config) -> ChatModel:
    if config.llm_provider in {"mock", "offline", "mock-rules"}:
        return MockChatModel()
    return OpenAICompatibleClient(config)
