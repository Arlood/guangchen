"""解析 LLM 的“单 JSON 对象”输出协议。

教学导读
========
Agent 与 LLM 之间最重要的契约就在这里。系统提示词要求模型每轮只返回
下面两种 JSON 之一::

    {"thought": "为什么要这样做", "tool_call": {"name": "工具名", "arguments": {...}}}
    {"thought": "为什么可以直接回答", "final": "给用户的最终回答"}

其中 ``tool_call`` 和 ``final`` 是互斥的“终止动作”。一轮只能选一个，
否则 Runtime 不知道是该执行工具还是结束回答。

为什么要自己解析，而不是直接让模型返回 Python 对象？
----------------------------------------------------
LLM 的真实输出是字符串，而且不同模型会“自由发挥”：

* 把 JSON 包在 Markdown ```json ... ``` 代码围栏里；
* 在 JSON 前写一句“好的，我来计算”；
* 把 arguments 序列化成字符串，而不是对象；
* 使用 answer / reasoning 等同义字段名。

本模块的原则是：

* **传输层宽容**：尽量从周围文字中把 JSON 找出来；
* **语义层严格**：最终必须恰好有一个终止动作，且工具名、参数类型合法。

这样既提高真实模型的兼容性，又不会让 Runtime 收到含糊的指令。

给初学者的阅读顺序
------------------
1. 先看 ``ToolCall`` / ``AgentTurn``：解析后的数据长什么样；
2. 再看 ``_candidate_objects``：怎么从一堆文字里找 JSON；
3. 然后看 ``_from_object``：怎么校验并转换成 AgentTurn；
4. 最后看 ``parse_agent_turn``：总入口如何串起来。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .errors import ProtocolError


# 匹配 Markdown 代码围栏，例如 ```json {...} ```。
# re.DOTALL 让 "." 也能匹配换行，因此多行 JSON 可以被完整捕获。
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)

# 工具名只允许字母/数字/下划线/点/短横线，且必须以字母或下划线开头。
# 这是一道安全边界：工具名最终用于查注册表，不能包含路径分隔符等字符。
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ToolCall:
    """一次工具调用的结构化表示。

    ``frozen=True`` 表示实例创建后不能再改，避免解析完成后被其他代码
    意外修改。``arguments`` 必须是普通 dict，方便做 JSON Schema 校验。
    """

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转成可写入 session / JSON 响应的形式。"""

        return {"name": self.name, "arguments": self.arguments}


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """模型一次输出的解析结果。

    不变量（invariant）：``final`` 和 ``tool_call`` 有且只有一个非空。
    ``raw`` 保存模型原始文本，用于调试和“解析失败后让模型改正”。
    """

    thought: str
    final: str | None = None
    tool_call: ToolCall | None = None
    raw: str = ""

    @property
    def kind(self) -> str:
        """给日志/UI 用的简短类型：tool_call 或 final。"""

        return "tool_call" if self.tool_call is not None else "final"

    def to_dict(self) -> dict[str, Any]:
        return {
            "thought": self.thought,
            "final": self.final,
            "tool_call": self.tool_call.to_dict() if self.tool_call else None,
        }


def _candidate_objects(text: str) -> list[Any]:
    """从模型输出中收集“可能像 JSON”的对象，按尝试优先级排序。

    这里不做复杂的 JSON 修复（例如补逗号），而是尝试三种常见的合法载体：

    1. 整段文本本身就是一个 JSON；
    2. Markdown 代码围栏中的内容；
    3. 文本中任意一个以 ``{`` 开头的平衡 JSON 对象。

    返回 list 而不是直接抛错，是为了让上层可以按顺序尝试；某个候选
    语义不合法时，还可能存在下一个可用的候选。
    """

    candidates: list[Any] = []
    # lstrip("\ufeff") 去掉某些模型/文件开头的 BOM 零宽字符。
    stripped = text.strip().lstrip("\ufeff")
    if not stripped:
        return candidates

    def attempt(value: str) -> None:
        """尝试 json.loads；失败时静默跳过，不影响后续候选。"""

        value = value.strip()
        if not value:
            return
        try:
            candidates.append(json.loads(value))
        except (json.JSONDecodeError, ValueError):
            pass

    # 策略 1：整段就是 JSON（最常见、最理想）。
    attempt(stripped)

    # 策略 2：Markdown 代码围栏。
    for match in _FENCE_RE.finditer(stripped):
        attempt(match.group(1))

    # 策略 3：逐个扫描 "{"，用 raw_decode 只解析从该位置开始的一个完整
    # JSON 值。它在遇到对象结束时就停止，因此不会受 JSON 后面的中文影响。
    # 例如 "好的：{"a":{"b":1}} 完毕" 会正确得到 {"a":{"b":1}}。
    decoder = json.JSONDecoder()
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
    """按优先级读取同义字段。

    返回值第一个元素表示“字段是否存在”，第二个元素是值。不能只用
    ``obj.get(name)``，因为显式写 ``"final": null`` 和“没有 final 字段”
    在语义上应该区分开。
    """

    for name in names:
        if name in obj:
            return True, obj[name]
    return False, None


def _normalise_thought(value: Any) -> str:
    """兼容字符串、null、以及“内容分段数组”形式的 thought。"""

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    # 少数 OpenAI 兼容服务会把 content 返回成 [{"type":"text","text":...}]。
    # 这里只保留文本片段，避免把 dict 直接 str() 成难看的原始内容。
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
    """把工具参数统一成 dict。

    模型常见两种写法：
        "arguments": {"city": "北京"}
        "arguments": "{\\"city\\": \\"北京\\"}"
    第二种是“JSON 字符串里再套 JSON”，需要再解析一次。最终一定要得到
    dict，因为后面的 Schema 校验和工具调用都按对象处理。
    """

    if value is None:
        # 无参工具可以省略 arguments。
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
    """把一个候选 JSON 对象校验并转换成 AgentTurn。

    这是解析器的“语义层”，依次检查：
    * 是否恰好有 final / tool_call 之一；
    * final 是否非空字符串；
    * tool_call 结构、名称、参数是否合法。

    任何失败都抛 ProtocolError，由 Runtime 决定是否让模型重试。
    """

    # 接受少量同义字段名。值本身仍然要经过严格类型检查。
    has_final, final_value = _pick_field(obj, ("final", "answer", "response"))
    has_call, call_value = _pick_field(obj, ("tool_call", "action", "tool"))

    # 关键不变量：一轮只能做一件事。
    if has_final and has_call:
        raise ProtocolError("同一轮不能同时包含 final 和 tool_call")
    if not has_final and not has_call:
        raise ProtocolError("JSON 中必须包含 final 或 tool_call")

    has_thought, thought_value = _pick_field(obj, ("thought", "reasoning", "thinking"))
    thought = _normalise_thought(thought_value) if has_thought else ""

    # 分支 A：直接回答。
    if has_final:
        if not isinstance(final_value, str):
            raise ProtocolError("final 必须是字符串")
        final = final_value.strip()
        if not final:
            raise ProtocolError("final 不能为空")
        return AgentTurn(thought=thought, final=final, raw=raw)

    # 分支 B：调用工具。兼容两种常见结构：
    #   {"tool_call": {"name": "...", "arguments": {...}}}
    #   {"tool_call": "calculator", "arguments": {...}}
    if isinstance(call_value, str):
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

    # 注意：这里只做“协议级”校验（名字/对象），具体工具是否存在、
    # 参数是否符合该工具的 Schema，由 ToolRegistry 在 Runtime 中检查。
    return AgentTurn(
        thought=thought,
        tool_call=ToolCall(name=name.strip(), arguments=_normalise_arguments(arguments)),
        raw=raw,
    )


def parse_agent_turn(text: str) -> AgentTurn:
    """把模型原始文本解析成 AgentTurn（解析总入口）。

    参数
    ----
    text:
        LLM 返回的原始 content，可能是带解释/代码围栏的字符串。

    返回
    ----
    AgentTurn:
        thought + 二选一的 final / tool_call。

    异常
    ----
    ProtocolError:
        错误消息会直接反馈给模型，所以这里使用“模型能看懂并修正”的中文，
        而不是 Python traceback。

    教学提示
    --------
    解析失败不等于程序崩溃。Runtime 会把错误写进 context，让模型重新
    输出；连续失败达到上限才结束。这就是“Agent 的错误恢复”比普通
    API 调用多出来的一层。
    """

    # 边界防护：空输出和超大输出都不值得继续解析。
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("模型返回为空，期望一个 JSON 对象")
    if len(text) > 200_000:
        raise ProtocolError("模型返回内容过长")

    # 多个候选按出现顺序尝试，但只接受“语义合法”的那一个。
    # 记录最后一个语义错误，比只报“找不到 JSON”更有帮助。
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
    """把助手轮次重新序列化成协议 JSON，供对话历史使用。

    为什么历史里也要保存成 JSON？
    因为下一轮模型会看到自己之前的输出，保持同一种格式可以强化协议，
    并让“思考 + 行动”在历史中保持结构化。
    """

    payload: dict[str, Any] = {"thought": thought or ""}
    if tool_call is not None:
        payload["tool_call"] = tool_call.to_dict()
    else:
        payload["final"] = final or ""
    # separators 去掉多余空格，减少 token；ensure_ascii=False 保留中文。
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
