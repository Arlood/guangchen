"""A safe arithmetic calculator (no ``eval`` / ``exec``)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec


class CalculatorError(ValueError):
    pass


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|//|[-+*/%(),]))"
)
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FUNCTIONS = {
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (round, 1, 2),
    "min": (min, 1, 8),
    "max": (max, 1, 8),
    "sin": (math.sin, 1, 1),
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
    "log": (math.log, 1, 2),
    "ln": (math.log, 1, 1),
    "log10": (math.log10, 1, 1),
    "exp": (math.exp, 1, 1),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
}
_MAX_TOKENS = 200
_MAX_EXPRESSION_CHARS = 200
_MAX_EXPONENT = 100


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: str
    position: int


def _tokenize(expression: str) -> list[Token]:
    tokens: list[Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            if expression[position:].strip() == "":
                break
            raise CalculatorError(f"无法识别的字符：{expression[position]!r}")
        kind = match.lastgroup or ""
        raw = match.group(kind)
        tokens.append(Token(kind=kind, value=raw, position=match.start(kind)))
        position = match.end()
        if len(tokens) > _MAX_TOKENS:
            raise CalculatorError("表达式过于复杂")
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.index = 0

    def _peek(self) -> Token | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def _take(self) -> Token:
        token = self._peek()
        if token is None:
            raise CalculatorError("表达式不完整")
        self.index += 1
        return token

    def _accept(self, value: str) -> bool:
        token = self._peek()
        if token is not None and token.value == value:
            self.index += 1
            return True
        return False

    def _expect(self, value: str) -> None:
        if not self._accept(value):
            raise CalculatorError(f"缺少 {value!r}")

    def parse(self) -> float:
        value = self._expression()
        if self._peek() is not None:
            token = self._peek()
            raise CalculatorError(f"多余的内容：{token.value!r}")
        return value

    def _expression(self) -> float:
        value = self._term()
        while True:
            token = self._peek()
            if token is None or token.value not in {"+", "-"}:
                return value
            operator = self._take().value
            right = self._term()
            value = value + right if operator == "+" else value - right

    def _term(self) -> float:
        value = self._unary()
        while True:
            token = self._peek()
            if token is None or token.value not in {"*", "/", "//", "%"}:
                return value
            operator = self._take().value
            right = self._unary()
            if operator == "*":
                value *= right
            elif operator == "/":
                if right == 0:
                    raise CalculatorError("除数不能为 0")
                value /= right
            elif operator == "//":
                if right == 0:
                    raise CalculatorError("除数不能为 0")
                value //= right
            else:
                if right == 0:
                    raise CalculatorError("取模的除数不能为 0")
                value %= right

    def _unary(self) -> float:
        if self._accept("+"):
            return self._unary()
        if self._accept("-"):
            return -self._unary()
        return self._power()

    def _power(self) -> float:
        value = self._primary()
        if self._accept("**"):
            exponent = self._unary()
            if abs(exponent) > _MAX_EXPONENT:
                raise CalculatorError(f"指数绝对值不能超过 {_MAX_EXPONENT}")
            if value < 0 and not float(exponent).is_integer():
                raise CalculatorError("负数的非整数次幂不是实数")
            try:
                value = value ** exponent
            except (OverflowError, ZeroDivisionError) as exc:
                raise CalculatorError("幂运算溢出或除零") from exc
        return value

    def _primary(self) -> float:
        token = self._take()
        if token.kind == "number":
            try:
                return float(token.value)
            except ValueError as exc:
                raise CalculatorError("数字格式不合法") from exc
        if token.kind == "name":
            name = token.value.lower()
            if name in _CONSTANTS and not self._accept("("):
                return float(_CONSTANTS[name])
            if name not in _FUNCTIONS:
                raise CalculatorError(f"未知函数或常量：{name}")
            function, min_args, max_args = _FUNCTIONS[name]
            self._expect("(")
            args: list[float] = []
            if not self._accept(")"):
                while True:
                    args.append(self._expression())
                    if self._accept(")"):
                        break
                    self._expect(",")
            if not min_args <= len(args) <= max_args:
                raise CalculatorError(
                    f"{name} 需要 {min_args} 到 {max_args} 个参数，实际 {len(args)} 个"
                )
            try:
                return float(function(*args))
            except (ValueError, TypeError, OverflowError) as exc:
                raise CalculatorError(f"{name} 的参数或结果不合法") from exc
        if token.value == "(":
            value = self._expression()
            self._expect(")")
            return value
        raise CalculatorError(f"此处不应出现 {token.value!r}")


def evaluate(expression: str) -> int | float:
    expr = expression.strip()
    if not expr:
        raise CalculatorError("表达式不能为空")
    if len(expr) > _MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"表达式不能超过 {_MAX_EXPRESSION_CHARS} 个字符")
    tokens = _tokenize(expr)
    if not tokens:
        raise CalculatorError("表达式不能为空")
    result = _Parser(tokens).parse()
    if isinstance(result, complex) or not math.isfinite(result):
        raise CalculatorError("结果不是有限数值")
    if abs(result) > 1e100:
        raise CalculatorError("结果过大")
    if float(result).is_integer() and abs(result) <= 2**53:
        return int(result)
    return round(result, 12)


def calculate(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    expression = arguments["expression"]
    try:
        result = evaluate(expression)
    except CalculatorError as exc:
        raise ToolExecutionError(str(exc)) from exc
    return ToolResult(
        content={"expression": expression.strip(), "result": result},
        display=f"{expression.strip()} = {result}",
    )


CALCULATOR = ToolSpec(
    name="calculator",
    description=(
        "安全地计算算术表达式。支持 + - * / // % **、括号，"
        "以及 sqrt/abs/round/min/max/sin/cos/tan/log/ln/exp/floor/ceil 和常量 pi/e。"
        "任何需要精确算术的问题都应使用本工具，不要心算。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的表达式，例如 (12+8)*3 或 sqrt(2)",
                "minLength": 1,
                "maxLength": 200,
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
    handler=calculate,
)
