"""安全的算术计算器：不使用 ``eval`` / ``exec``。

教学导读
========
最简单的实现是 ``eval(expression)``，但它能执行任意 Python 代码，
是 Agent 玩具项目里最危险的反模式。这里用两步实现真正的计算器：

1. **词法分析（tokenize）**：把 "(1+2)*3" 拆成数字/运算符的列表；
2. **递归下降解析（recursive descent）**：按运算符优先级边解析边计算。

文法（从低到高优先级）::

    expression := term  (("+" | "-") term)*
    term       := unary (("*" | "/" | "//" | "%") unary)*
    unary      := ("+" | "-") unary | power
    power      := primary ("**" unary)?
    primary    := NUMBER | NAME "(" args? ")" | "(" expression ")"

递归下降的好处是代码结构和文法一一对应，非常直观。每层函数只处理一种
优先级，括号通过递归自然实现。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec


class CalculatorError(ValueError):
    """计算器业务错误；最终会转成 ToolExecutionError 返回给模型。"""


# 词法规则，按顺序尝试：
#   number: 12 / 3.14 / .5 / 1e-3
#   name:   sqrt / pi / 自定义函数名（只允许白名单，稍后校验）
#   op:     多字符运算符优先，例如 ** 和 // 必须在 * 和 / 之前匹配
# \s* 允许 token 之间任意空白。
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|//|[-+*/%(),]))"
)
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
# 每个函数映射到 (Python 可调用对象, 最少参数, 最多参数)。
# 绝不把任意名字交给 eval；只允许这张白名单。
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
    """一个词法单元；position 用于错误定位（当前实现主要保留）。"""

    kind: str
    value: str
    position: int


def _tokenize(expression: str) -> list[Token]:
    """把字符串拆成 Token 列表。

    例："(1+2)*3" -> LPAREN(, NUMBER(1), OP(+), NUMBER(2), RPAREN), OP(*), NUMBER(3)
    匹配失败立即报错，而不是跳过未知字符——静默跳过会改变表达式含义。
    """

    tokens: list[Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            # 只有尾部纯空白可以直接结束。
            if expression[position:].strip() == "":
                break
            raise CalculatorError(f"无法识别的字符：{expression[position]!r}")

        kind = match.lastgroup or ""
        raw = match.group(kind)
        tokens.append(Token(kind=kind, value=raw, position=match.start(kind)))
        position = match.end()

        # 防止恶意构造超长表达式消耗 CPU。
        if len(tokens) > _MAX_TOKENS:
            raise CalculatorError("表达式过于复杂")
    return tokens


class _Parser:
    """递归下降解析器：内部不建 AST，直接边解析边算。

    对 Boolean/编程语言解析，通常会把源码解析成抽象语法树；但算术表达式
    顺序固定、没有变量赋值，直接计算更简单。``self.index`` 就是当前看到
    第几个 token 的“光标”。
    """

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.index = 0

    def _peek(self) -> Token | None:
        """向前看一个 token，不消费。"""

        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def _take(self) -> Token:
        """消费并返回当前 token；没有则说明表达式不完整。"""

        token = self._peek()
        if token is None:
            raise CalculatorError("表达式不完整")
        self.index += 1
        return token

    def _accept(self, value: str) -> bool:
        """如果当前 token 等于 value 就消费它，返回是否成功。"""

        token = self._peek()
        if token is not None and token.value == value:
            self.index += 1
            return True
        return False

    def _expect(self, value: str) -> None:
        """强制要求当前 token 是某个值，否则报错。"""

        if not self._accept(value):
            raise CalculatorError(f"缺少 {value!r}")

    def parse(self) -> float:
        """解析入口；解析完必须没有剩余 token。"""

        value = self._expression()
        if self._peek() is not None:
            token = self._peek()
            raise CalculatorError(f"多余的内容：{token.value!r}")
        return value

    def _expression(self) -> float:
        """最低优先级：处理加减。

        ``1+2+3`` 会被循环处理成 ((1+2)+3)，符合左结合。
        """

        value = self._term()
        while True:
            token = self._peek()
            if token is None or token.value not in {"+", "-"}:
                return value
            operator = self._take().value
            right = self._term()
            value = value + right if operator == "+" else value - right

    def _term(self) -> float:
        """处理乘除、整除、取模，优先级高于加减。"""

        value = self._unary()
        while True:
            token = self._peek()
            if token is None or token.value not in {"*", "/", "//", "%"}:
                return value
            operator = self._take().value
            right = self._unary()

            # 先检查 0，给出比 Python ZeroDivisionError 更友好的提示。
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
        """处理一元正负号。

        注意 ``-2 ** 2`` 的语义：先算幂再取负，结果是 -4（与 Python 一致）。
        因此遇到 "-" 时递归调用 _unary，最终落到 _power。
        """

        if self._accept("+"):
            return self._unary()
        if self._accept("-"):
            return -self._unary()
        return self._power()

    def _power(self) -> float:
        """处理幂运算，右结合：2**3**2 = 2**(3**2) = 512。"""

        value = self._primary()
        if self._accept("**"):
            # 注意这里递归 _unary 而不是 _power，支持 2 ** -2。
            exponent = self._unary()

            # 指数上限防止 9**9**9 这类表达式耗尽 CPU/内存。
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
        """处理数字、常量、函数调用和括号。

        白名单机制：只允许 _CONSTANTS/_FUNCTIONS 中的名字；未知标识符
        直接报错，不会交给 Python 求值。
        """

        token = self._take()

        if token.kind == "number":
            try:
                return float(token.value)
            except ValueError as exc:
                raise CalculatorError("数字格式不合法") from exc

        if token.kind == "name":
            name = token.value.lower()

            # 常量不带括号；如果后面跟 "("，则按函数处理（未知函数会报错）。
            if name in _CONSTANTS and not self._accept("("):
                return float(_CONSTANTS[name])
            if name not in _FUNCTIONS:
                raise CalculatorError(f"未知函数或常量：{name}")

            function, min_args, max_args = _FUNCTIONS[name]
            self._expect("(")
            args: list[float] = []

            # 空参数表；否则解析逗号分隔的参数表达式。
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

        # 括号：递归回到最低优先级，天然支持任意嵌套。
        if token.value == "(":
            value = self._expression()
            self._expect(")")
            return value

        raise CalculatorError(f"此处不应出现 {token.value!r}")


def evaluate(expression: str) -> int | float:
    """从字符串到数值的完整流程：校验 -> 分词 -> 解析 -> 结果检查。

    结果检查不是多余的：
    * 1e999 会变成 inf，不能返回给 JSON；
    * 负数开平方可能产生 complex，不能序列化；
    * 过大的值会破坏后续 token/显示。
    """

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

    # 整数值显示为 14 而不是 14.0，更符合用户直觉。
    if float(result).is_integer() and abs(result) <= 2**53:
        return int(result)
    # 消除浮点尾差，例如 0.30000000000000004。
    return round(result, 12)


def calculate(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """ToolSpec 的 handler：把 CalculatorError 转成工具业务错误。"""

    expression = arguments["expression"]
    try:
        result = evaluate(expression)
    except CalculatorError as exc:
        # 工具内部错误类型不直接暴露给 Runtime；转成统一 ToolExecutionError。
        raise ToolExecutionError(str(exc)) from exc
    return ToolResult(
        content={"expression": expression.strip(), "result": result},
        display=f"{expression.strip()} = {result}",
    )


# 注册一个工具 = 提供四件套：name / description / JSON Schema / handler。
# description 会原样进入 system prompt，所以写得越清楚，模型越容易选对。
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
