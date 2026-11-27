"""一个刻意保持小巧的 JSON Schema 校验器。

教学导读
========
JSON Schema 是一套“用 JSON 描述 JSON 结构”的标准。完整实现很大，本项目
只实现工具 Schema 实际用到的子集：

    类型 / 必填字段 / 属性 / 禁止额外字段 / 枚举 / 数值范围 /
    字符串长度 / 正则 / 数组长度与元素

自己写校验器的价值：
1. 不依赖第三方包，运行时零依赖；
2. 错误消息可以按 Agent 的需要定制，直接反馈给模型；
3. 初学者能看清“参数校验”到底在做什么，而不是调用黑盒。
"""

from __future__ import annotations

from typing import Any

from ..errors import ToolValidationError


# JSON Schema 类型 -> Python 类型的映射。
# 注意 integer/number 不能简单使用 isinstance(..., int)，因为 Python 中
# bool 是 int 的子类（True == 1），会导致 true 被误判为数字。
_TYPE_NAMES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "null": type(None),
}


def _is_type(value: Any, expected: str) -> bool:
    """判断 Python 值是否符合 JSON Schema 的类型名。"""

    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    py_type = _TYPE_NAMES.get(expected)
    if py_type is None:
        # 未知类型名不应让程序崩溃；返回 False 会让上层报“类型错误”。
        return False
    return isinstance(value, py_type)


def _type_label(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _fail(path: str, message: str) -> None:
    """统一的校验失败出口。

    path 使用 JSONPath 风格（$ / $.city / $.items[0]），让模型能准确定位
    是哪个参数错了，而不是只看到“参数不合法”。
    """

    raise ToolValidationError(f"参数 {path} {message}", details={"path": path})


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """校验工具参数；失败抛 ToolValidationError（不返回 bool）。

    抛异常而不是返回错误列表，是因为“参数不合法的工具不能继续执行”。
    异常会在 ToolRegistry 边界被转换成可回传给模型的 ToolOutcome。
    """

    if not isinstance(arguments, dict):
        raise ToolValidationError("工具参数必须是一个 JSON 对象")

    _validate(schema, arguments, "$")


def _validate(schema: Any, value: Any, path: str) -> None:
    """递归校验一个值。每个 if 只负责一个 Schema 关键字。"""

    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_is_type(value, item) for item in allowed):
            _fail(path, f"类型错误：期望 {'/'.join(map(str, allowed))}，实际 {_type_label(value)}")

    if "enum" in schema and value not in schema["enum"]:
        _fail(path, f"必须是 {schema['enum']!r} 之一")

    if "const" in schema and value != schema["const"]:
        _fail(path, f"必须等于 {schema['const']!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            _fail(path, f"长度不能小于 {schema['minLength']}")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            _fail(path, f"长度不能大于 {schema['maxLength']}")
        if "pattern" in schema:
            import re

            if re.search(str(schema["pattern"]), value) is None:
                _fail(path, "格式不合法")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            _fail(path, f"不能小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            _fail(path, f"不能大于 {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            _fail(path, f"至少需要 {schema['minItems']} 项")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            _fail(path, f"最多允许 {schema['maxItems']} 项")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate(item_schema, item, f"{path}[{index}]")

    if isinstance(value, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                _fail(path, f"缺少必填字段 {key!r}")
        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            for key, child in properties.items():
                if key in value:
                    _validate(child, value[key], f"{path}.{key}")
        additional = schema.get("additionalProperties", True)
        if additional is False and isinstance(properties, dict):
            extras = sorted(set(value) - set(properties))
            if extras:
                _fail(path, f"包含未知字段 {', '.join(extras)}")
