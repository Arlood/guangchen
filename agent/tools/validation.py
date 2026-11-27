"""A deliberately small JSON-Schema validator.

Only the keywords used by this project's tool schemas are implemented.  Keeping
validation in-house means the runtime has no third-party dependency and the
agent receives actionable errors instead of Python tracebacks.
"""

from __future__ import annotations

from typing import Any

from ..errors import ToolValidationError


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
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    py_type = _TYPE_NAMES.get(expected)
    if py_type is None:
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
    raise ToolValidationError(f"参数 {path} {message}", details={"path": path})


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Validate ``arguments`` against the supported JSON Schema subset."""

    if not isinstance(arguments, dict):
        raise ToolValidationError("工具参数必须是一个 JSON 对象")

    _validate(schema, arguments, "$")


def _validate(schema: Any, value: Any, path: str) -> None:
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
