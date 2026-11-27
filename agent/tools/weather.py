"""确定性的离线模拟天气工具。

教学导读
========
真实天气 API 需要额外密钥和网络，不适合最小项目。这里用
``sha256(city + date)`` 做种子生成稳定的温度/湿度/天气，同一输入永远
得到同一结果，测试可以精确断言。

最重要的设计不是“像真天气”，而是**诚实**：返回 ``is_mock=True`` 和
``source="mock-weather"``，并要求模型向用户说明这是模拟数据。Agent 工具
可以模拟，但不能假装自己查了实时数据。
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Any

from ..errors import ToolExecutionError
from .base import ToolContext, ToolResult, ToolSpec

# 每个城市给一个粗略气候区间 (最低温, 最高温, 降雨倾向)。
# 这不是真实气象数据，只是让模拟结果有地区差异。
_CITY_CLIMATE = {
    "北京": (12, 38, 0.28),
    "beijing": (12, 38, 0.28),
    "上海": (17, 31, 0.55),
    "shanghai": (17, 31, 0.55),
    "广州": (21, 33, 0.68),
    "guangzhou": (21, 33, 0.68),
    "深圳": (22, 32, 0.66),
    "shenzhen": (22, 32, 0.66),
    "杭州": (16, 31, 0.58),
    "hangzhou": (16, 31, 0.58),
    "成都": (13, 27, 0.62),
    "chengdu": (13, 27, 0.62),
    "武汉": (15, 31, 0.56),
    "wuhan": (15, 31, 0.56),
    "西安": (11, 30, 0.35),
    "xian": (11, 30, 0.35),
    "南京": (14, 31, 0.55),
    "nanjing": (14, 31, 0.55),
}
_CONDITIONS = ["晴", "多云", "阴", "小雨", "阵雨", "雷阵雨", "雾"]
_ADVICE = {
    "晴": "适合外出，注意防晒。",
    "多云": "体感舒适，适合安排户外活动。",
    "阴": "天色偏暗，出门可带一件薄外套。",
    "小雨": "记得带伞，路面湿滑。",
    "阵雨": "雨势可能间歇，随身带伞更稳妥。",
    "雷阵雨": "尽量减少户外停留，注意防雷。",
    "雾": "能见度较低，出行注意安全。",
}


def _seed(city: str, day: str) -> int:
    """用 SHA-256 生成稳定随机种子，保证同城同日结果可复现。"""

    digest = hashlib.sha256(f"{city.casefold()}|{day}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def mock_weather(city: str, day: str | None = None) -> dict[str, Any]:
    """生成一条确定性的模拟天气记录。"""

    # 手工校验城市/日期，给出比 ValueError 更友好的工具错误。
    city = city.strip()
    city = city.strip()
    if not city:
        raise ToolExecutionError("城市不能为空")
    if len(city) > 50:
        raise ToolExecutionError("城市名称过长")
    if day:
        try:
            parsed_day = date.fromisoformat(day)
        except ValueError as exc:
            raise ToolExecutionError("date 必须使用 YYYY-MM-DD 格式") from exc
    else:
        parsed_day = datetime.now().date()
    day_text = parsed_day.isoformat()
    seed = _seed(city, day_text)
    low, high, rain_bias = _CITY_CLIMATE.get(city.casefold(), (14, 30, 0.42))

    # 用不同的“除法偏移”从同一个种子派生不同字段，避免所有值同步变化。
    span = max(1, high - low)
    temperature = low + seed % (span + 1)
    humidity = 35 + (seed // 11) % 55
    condition = _CONDITIONS[(seed // 7) % len(_CONDITIONS)]

    # 湿度高时把晴天改成小雨，让结果看起来更连贯。
    if humidity / 100 > rain_bias and condition in {"晴", "多云"}:
        condition = "小雨"
    wind = 1 + (seed // 17) % 5
    return {
        "city": city,
        "date": day_text,
        "condition": condition,
        "temperature_c": temperature,
        "humidity_percent": humidity,
        "wind_level": wind,
        "advice": _ADVICE.get(condition, "请留意天气变化。"),
        "source": "mock-weather",
        "is_mock": True,
        "note": "这是离线模拟天气，不是实时预报；向用户说明数据为模拟。",
    }


def get_weather(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    result = mock_weather(
        str(arguments["city"]),
        str(arguments["date"]) if arguments.get("date") else None,
    )
    return ToolResult(
        content=result,
        display=f"{result['city']} {result['date']} {result['condition']} {result['temperature_c']}°C",
    )


WEATHER_TOOL = ToolSpec(
    name="weather",
    description=(
        "查询城市某天的天气。当前为离线 mock 数据，不是实时预报；"
        "回答时必须明确说明这是模拟天气。date 省略时使用今天。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名，例如 北京、上海、深圳",
                "minLength": 1,
                "maxLength": 50,
            },
            "date": {
                "type": "string",
                "description": "可选日期，格式 YYYY-MM-DD；省略表示今天",
                "pattern": r"^\d{4}-\d{2}-\d{2}$",
            },
        },
        "required": ["city"],
        "additionalProperties": False,
    },
    handler=get_weather,
)
