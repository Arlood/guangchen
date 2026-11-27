"""协议解析的行为文档：哪些输出应被接受，哪些必须拒绝。

每个测试名都对应一条协议规则；失败时先看测试名，再看
``agent/protocol.py`` 的对应分支。
"""

from __future__ import annotations

import json
import unittest

from agent.errors import ProtocolError
from agent.protocol import ToolCall, parse_agent_turn, render_assistant_message
from tests.support import call, final


class ProtocolParserTests(unittest.TestCase):
    def test_plain_final(self) -> None:
        turn = parse_agent_turn(final("答案是 42", "已知条件足够。"))
        self.assertEqual(turn.kind, "final")
        self.assertEqual(turn.final, "答案是 42")
        self.assertEqual(turn.thought, "已知条件足够。")
        self.assertIsNone(turn.tool_call)

    def test_fenced_tool_call(self) -> None:
        raw = "```json\n" + call("calculator", {"expression": "1+2"}) + "\n```"
        turn = parse_agent_turn(raw)
        self.assertEqual(turn.kind, "tool_call")
        self.assertEqual(turn.tool_call, ToolCall("calculator", {"expression": "1+2"}))

    def test_json_surrounded_by_prose(self) -> None:
        raw = "好的，我先计算。\n" + final("14") + "\n以上。"
        turn = parse_agent_turn(raw)
        self.assertEqual(turn.final, "14")

    def test_nested_braces_inside_json_string(self) -> None:
        raw = json.dumps(
            {"thought": "字符串里有 {大括号}", "final": "结果 {'a': 1}"},
            ensure_ascii=False,
        )
        turn = parse_agent_turn(raw)
        self.assertEqual(turn.final, "结果 {'a': 1}")
        self.assertIn("{大括号}", turn.thought)

    def test_string_arguments_are_normalised(self) -> None:
        raw = json.dumps(
            {
                "thought": "查一下",
                "tool_call": {"name": "weather", "arguments": '{"city": "北京"}'},
            }
        )
        turn = parse_agent_turn(raw)
        self.assertEqual(turn.tool_call.arguments, {"city": "北京"})

    def test_tool_name_shorthand(self) -> None:
        raw = json.dumps({"tool_call": "calculator", "arguments": {"expression": "2+2"}})
        turn = parse_agent_turn(raw)
        self.assertEqual(turn.tool_call.name, "calculator")

    def test_answer_alias(self) -> None:
        turn = parse_agent_turn('{"thought":"ok","answer":"用别名也可以"}')
        self.assertEqual(turn.final, "用别名也可以")

    def test_rejects_both_terminal_actions(self) -> None:
        raw = json.dumps(
            {
                "thought": "x",
                "final": "done",
                "tool_call": {"name": "todo", "arguments": {}},
            }
        )
        with self.assertRaises(ProtocolError):
            parse_agent_turn(raw)

    def test_rejects_neither_terminal_action(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn('{"thought":"只有想法"}')

    def test_rejects_empty_final(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn('{"thought":"x","final":"   "}')

    def test_rejects_empty_output(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn("   ")

    def test_rejects_malformed_json(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn("这不是 JSON")

    def test_rejects_invalid_tool_name(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn(
                '{"thought":"x","tool_call":{"name":"../etc/passwd","arguments":{}}}'
            )

    def test_rejects_non_object_arguments(self) -> None:
        with self.assertRaises(ProtocolError):
            parse_agent_turn(
                '{"thought":"x","tool_call":{"name":"calculator","arguments":[1,2]}}'
            )

    def test_render_assistant_message_round_trip(self) -> None:
        rendered = render_assistant_message("思考", tool_call=ToolCall("todo", {"action": "list"}))
        parsed = parse_agent_turn(rendered)
        self.assertEqual(parsed.thought, "思考")
        self.assertEqual(parsed.tool_call.name, "todo")

    def test_raw_is_preserved(self) -> None:
        raw = "prefix " + final("ok") + " suffix"
        self.assertEqual(parse_agent_turn(raw).raw, raw)


if __name__ == "__main__":
    unittest.main()
