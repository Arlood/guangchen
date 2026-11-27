"""Context 压缩与组装的单元测试。

重点验证三条不变量：
1. 超预算才压缩；
2. 当前轮永不压缩；
3. 工具调用与结果永不被拆开。
"""

from __future__ import annotations

import json
import unittest

from agent.context import ContextBuilder, estimate_tokens
from agent.session import Session
from tests.support import call


def add_simple_turn(session: Session, index: int, filler: str = "项目进展顺利，风险可控。") -> None:
    session.turn_count += 1
    session.add_message("user", f"第{index}轮问题：" + filler * 5, kind="user")
    session.add_message(
        "assistant",
        f"第{index}轮回答：" + filler * 5,
        thought=f"处理第{index}轮。",
        kind="final",
    )


class ContextBuilderTests(unittest.TestCase):
    def test_token_estimate_handles_cjk_and_ascii(self) -> None:
        self.assertGreater(estimate_tokens("你好世界"), estimate_tokens("hello world"))
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)

    def test_small_context_does_not_compress(self) -> None:
        session = Session.create()
        add_simple_turn(session, 1)
        builder = ContextBuilder(token_budget=4000, recent_token_budget=2000)
        pack = builder.build(session)
        self.assertFalse(pack.compressed)
        self.assertEqual(session.compressed_events, 0)
        self.assertIn("第1轮问题", json.dumps(pack.messages, ensure_ascii=False))

    def test_compression_keeps_current_turn_and_adds_summary(self) -> None:
        session = Session.create()
        for index in range(1, 9):
            add_simple_turn(session, index, filler="这是一个比较长的历史消息用于触发压缩。" * 2)
        builder = ContextBuilder(
            token_budget=800,
            recent_token_budget=280,
            summary_max_chars=1600,
        )
        pack = builder.build(session)
        self.assertTrue(pack.compressed)
        self.assertGreater(session.compressed_events, 0)
        self.assertTrue(session.summary)
        self.assertIn("较早对话的滚动摘要", pack.messages[0]["content"])
        pack_text = json.dumps(pack.messages, ensure_ascii=False)
        recent_text = json.dumps(
            [message for message in pack.messages if message["role"] != "system"],
            ensure_ascii=False,
        )
        self.assertIn("第8轮问题", pack_text)
        self.assertIn("第1轮问题", pack.messages[0]["content"])
        self.assertNotIn("第1轮问题", recent_text)

    def test_compression_is_stable_after_current_turn_only(self) -> None:
        session = Session.create()
        for index in range(1, 7):
            add_simple_turn(session, index, filler="历史内容。" * 20)
        builder = ContextBuilder(token_budget=700, recent_token_budget=250, summary_max_chars=1000)
        first = builder.build(session)
        compressed_after_first = session.compressed_events
        summary_after_first = session.summary
        second = builder.build(session)
        self.assertEqual(second.compressed_events, compressed_after_first)
        self.assertEqual(session.summary, summary_after_first)
        self.assertTrue(first.compressed)
        self.assertIn("第6轮问题", json.dumps(second.messages, ensure_ascii=False))

    def test_tool_call_and_result_are_never_split(self) -> None:
        session = Session.create()
        session.turn_count = 1
        session.add_message("user", "帮我算一个很长的题目。", kind="user")
        session.add_message(
            "assistant",
            "",
            thought="需要计算。",
            kind="tool_call",
            tool_call={"name": "calculator", "arguments": {"expression": "2+2"}},
        )
        session.add_message(
            "tool",
            "",
            kind="tool_result",
            tool_call={"name": "calculator", "arguments": {"expression": "2+2"}},
            tool_result={
                "ok": True,
                "content": {"expression": "2+2", "result": 4},
                "error_code": None,
                "error": None,
                "duration_ms": 1,
            },
        )
        session.add_message("assistant", "结果是 4。", thought="完成。", kind="final")
        for index in range(2, 8):
            add_simple_turn(session, index, filler="补充历史。" * 20)
        builder = ContextBuilder(token_budget=700, recent_token_budget=280, summary_max_chars=800)
        pack = builder.build(session)
        rendered = json.dumps(pack.messages, ensure_ascii=False)
        # Either the whole old turn is gone, or both its tool call and result
        # (summarised as a result) survive.  A dangling call is invalid.
        if '"calculator"' in rendered and "tool_call" in rendered:
            self.assertIn("TOOL_RESULT", rendered)
        self.assertIn("第7轮问题", rendered)

    def test_current_turn_is_not_compressed_even_over_budget(self) -> None:
        session = Session.create()
        session.turn_count = 1
        session.add_message("user", "超长当前输入。" * 300, kind="user")
        builder = ContextBuilder(token_budget=300, recent_token_budget=100)
        pack = builder.build(session)
        self.assertFalse(pack.compressed)
        self.assertEqual(session.compressed_events, 0)
        self.assertIn("超长当前输入", json.dumps(pack.messages, ensure_ascii=False))

    def test_tool_result_payload_is_clipped_to_valid_json(self) -> None:
        session = Session.create()
        session.turn_count = 1
        session.add_message("user", "读取大文件", kind="user")
        huge = "X" * 5000
        session.add_message(
            "tool",
            "",
            kind="tool_result",
            tool_call={"name": "read_docs", "arguments": {"path": "x.md"}},
            tool_result={"ok": True, "content": {"content": huge}, "duration_ms": 3},
        )
        builder = ContextBuilder(
            token_budget=6000,
            max_tool_result_chars=250,
        )
        pack = builder.build(session)
        tool_message = next(message for message in pack.messages if message["content"].startswith("TOOL_RESULT"))
        payload = json.loads(tool_message["content"].split("\n", 1)[1])
        self.assertTrue(payload["result"]["_truncated"])
        self.assertLess(len(json.dumps(payload, ensure_ascii=False)), 500)

    def test_summary_is_bounded(self) -> None:
        session = Session.create()
        for index in range(1, 20):
            add_simple_turn(session, index, filler="很长的历史对话内容。" * 16)
        builder = ContextBuilder(
            token_budget=500,
            recent_token_budget=180,
            summary_max_chars=500,
        )
        builder.build(session)
        self.assertLessEqual(len(session.summary), 500)
        self.assertIn("更早的摘要已折叠", session.summary)

    def test_extra_working_memory_is_placed_before_messages(self) -> None:
        session = Session.create()
        add_simple_turn(session, 1)
        builder = ContextBuilder(token_budget=4000)
        pack = builder.build(session, extra_context="## 工作记忆\n- #1 买牛奶")
        system_messages = [m for m in pack.messages if m["role"] == "system"]
        self.assertTrue(any("买牛奶" in m["content"] for m in system_messages))
        self.assertEqual(pack.messages[-1]["role"], "assistant")

    def test_thoughts_are_included_in_recent_history(self) -> None:
        session = Session.create()
        session.turn_count = 1
        session.add_message("user", "你好", kind="user")
        session.add_message("assistant", "你好呀", thought="礼貌问候。", kind="final")
        pack = ContextBuilder(token_budget=4000).build(session)
        assistant = next(m for m in pack.messages if m["role"] == "assistant")
        envelope = json.loads(assistant["content"])
        self.assertEqual(envelope["thought"], "礼貌问候。")
        self.assertEqual(envelope["final"], "你好呀")


if __name__ == "__main__":
    unittest.main()
