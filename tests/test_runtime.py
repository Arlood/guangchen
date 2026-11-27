"""Runtime 主循环的端到端行为测试。

所有模型输出都由 ScriptedLLM 预先排队，因此可以精确模拟：
直接回答、工具调用、追问、格式错误、上游失败和达到最大步数。
这些测试也是理解 Runtime 状态机的最好入口。
"""

from __future__ import annotations

import json
import unittest

from agent.app import AgentApplication
from agent.errors import AgentError, LLMError, SessionNotFound
from tests.support import (
    ScriptedLLM,
    all_text,
    call,
    cleanup,
    final,
    make_config,
    make_temp_dir,
    user_text,
)


class RuntimeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()
        self.addCleanup(cleanup, self.tmp)
        self.config = make_config(self.tmp)
        self.llm = ScriptedLLM([])
        self.app = AgentApplication(self.config, llm=self.llm)

    def make_session(self):
        return self.app.create_session()["session"]


class BasicLoopTests(RuntimeTestCase):
    def test_direct_final_round_trip(self) -> None:
        session = self.make_session()
        self.llm.responses.append(final("你好，我是 Agent。", "简单问候，直接回答。"))
        result, data = self.app.run(session["id"], "你好")

        self.assertTrue(result.ok)
        self.assertEqual(result.final, "你好，我是 Agent。")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.error_code, None)
        self.assertEqual(data["session"]["messages"][0]["content"], "你好")
        self.assertEqual(data["session"]["messages"][-1]["kind"], "final")
        self.assertEqual(data["session"]["messages"][-1]["thought"], "简单问候，直接回答。")
        self.assertEqual(data["session"]["title"], "你好")

    def test_tool_call_then_final_and_trace(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(
            [
                call("calculator", {"expression": "(128+72)/4"}, "需要精确计算。"),
                final("结果是 50。", "工具已返回结果。"),
            ]
        )
        result, data = self.app.run(session["id"], "计算 (128+72)/4")

        self.assertTrue(result.ok)
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.final, "结果是 50。")
        self.assertEqual([item["name"] for item in result.tool_calls], ["calculator"])
        self.assertTrue(result.tool_calls[0]["ok"])
        messages = data["session"]["messages"]
        self.assertEqual(
            [message["role"] for message in messages],
            ["user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(messages[1]["kind"], "tool_call")
        self.assertEqual(messages[2]["tool_result"]["content"]["result"], 50)

        # The next prompt saw the tool result, not just the final answer.
        second_prompt = all_text(self.llm.calls[1])
        self.assertIn("TOOL_RESULT", second_prompt)
        self.assertIn('"result":50', second_prompt.replace(" ", ""))
        self.assertIn('"tool":"calculator"', second_prompt.replace(" ", ""))
        self.assertIn("calculator", second_prompt)

        event_names = [event["event"] for event in result.trace]
        for expected in ("run_start", "context_built", "llm_request", "tool_call", "tool_result", "final"):
            self.assertIn(expected, event_names)
        self.assertTrue(all(event["trace_id"] == result.trace_id for event in result.trace))
        self.assertTrue(result.trace_id.startswith("tr_"))

    def test_unknown_tool_is_observed_by_model(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(
            [
                call("nonexistent", {"x": 1}),
                final("工具不可用，我换个方式回答。"),
            ]
        )
        result, _ = self.app.run(session["id"], "用不存在的工具")
        self.assertTrue(result.ok)
        self.assertFalse(result.tool_calls[0]["ok"])
        self.assertIn("tool_not_found", all_text(self.llm.calls[1]))
        self.assertIn("tool_result", [event["event"] for event in result.trace])

    def test_invalid_tool_arguments_are_observed_by_model(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(
            [
                call("calculator", {}),
                final("参数缺了，改成直接说明。"),
            ]
        )
        result, _ = self.app.run(session["id"], "计算")
        self.assertTrue(result.ok)
        self.assertIn("tool_validation_error", all_text(self.llm.calls[1]))
        self.assertIn("expression", all_text(self.llm.calls[1]))

    def test_pure_conversation_follow_up_keeps_history(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(
            [
                final("好的，你叫小明。"),
                final("你刚才说你叫小明。"),
            ]
        )
        self.app.run(session["id"], "我叫小明，请记住。")
        result, _ = self.app.run(session["id"], "我叫什么？")
        self.assertTrue(result.ok)
        prompt_text = all_text(self.llm.calls[1])
        self.assertIn("我叫小明", prompt_text)
        self.assertIn("你叫小明", prompt_text)

    def test_tool_follow_up_uses_persisted_todo_and_working_memory(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(
            [
                call("weather", {"city": "北京"}),
                call("todo", {"action": "add", "text": "出门带伞"}),
                final("北京今天是模拟多云，已记录待办：出门带伞。"),
            ]
        )
        result, data = self.app.run(session["id"], "查一下北京天气，并记一条待办：出门带伞")
        self.assertTrue(result.ok)
        self.assertEqual([item["name"] for item in result.tool_calls], ["weather", "todo"])
        self.assertEqual(data["todos"]["counts"]["pending"], 1)

        self.llm.responses.append(final("你让我记的是「出门带伞」。"))
        result2, data2 = self.app.run(session["id"], "我刚才让你记了什么？")
        self.assertTrue(result2.ok)
        prompt_text = all_text(self.llm.calls[-1])
        self.assertIn("当前会话待办快照", prompt_text)
        self.assertIn("出门带伞", prompt_text)
        self.assertEqual(data2["todos"]["counts"]["pending"], 1)


class ProtocolFailureTests(RuntimeTestCase):
    def test_protocol_error_is_corrected(self) -> None:
        session = self.make_session()
        self.llm.responses.extend(["我先想想，不输出 JSON", final("修正后的回答。")])
        result, data = self.app.run(session["id"], "测试格式纠正")
        self.assertTrue(result.ok)
        self.assertEqual(result.steps, 2)
        messages = data["session"]["messages"]
        self.assertTrue(any(message["kind"] == "invalid_output" for message in messages))
        self.assertTrue(any(message["kind"] == "format_correction" for message in messages))
        self.assertIn("format_correction", [m["kind"] for m in messages])
        self.assertIn("协议 JSON", all_text(self.llm.calls[1]))
        self.assertIn("protocol_error", [event["event"] for event in result.trace])

    def test_repeated_protocol_failures_stop(self) -> None:
        session = self.make_session()
        self.config.max_parse_failures = 2
        self.llm.responses.extend(["不是 JSON", "仍然不是 JSON"])
        result, data = self.app.run(session["id"], "一直坏格式")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "protocol_error")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(self.llm.calls), 2)
        self.assertEqual(data["session"]["messages"][-1]["kind"], "error")

    def test_max_steps_limits_tool_loop(self) -> None:
        self.config.max_steps = 2
        app = AgentApplication(self.config, llm=self.llm)
        session = app.create_session()["session"]
        self.llm.responses.extend(
            [
                call("calculator", {"expression": "1+1"}),
                call("calculator", {"expression": "2+2"}),
            ]
        )
        result, data = app.run(session["id"], "无限调用计算器")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "max_steps")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(result.tool_calls), 2)
        self.assertEqual(data["session"]["messages"][-1]["kind"], "error")
        self.assertIn("决策轮次上限", result.final)

    def test_llm_error_is_persisted_as_friendly_failure(self) -> None:
        session = self.make_session()
        self.llm.responses.append(LLMError("上游返回 HTTP 500", retryable=False))
        result, data = self.app.run(session["id"], "会失败的一轮")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "llm_error")
        self.assertIn("模型调用失败", result.final)
        self.assertEqual(data["session"]["messages"][-1]["kind"], "error")
        self.assertIn("llm_error", [event["event"] for event in result.trace])

    def test_unexpected_llm_exception_becomes_internal_error(self) -> None:
        session = self.make_session()
        self.llm.responses.append(RuntimeError("boom"))
        result, _ = self.app.run(session["id"], "触发未知错误")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "internal_error")
        self.assertIn("内部错误", result.final)

    def test_blank_and_overlong_input_are_rejected(self) -> None:
        session = self.make_session()
        with self.assertRaises(AgentError):
            self.app.run(session["id"], "   ")
        self.config.max_input_chars = 20
        with self.assertRaises(AgentError):
            self.app.run(session["id"], "x" * 30)
        self.assertEqual(self.llm.calls, [])

    def test_unknown_session_is_404_level_error(self) -> None:
        with self.assertRaises(SessionNotFound):
            self.app.run("s_does_not_exist", "hi")


class IsolationTests(RuntimeTestCase):
    def test_two_sessions_keep_separate_history_and_todos(self) -> None:
        a = self.make_session()["id"]
        b = self.make_session()["id"]
        self.llm.responses.extend(
            [
                call("todo", {"action": "add", "text": "A 的待办"}),
                final("A 已记录。"),
                call("todo", {"action": "add", "text": "B 的待办"}),
                final("B 已记录。"),
            ]
        )
        self.app.run(a, "A 窗口：记待办")
        self.app.run(b, "B 窗口：记待办")

        todos_a = self.app.session_todos(a)["items"]
        todos_b = self.app.session_todos(b)["items"]
        self.assertEqual([item["text"] for item in todos_a], ["A 的待办"])
        self.assertEqual([item["text"] for item in todos_b], ["B 的待办"])
        self.assertNotIn("B 的待办", all_text(self.llm.calls[1]))

    def test_conversation_reload_survives_new_application_instance(self) -> None:
        session = self.make_session()
        self.llm.responses.append(final("第一轮回答"))
        self.app.run(session["id"], "第一轮问题")

        new_llm = ScriptedLLM([final("第二轮回答")])
        app2 = AgentApplication(self.config, llm=new_llm)
        result, data = app2.run(session["id"], "第二轮问题")
        self.assertTrue(result.ok)
        self.assertEqual(data["session"]["turn_count"], 2)
        self.assertIn("第一轮问题", all_text(new_llm.calls[0]))

    def test_recall_memory_retrieves_fact_after_compression(self) -> None:
        small = make_config(
            self.tmp,
            context_token_budget=1200,
            context_recent_tokens=300,
            summary_max_chars=800,
        )
        responses = [final("已记住代号。")]
        responses.extend(final(f"第 {index} 条补充。") for index in range(2, 8))
        responses.extend([call("recall_memory", {"query": "蓝鲸-731"}), final("你的代号是蓝鲸-731。")])
        llm = ScriptedLLM(responses)
        app = AgentApplication(small, llm=llm)
        session = app.create_session()["session"]
        app.run(session["id"], "请记住：我的项目代号是蓝鲸-731。")
        for index in range(2, 8):
            result, _ = app.run(session["id"], f"第 {index} 轮补充。" + "历史信息。" * 8)
            self.assertTrue(result.ok)
        result, data = app.run(session["id"], "我之前说的项目代号是什么？")
        self.assertTrue(result.ok)
        self.assertEqual([item["name"] for item in result.tool_calls], ["recall_memory"])
        tool_prompt = all_text(llm.calls[-1])
        self.assertIn("蓝鲸-731", tool_prompt)
        self.assertIn("TOOL_RESULT", tool_prompt)
        saved = app.store.load(session["id"])
        self.assertGreater(saved.compressed_events, 0)
        self.assertEqual(data["session"]["messages"][-1]["content"], "你的代号是蓝鲸-731。")

    def test_compressed_context_still_allows_follow_up(self) -> None:
        small = make_config(
            self.tmp,
            context_token_budget=1200,
            context_recent_tokens=300,
            summary_max_chars=800,
        )
        llm = ScriptedLLM([final(f"回答 {index}") for index in range(1, 9)])
        app = AgentApplication(small, llm=llm)
        session = app.create_session()["session"]
        for index in range(1, 9):
            message = f"第{index}轮：请记住编号 {index}。" + "这是一些用于触发上下文压缩的历史细节。" * 4
            result, data = app.run(session["id"], message)
            self.assertTrue(result.ok)
        saved = app.store.load(session["id"])
        self.assertGreater(saved.compressed_events, 0)
        self.assertTrue(saved.summary)
        self.assertIn("第8轮", all_text(llm.calls[-1]))


class ObservabilityAndSecurityTests(RuntimeTestCase):
    def test_jsonl_execution_log_is_written(self) -> None:
        session = self.make_session()
        self.llm.responses.append(final("日志测试"))
        result, _ = self.app.run(session["id"], "写日志")
        log_path = self.config.data_dir / "logs" / "agent.jsonl"
        self.assertTrue(log_path.is_file())
        lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(lines), 5)
        self.assertTrue(any(line["trace_id"] == result.trace_id for line in lines))
        self.assertTrue(all("session_id" in line for line in lines))

    def test_api_key_never_appears_in_session_or_logs(self) -> None:
        self.config.api_key = "sk-very-secret-value-123"
        session = self.make_session()
        self.llm.responses.append(final("安全测试"))
        self.app.run(session["id"], "不要泄漏密钥")
        session_file = self.config.data_dir / "sessions" / f"{session['id']}.json"
        log_file = self.config.data_dir / "logs" / "agent.jsonl"
        combined = session_file.read_text(encoding="utf-8") + log_file.read_text(encoding="utf-8")
        self.assertNotIn("sk-very-secret-value-123", combined)

    def test_trace_does_not_contain_full_system_prompt(self) -> None:
        session = self.make_session()
        self.llm.responses.append(final("trace 测试"))
        result, _ = self.app.run(session["id"], "hello")
        trace_text = json.dumps(result.trace, ensure_ascii=False)
        self.assertNotIn("单 JSON 对象协议", trace_text)
        self.assertNotIn("Authorization", trace_text)


if __name__ == "__main__":
    unittest.main()
