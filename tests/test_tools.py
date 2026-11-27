"""工具契约测试：安全、Schema、隔离、持久化和 mock 行为。"""

from __future__ import annotations

import unittest

from agent.tools import ToolContext, build_registry
from agent.tools.calculator import CalculatorError, evaluate
from agent.tools.weather import mock_weather
from agent.session import Session
from tests.support import KNOWLEDGE_DIR, cleanup, make_temp_dir


class CalculatorTests(unittest.TestCase):
    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(evaluate("2 + 3 * 4"), 14)
        self.assertEqual(evaluate("(2 + 3) * 4"), 20)
        self.assertEqual(evaluate("20 / 5 + 3"), 7)

    def test_power_is_right_associative(self) -> None:
        self.assertEqual(evaluate("2 ** 3 ** 2"), 512)
        self.assertEqual(evaluate("-2 ** 2"), -4)
        self.assertEqual(evaluate("2 ** -2"), 0.25)

    def test_functions_and_constants(self) -> None:
        self.assertAlmostEqual(evaluate("sqrt(2)"), 1.414213562373, places=9)
        self.assertEqual(evaluate("max(3, 7, 2)"), 7)
        self.assertEqual(evaluate("round(1.6)"), 2)
        self.assertAlmostEqual(evaluate("sin(pi / 2)"), 1.0, places=9)

    def test_rejects_code_injection(self) -> None:
        with self.assertRaises(CalculatorError):
            evaluate("__import__('os').system('whoami')")
        with self.assertRaises(CalculatorError):
            evaluate("open('/etc/passwd')")

    def test_rejects_bad_expressions(self) -> None:
        for expression in [
            "",
            "1 / 0",
            "1 +",
            "((1+2)",
            "1e999 * 1e999",
            "2 ** 999",
            "(-1) ** 0.5",
        ]:
            with self.subTest(expression=expression), self.assertRaises(CalculatorError):
                evaluate(expression)


class BuiltinToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()
        self.addCleanup(cleanup, self.tmp)
        self.registry, self.todo_store = build_registry(self.tmp, KNOWLEDGE_DIR)
        self.ctx = ToolContext(
            session_id="s_tool_test_01",
            data_dir=self.tmp,
            knowledge_dir=KNOWLEDGE_DIR,
        )

    def test_registry_exposes_all_schemas(self) -> None:
        schemas = self.registry.schemas()
        names = {schema["name"] for schema in schemas}
        self.assertEqual(
            names,
            {"calculator", "search", "read_docs", "todo", "weather", "recall_memory"},
        )
        for schema in schemas:
            self.assertTrue(schema["description"])
            self.assertEqual(schema["parameters"]["type"], "object")
            self.assertIn("properties", schema["parameters"])

    def test_calculator_through_registry(self) -> None:
        outcome = self.registry.execute(
            "calculator", {"expression": "(128 + 72) / 4"}, self.ctx
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.content["result"], 50)

    def test_schema_validation_returns_actionable_error(self) -> None:
        missing = self.registry.execute("calculator", {}, self.ctx)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error_code, "tool_validation_error")
        self.assertIn("expression", missing.error)

        wrong_type = self.registry.execute(
            "calculator", {"expression": 123}, self.ctx
        )
        self.assertFalse(wrong_type.ok)
        self.assertIn("类型错误", wrong_type.error)

        extra = self.registry.execute(
            "calculator", {"expression": "1+1", "evil": True}, self.ctx
        )
        self.assertFalse(extra.ok)
        self.assertIn("未知字段", extra.error)

    def test_unknown_tool_does_not_raise(self) -> None:
        outcome = self.registry.execute("does_not_exist", {}, self.ctx)
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error_code, "tool_not_found")

    def test_search_local_knowledge(self) -> None:
        outcome = self.registry.execute("search", {"query": "上下文 记忆", "top_k": 3}, self.ctx)
        self.assertTrue(outcome.ok)
        self.assertGreaterEqual(len(outcome.content["results"]), 1)
        self.assertIn("context-memory.md", {item["path"] for item in outcome.content["results"]})

    def test_read_docs_and_path_traversal(self) -> None:
        outcome = self.registry.execute(
            "read_docs", {"path": "context-memory.md", "max_chars": 500}, self.ctx
        )
        self.assertTrue(outcome.ok)
        self.assertIn("上下文", outcome.content["content"])
        self.assertTrue(outcome.content["truncated"])

        bad = self.registry.execute("read_docs", {"path": "../README.md"}, self.ctx)
        self.assertFalse(bad.ok)
        self.assertIn("拒绝", bad.error)

    def test_weather_is_deterministic_and_labelled_mock(self) -> None:
        first = mock_weather("北京", "2026-08-01")
        second = mock_weather("北京", "2026-08-01")
        self.assertEqual(first, second)
        self.assertTrue(first["is_mock"])
        self.assertEqual(first["source"], "mock-weather")

        outcome = self.registry.execute("weather", {"city": "北京"}, self.ctx)
        self.assertTrue(outcome.ok)
        self.assertTrue(outcome.content["is_mock"])

    def test_todo_crud_and_session_isolation(self) -> None:
        add = self.registry.execute(
            "todo", {"action": "add", "text": "周五交周报"}, self.ctx
        )
        self.assertTrue(add.ok)
        self.assertEqual(add.content["counts"]["pending"], 1)
        item_id = add.content["items"][0]["id"]

        complete = self.registry.execute(
            "todo", {"action": "complete", "id": item_id}, self.ctx
        )
        self.assertTrue(complete.ok)
        self.assertEqual(complete.content["counts"]["done"], 1)

        other_ctx = ToolContext("s_tool_test_02", self.tmp, KNOWLEDGE_DIR)
        other = self.registry.execute("todo", {"action": "list"}, other_ctx)
        self.assertEqual(other.content["items"], [])

        self.registry.execute("todo", {"action": "add", "text": "买牛奶"}, self.ctx)
        pending_view = self.registry.execute(
            "todo", {"action": "list", "status": "pending"}, self.ctx
        )
        self.assertTrue(pending_view.ok)
        self.assertEqual([item["text"] for item in pending_view.content["items"]], ["买牛奶"])
        self.assertEqual(pending_view.content["counts"]["total"], 2)
        # A filtered read must never persist the filtered view and delete the
        # completed item.
        all_items = self.registry.execute("todo", {"action": "list"}, self.ctx)
        self.assertEqual(all_items.content["counts"]["total"], 2)

        deleted = self.registry.execute(
            "todo", {"action": "delete", "id": item_id}, self.ctx
        )
        self.assertTrue(deleted.ok)
        self.assertEqual([item["text"] for item in deleted.content["items"]], ["买牛奶"])

    def test_todo_requires_text_for_add(self) -> None:
        outcome = self.registry.execute("todo", {"action": "add"}, self.ctx)
        self.assertFalse(outcome.ok)
        self.assertIn("text", outcome.error)

    def test_recall_memory_uses_only_current_session(self) -> None:
        session = Session.create("memory")
        session.turn_count = 1
        session.add_message("user", "我的工号是 GX-42，喜欢美式咖啡。", kind="user")
        session.add_message("assistant", "记住了。", thought="记录事实。", kind="final")
        ctx = ToolContext(session.id, self.tmp, KNOWLEDGE_DIR, session=session)
        outcome = self.registry.execute(
            "recall_memory", {"query": "GX-42", "limit": 5}, ctx
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.content["total_matches"], 1)
        self.assertIn("GX-42", outcome.content["results"][0]["snippet"])


if __name__ == "__main__":
    unittest.main()
