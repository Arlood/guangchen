"""SessionStore 的隔离、原子写入、ID 校验与并发锁测试。"""

from __future__ import annotations

import json
import threading
import unittest

from agent.errors import InvalidSession, SessionNotFound
from agent.session import SessionStore, derive_title
from tests.support import cleanup, make_temp_dir


class SessionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()
        self.addCleanup(cleanup, self.tmp)
        self.store = SessionStore(self.tmp / "sessions-data")

    def test_create_load_and_list(self) -> None:
        first = self.store.create("窗口一")
        second = self.store.create("窗口二")
        loaded = self.store.load(first.id)
        self.assertEqual(loaded.title, "窗口一")
        self.assertEqual(loaded.id, first.id)
        self.assertEqual(len(self.store.list()), 2)

        loaded.add_message("user", "hello", kind="user")
        self.store.save(loaded)
        again = self.store.load(first.id)
        self.assertEqual(again.messages[0]["content"], "hello")
        self.assertEqual({item["id"] for item in self.store.list()}, {first.id, second.id})

    def test_delete_and_missing_session(self) -> None:
        session = self.store.create()
        self.store.delete(session.id)
        with self.assertRaises(SessionNotFound):
            self.store.load(session.id)
        with self.assertRaises(SessionNotFound):
            self.store.delete(session.id)

    def test_invalid_ids_are_rejected(self) -> None:
        for bad in ["../../etc/passwd", "a/b", "x", "", "a" * 65, "sess id"]:
            with self.subTest(bad=bad), self.assertRaises(InvalidSession):
                self.store.load(bad)

    def test_atomic_save_leaves_no_temporary_files(self) -> None:
        session = self.store.create()
        for index in range(5):
            session.add_message("user", f"m{index}", kind="user")
            self.store.save(session)
        leftovers = list(self.store.sessions_dir.glob(".*.tmp"))
        self.assertEqual(leftovers, [])
        raw = json.loads((self.store.sessions_dir / f"{session.id}.json").read_text(encoding="utf-8"))
        self.assertEqual(len(raw["messages"]), 5)

    def test_default_title_is_derived_from_first_message(self) -> None:
        session = self.store.create()
        session.set_title_if_default("帮我写一份本周工作总结，并列出三个风险点")
        self.assertTrue(session.title.startswith("帮我写一份"))
        self.assertLessEqual(len(session.title), 27)
        self.assertEqual(derive_title("a\n b   c"), "a b c")

    def test_per_session_lock_serialises_updates(self) -> None:
        session = self.store.create()
        session.turn_count = 0
        self.store.save(session)

        def append_one(index: int) -> None:
            with self.store.lock(session.id):
                loaded = self.store.load(session.id)
                loaded.add_message("user", f"thread-{index}", kind="user")
                self.store.save(loaded)

        threads = [threading.Thread(target=append_one, args=(index,)) for index in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        final = self.store.load(session.id)
        self.assertEqual(len(final.messages), 12)
        self.assertEqual(len({message["content"] for message in final.messages}), 12)

    def test_two_sessions_have_fully_separate_transcripts(self) -> None:
        a = self.store.create("A")
        b = self.store.create("B")
        a.add_message("user", "A-only", kind="user")
        b.add_message("user", "B-only", kind="user")
        self.store.save(a)
        self.store.save(b)
        self.assertEqual([m["content"] for m in self.store.load(a.id).messages], ["A-only"])
        self.assertEqual([m["content"] for m in self.store.load(b.id).messages], ["B-only"])

    def test_public_dict_memory_stats(self) -> None:
        session = self.store.create()
        session.summary = "较早摘要"
        session.compressed_events = 2
        session.add_message("user", "hi", kind="user")
        data = session.public_dict()
        self.assertEqual(data["memory"]["compressed_events"], 1)  # clamped to messages
        self.assertTrue(data["memory"]["has_summary"])


if __name__ == "__main__":
    unittest.main()
