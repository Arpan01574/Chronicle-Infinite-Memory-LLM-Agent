"""Boundaries, atomic coverage and revocation for rolling conversation memory."""

import json
import threading
from dataclasses import replace
from unittest.mock import Mock, patch

from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.core.identity import local_session
from src.storage.store import Store
from src.tests.support import Sandbox


class Pressure(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.cfg = Settings(
            context=4096, warning_percent=50, flush_percent=75, target_percent=33
        )
        self.session = local_session(self.cfg, "dialogue")
        self.store = Store(self.session)
        self.calls = []
        self.summary_calls = []

    def seed(self, start, count, size=190):
        for i in range(start, start + count):
            self.store.save(
                "t" + str(i),
                f"Question-{i} " + ("a" * size),
                f"Reply-{i} " + ("b" * size),
                [{"tool": "get_current_datetime", "completed": True}],
            )

    def scripted(self, messages):
        self.calls.append(messages)
        if "Summarize the oldest" in messages[0]["content"]:
            self.summary_calls.append(messages)
            return "Outline " + str(len(self.summary_calls))
        return "Finished."

    def snapshot(self):
        with self.store.transaction(read_only=True) as db:
            row = db.execute("SELECT * FROM rolling WHERE thread='dialogue'").fetchone()
            groups = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM summary_groups WHERE thread='dialogue' ORDER BY first_seq"
                )
            ]
        return dict(row) if row else None, groups

    def test_two_cycles_restart_and_complete_groups(self):
        self.seed(0, 5)
        agent = MemoryAgent(self.session, self.scripted)
        with patch("src.memory.pressure.now", return_value="2025-01-02T00:00:00+00:00"):
            first = agent.chat("Continue", "first")
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["usage"]["maintenance_calls"], 1)
        self.assertEqual(first["usage"]["model_calls"], 2)
        self.assertGreater(first["diagnostics"]["requests"][-1]["parts"]["schemas"], 0)
        state, groups = self.snapshot()
        self.assertEqual(state["body"], "Outline 1")
        self.assertEqual(state["updated"], "2025-01-02T00:00:00+00:00")
        self.assertEqual(state["revision"], 1)
        self.assertIn("Outline 1", str(self.calls[-1]))
        self.assertIn("Reply-4", str(self.calls[-1]))
        self.assertNotIn("Question-0", str(self.calls[-1]))
        self.assertTrue(agent.chat("Continue", "first")["cached"])
        self.seed(5, 4)
        agent = MemoryAgent(local_session(self.cfg, "dialogue"), self.scripted)
        second = agent.chat("Next", "second")
        self.assertEqual(second["status"], "ok")
        self.assertEqual(len(self.summary_calls), 2)
        self.assertIn("Outline 1", str(self.summary_calls[1]))
        self.assertIn("Outline 2", str(self.calls[-1]))
        self.assertNotIn("Outline 1", str(self.calls[-1]))
        current, covered = self.snapshot()
        self.assertEqual(current["revision"], 2)
        self.assertEqual(covered[: len(groups)], groups)
        self.assertEqual(current["total"], len(covered))
        self.assertEqual(current["first_seq"], covered[0]["first_seq"])
        self.assertEqual(current["through_seq"], covered[-1]["through_seq"])
        events = self.store.events()
        self.assertEqual(
            [e["kind"] for e in events if e["kind"] in ("memory_warning", "flush")],
            ["memory_warning", "flush"] * 2,
        )
        for item in covered:
            seq = [
                e["seq"]
                for e in events
                if e["mid"] == item["mid"]
                and e["kind"] in ("user", "call", "result", "assistant")
            ]
            self.assertEqual(
                (item["first_seq"], item["through_seq"]), (min(seq), max(seq))
            )
            if item["mid"].startswith("t"):
                number = item["mid"][1:]
                for prefix in ("Question-", "Reply-"):
                    self.assertEqual(
                        str(self.summary_calls).count(prefix + number + " "), 1
                    )
        self.assertEqual(
            [item["mid"] for item in covered],
            [
                e["mid"]
                for e in events
                if e["kind"] == "user" and e["seq"] <= current["through_seq"]
            ],
        )
        self.assertTrue(self.store.saved("t0"))
        from src.memory.recall import page

        self.assertTrue(
            page(self.store, agent.library(), "recall_search", "Question-0")["items"]
        )

    def test_backlog_keeps_newest_and_only_links_summarized_prefix(self):
        self.seed(0, 28)
        with self.store.transaction() as db:
            db.execute("INSERT INTO dependencies VALUES('dialogue','t9','unseen')")
        agent = MemoryAgent(self.session, self.scripted)
        self.assertEqual(agent.chat("Catch up", "current")["status"], "ok")
        self.assertIn("Question-27 ", str(self.calls[-1]))
        self.assertNotIn("Question-9 ", str(self.calls))
        state, groups = self.snapshot()
        self.assertEqual(
            [r["mid"] for r in groups], ["t" + str(i) for i in range(len(groups))]
        )
        self.assertEqual(state["total"], len(groups))
        with self.store.transaction(read_only=True) as db:
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM dependencies WHERE mid='current' AND version='unseen'"
                ).fetchone()
            )
        status = agent.chat("/status")["answer"]
        self.assertIn("Rolling summary", status)
        self.assertIn(str(len(groups)) + " exchanges covered", status)

    def test_warning_deduplicated_and_grant(self):
        self.seed(0, 3, 165)
        edit = json.dumps(
            {"tool": "working_append", "args": {"field": "notes", "value": "pear"}}
        )
        model = Mock(side_effect=[edit, "Recorded.", "Ready."])
        agent = MemoryAgent(self.session, model, allow_memory_writes=True)
        self.assertEqual(agent.chat("Note pear")["status"], "ok")
        self.assertEqual(self.store.profile()["notes"], ["pear"])
        self.assertIn("Memory pressure", str(model.call_args_list[0]))
        self.assertEqual(agent.chat("Again")["status"], "ok")
        self.assertEqual(
            sum(r["kind"] == "memory_warning" for r in self.store.events()), 1
        )
        self.assertFalse(self.snapshot()[0])

    def test_failures_preserve_ranges(self):
        self.seed(0, 5)
        for failure in (
            "",
            json.dumps({"tool": "yield_control", "args": {}}),
            "x" * 2000,
            TimeoutError(),
        ):
            with self.subTest(error=type(failure).__name__):
                agent = MemoryAgent(self.session, Mock(side_effect=[failure]))
                self.assertNotEqual(agent.chat("Continue")["status"], "ok")
                self.assertEqual(self.snapshot(), (None, []))
        agent = MemoryAgent(self.session, self.scripted)
        with patch.object(
            agent.store, "save", side_effect=OSError("crash before commit")
        ):
            self.assertEqual(agent.chat("Continue")["status"], "storage")
        self.assertEqual(self.snapshot(), (None, []))
        self.assertEqual(agent.chat("Continue", budget=0)["status"], "limit")
        self.assertTrue(self.store.saved("t0"))
        self.assertEqual(agent.chat("Continue")["status"], "ok")
        self.assertEqual(
            sum(r["kind"] == "memory_warning" for r in self.store.events()), 1
        )

    def test_stop_and_revision_barrier(self):
        self.seed(0, 5)
        stop = threading.Event()

        def cancel(messages):
            stop.set()
            return "Private fact"

        self.assertEqual(
            MemoryAgent(self.session, cancel).chat("Continue", stop=stop)["status"],
            "cancelled",
        )
        self.assertEqual(self.snapshot(), (None, []))

        def forget(messages):
            self.store.change("name", None, "forget")
            return "Private fact"

        self.assertEqual(
            MemoryAgent(self.session, forget).chat("Continue")["status"], "expired"
        )
        self.assertEqual(self.snapshot(), (None, []))
        self.assertEqual(
            MemoryAgent(self.session, self.scripted).chat("New subject")["status"], "ok"
        )
        self.assertNotIn("Question-0", str(self.calls))
        self.assertNotIn("Private fact", str(self.calls))

    def test_correction_and_oversized_group(self):
        self.store.change("persona", "First persona")
        self.seed(0, 5)
        agent = MemoryAgent(self.session, self.scripted)
        self.assertEqual(agent.chat("Continue")["status"], "ok")
        self.store.change("persona", ("First persona", "Current persona"), "correct")
        self.assertEqual(self.snapshot(), (None, []))
        self.calls.clear()
        self.assertEqual(agent.chat("Review")["status"], "ok")
        self.assertNotIn("First persona", str(self.calls))
        self.assertNotIn("Outline 1", str(self.calls))
        self.assertNotIn("Question-0", str(self.calls))
        self.store.clear()
        self.seed(20, 1, 5000)
        self.calls.clear()
        for _ in range(2):
            self.assertEqual(agent.chat("Continue")["status"], "size")
        self.assertFalse(self.calls)
        self.assertTrue(self.store.saved("t20"))
        self.assertEqual(self.snapshot(), (None, []))
        with self.assertRaises(ValueError):
            replace(self.cfg, flush_percent=20)

    def test_recent_turns_beyond_twelve_and_failed_second_cycle(self):
        self.seed(0, 14, 2)
        agent = MemoryAgent(self.session, self.scripted)
        answer = agent.chat("Keep recent evidence")
        self.assertEqual(answer["status"], "ok")
        self.assertIn("Question-0", str(self.calls[-1]))
        self.assertEqual(answer["diagnostics"]["requests"][-1]["active"], 14)
        self.seed(14, 4)
        self.assertEqual(agent.chat("First flush")["status"], "ok")
        before = self.snapshot()
        self.assertTrue(before[0])
        self.seed(18, 3)
        agent.model = Mock(side_effect=["Next outline", TimeoutError()])
        self.assertEqual(agent.chat("Retry later")["status"], "timeout")
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(self.store.saved("t20"))

    def test_revoke_removes_outline_vector_and_derivatives(self):
        from src.memory import recall
        from src.retrieval import vectors
        from src.retrieval.documents import Documents
        from src.core.service import exclusive
        from src.tests.test_vectors import embed

        self.enterContext(exclusive(self.root))
        self.enterContext(patch("src.retrieval.documents.encoder", return_value=embed))
        index = self.enterContext(vectors.owned(self.store))
        library = Documents(self.session, embed)
        self.store.save("source", "Remember blue hazel", "Saved")
        with self.store.transaction() as db:
            key = recall.insert(db, self.session, "source", "blue hazel")
            version = db.execute(
                "SELECT version FROM archive_notes WHERE id=?", (key,)
            ).fetchone()[0]
        self.assertTrue(library.search("blue", notes=True))
        self.seed(0, 5)
        agent = MemoryAgent(
            self.session, Mock(side_effect=["blue hazel", "Answer"]), library
        )
        self.assertEqual(agent.chat("Summarize our history", "derived")["status"], "ok")
        self.assertIn("blue hazel", self.snapshot()[0]["body"])
        with self.store.transaction(read_only=True) as db:
            self.assertTrue(
                db.execute(
                    "SELECT 1 FROM dependencies WHERE thread=? AND mid='derived' AND version=?",
                    (self.session.thread, version),
                ).fetchone()
            )
        self.assertEqual(agent.chat("/forget-archive CONFIRM " + key)["status"], "ok")
        self.assertEqual(self.snapshot(), (None, []))
        self.assertFalse(library.search("blue", notes=True))
        self.assertEqual(index.collection.count(), 0)
        self.assertFalse(self.store.saved("derived"))
        agent.model = self.scripted
        self.assertEqual(agent.chat("Anything left?")["status"], "ok")
        self.assertNotIn("blue hazel", str(self.calls))

    def test_schema_eleven_upgrade_snapshot(self):
        from src.storage import upgrades
        from src.storage.recovery import check

        root = self.root / "schema11"
        root.mkdir()
        (root / "owner.json").write_text('{"owner":"sam"}')
        session = local_session(replace(self.cfg, root=root), "old")
        with patch.multiple(upgrades, VERSION=11, STEPS=upgrades.STEPS[:11]):
            Store(session).save("old-turn", "Earlier question", "Earlier answer")
        agent = MemoryAgent(session, self.scripted)
        self.assertEqual(agent.chat("Continue")["status"], "ok")
        self.assertIn("Earlier question", str(self.calls[-1]))
        self.assertEqual(
            check(next((root / "backups").iterdir()), "sam")["version"], 11
        )

    def test_correction_during_maintenance(self):
        self.store.change("persona", "old persona")
        self.seed(0, 5)

        def correct(messages):
            self.store.change("persona", ("old persona", "new persona"), "correct")
            return "Outdated outline"

        agent = MemoryAgent(self.session, correct)
        self.assertEqual(agent.chat("First")["status"], "expired")
        self.assertEqual(self.snapshot(), (None, []))
        agent.model = self.scripted
        self.assertEqual(agent.chat("Second")["status"], "ok")
        self.assertNotIn("old persona", str(self.calls))
        self.assertNotIn("Outdated outline", str(self.calls))
        self.assertIn("new persona", str(self.calls))
