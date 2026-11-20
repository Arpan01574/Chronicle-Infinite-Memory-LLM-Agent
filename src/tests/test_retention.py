from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import local_session
from src.files.pdf import save_cli
from src.storage.store import Store
from src.storage import display, retention


class Retention(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Settings(root=self.root)
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.s = local_session(self.cfg, "thread")
        self.docs = Documents(self.s, lambda batch: np.ones((len(batch), 384)))
        from src.retrieval.vectors import owned

        self.enterContext(owned(self.docs.store))
        self.agent = MemoryAgent(self.s, lambda messages: "synthetic detail", self.docs)
        base = self.cfg.ui_root / ".files" / "example"
        base.mkdir(parents=True)
        self.first = base / "first.txt"
        self.second = base / "second.txt"
        for path in (self.first, self.second):
            path.write_text("synthetic " + path.name)
            self.assertEqual(self.docs.add(path, path.name)["status"], "indexed")
            with self.docs.store.transaction() as db:
                retention.register(db, self.cfg, "thread", path, path.read_bytes())
        versions = {row["name"]: row["version"] for row in self.docs.inventory()}
        self.prompt = "Summarize these attached documents individually."
        from src.retrieval.evidence import Selection

        out = self.agent.chat(
            self.prompt,
            "ask",
            selected=Selection({"first.txt": versions["first.txt"]}, summary=True),
        )
        self.assertEqual(out["status"], "ok")
        with self.agent.store.transaction() as db:
            display.record(db, "thread", "ask", self.prompt, out, [])
            self.items = {
                path.stem: display.original(
                    db, "thread", path.stem, versions[path.name]
                )
                for path in (self.first, self.second)
            }
            self.items["excerpt"] = display.original(
                db, "thread", out["reply_id"], versions["first.txt"]
            )
        self.pdf = self.agent.chat("/pdf last", "print")["pdf"]
        self.path = save_cli(self.s, self.pdf)

    def stored(self, name):
        with self.agent.store.transaction(read_only=True) as db:
            return db.execute(
                "SELECT content FROM elements WHERE thread=? AND id=?",
                ("thread", self.items[name]),
            ).fetchone()

    def steps(self):
        with self.agent.store.transaction(read_only=True) as db:
            return display.snapshot(db, "thread")["steps"]

    def test_remove_then_purge(self):
        self.assertIn("CONFIRM", self.agent.chat("/purge first.txt")["answer"])
        self.agent.chat("/remove CONFIRM first.txt")
        self.assertTrue(self.first.exists())
        self.assertTrue(self.stored("first"))
        self.assertFalse(self.agent.store.tail())
        self.assertFalse(self.docs.preview(["first.txt"]))
        self.assertTrue(self.steps()[0]["metadata"]["historical"])
        result = self.agent.chat("/purge CONFIRM first.txt", "purge")
        self.assertIn("0 files pending", result["answer"])
        self.assertFalse(self.path.exists())
        self.assertFalse(self.first.exists())
        self.assertTrue(self.second.exists())
        self.assertEqual([row["name"] for row in self.docs.rows()], ["second.txt"])
        self.assertFalse(self.stored("first"))
        self.assertFalse(self.stored("excerpt"))
        self.assertTrue(self.stored("second"))
        self.assertFalse(self.steps())
        self.assertEqual(self.agent.chat("/pdf last", "print")["status"], "expired")
        self.assertNotEqual(
            self.agent.chat(self.prompt, "ask", selected=["first.txt"])["status"], "ok"
        )
        with self.agent.store.transaction() as db:
            for table in ("turns", "artifacts"):
                self.assertEqual(
                    db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
                )
            self.assertEqual(
                [tuple(row) for row in db.execute("SELECT * FROM dependencies")],
                [("thread", "second", self.docs.inventory()[0]["version"])],
            )
        other = MemoryAgent(
            self.s,
            lambda messages: (
                "omitted" if "synthetic detail" not in str(messages) else "retained"
            ),
        )
        other.store.settings(retrieval=False)
        self.assertEqual(other.chat("hello")["answer"], "omitted")

    def test_delete_retry(self):
        sibling = replace(self.s, thread="other")
        sibling_pdf = MemoryAgent(sibling).chat("/pdf other")["pdf"]
        keep = save_cli(sibling, sibling_pdf)
        with patch("src.storage.retention.remove", side_effect=PermissionError):
            pending = self.agent.store.delete_thread()
            self.assertEqual(pending, 3)
            self.assertTrue(self.path.exists())
            self.assertIsNone(self.stored("first"))
            with self.agent.store.transaction() as db:
                self.assertEqual(retention.pending(db), 3)
        Store(sibling)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.first.exists())
        self.assertFalse(self.second.exists())
        self.assertTrue(keep.exists())
        self.assertEqual(retention.cleanup(self.agent.store), 0)
        self.assertEqual(self.agent.chat("again", "ask")["status"], "expired")

    def test_refuse_changed_copy(self):
        self.path.write_bytes(b"operator replacement")
        self.assertEqual(self.agent.store.delete_thread(), 1)
        self.assertEqual(self.path.read_bytes(), b"operator replacement")
        self.assertEqual(retention.cleanup(self.agent.store), 1)

    def test_owner_isolation(self):
        root = self.root / "second-owner"
        root.mkdir()
        (root / "owner.json").write_text('{"owner":"other"}')
        session = local_session(Settings(root=root), "thread")
        pdf = MemoryAgent(session).chat("/pdf sample")["pdf"]
        path = save_cli(session, pdf)
        self.assertEqual(self.agent.store.delete_thread(), 0)
        self.assertTrue(path.is_file())
        self.assertTrue(Store(session).tail())
