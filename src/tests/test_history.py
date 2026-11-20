"""Exercise persisted turns through the same display and storage code as the API."""

from pathlib import Path
import tempfile
import unittest

from src.core.config import Settings
from src.core.identity import authenticate, credentials, initialize, local_session
from src.storage import display, events, operations
from src.storage.store import Store


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_login_and_owner_isolation(self):
        for user in ("alex", "blair"):
            cfg = Settings(root=self.root / user)
            pw = "synthetic-private-" + user
            initialize(cfg, user, pw)
            self.assertTrue(authenticate(cfg, user, pw))
            self.assertFalse(authenticate(cfg, user, "wrong"))
            self.assertFalse(authenticate(cfg, "stranger", pw))
            self.assertNotIn(pw, str(credentials(cfg)))
            with self.assertRaises(FileExistsError):
                initialize(cfg, user, pw)
            store = Store(local_session(cfg, "same-id"))
            self.assertIsNone(store.saved("same"))
            store.save("same", "question", user)
            self.assertEqual(
                Store(local_session(cfg, "same-id")).saved("same")["answer"], user
            )

    def test_local_ids_and_revocation(self):
        cfg = Settings(root=self.root)
        initialize(cfg, "owner", "example-only-password")
        replies = {}
        for key in ("one", "two"):
            store = Store(local_session(cfg, key))
            store.save(
                "same",
                "q",
                key,
                [dict(tool="get_current_datetime", completed=True)],
                ["v1"],
            )
            result = dict(answer=key)
            with store.transaction() as db:
                display.record(db, key, "same", "q", result, [])
                replies[key] = result["reply_id"]
                display.feedback(db, key, replies[key], {"value": 1})
            log = store.events()
            self.assertEqual(
                [r["kind"] for r in log], ["user", "call", "result", "assistant"]
            )
            self.assertEqual(len(set(r["eid"] for r in log)), 4)
            self.assertEqual(log, Store(local_session(cfg, key)).events())
            self.assertIn("v1", log[0]["detail"])

        with store.transaction() as db:
            with self.assertRaises(operations.Expired):
                display.feedback(db, "two", replies["one"], {"value": 1})
            events.delete_pair(db, "one", replies["one"])
            self.assertEqual(display.snapshot(db, "one")["steps"], [])
            steps = display.snapshot(db, "two")["steps"]
            self.assertEqual(steps[1]["feedback"]["threadId"], "two")
        first = Store(local_session(cfg, "one"))
        self.assertFalse(first.events())
        self.assertFalse(first.tail())
        self.assertEqual(store.saved("same")["answer"], "two")
        with store.transaction() as db:
            events.delete_pair(db, "two", "same")
        self.assertFalse(store.tail())
        self.assertTrue(all(r["revoked"] for r in store.events(True)))
        with self.assertRaises(operations.Expired), store.transaction() as db:
            display.record(db, "two", "same", "q", {"answer": "late"}, [])

    def test_saved_original_and_feedback(self):
        import numpy as np
        from src.retrieval.documents import Documents
        from src.retrieval.vectors import owned

        cfg = Settings(root=self.root)
        initialize(cfg, "sam", "example-only-password")
        session = local_session(cfg, "demo")
        docs = Documents(session, lambda batch: np.ones((len(batch), 384)))
        self.enterContext(owned(docs.store))
        path = self.root / "notice.txt"
        path.write_bytes(b"Notice for testing")
        self.assertEqual(docs.add(path, path.name)["status"], "indexed")
        version = docs.inventory()[0]["version"]
        docs.store.save("s", "question", "turn")
        with docs.store.transaction() as db:
            display.record(db, "demo", "s", "question", {"answer": "turn"}, [])
            display.feedback(db, "demo", "s", {"value": 1})
            file_id = display.original(db, "demo", "s", version)
        reopened = Store(local_session(cfg, "demo"))
        with reopened.transaction() as db:
            snapshot = display.snapshot(db, "demo")
            self.assertEqual(snapshot["steps"][0]["feedback"]["value"], 1)
            self.assertEqual(snapshot["files"][0]["id"], file_id)
            self.assertEqual(
                db.execute(
                    "SELECT content FROM elements WHERE thread=? AND id=?",
                    ("demo", file_id),
                ).fetchone()[0],
                path.read_bytes(),
            )
            with self.assertRaises(operations.Expired):
                display.original(db, "elsewhere", "s", version)
        reopened.delete_thread()
        with reopened.transaction() as db:
            self.assertEqual(display.snapshot(db, "demo"), {"steps": [], "files": []})
