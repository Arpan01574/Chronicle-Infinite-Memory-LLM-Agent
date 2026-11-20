import json
from dataclasses import replace
from unittest.mock import Mock
import numpy as np
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.core.identity import local_session
from src.retrieval.documents import Documents
from src.storage.operations import Expired
from src.memory.recall import page
from src.tests.support import Sandbox


def tool(name, **args):
    return json.dumps(dict(tool=name, args=args))


class Recall(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.session = local_session(Settings(), "thread")
        self.docs = Documents(self.session, lambda batch: np.ones((len(batch), 384)))
        self.store = self.docs.store
        from src.retrieval.vectors import owned
        from unittest.mock import patch

        self.enterContext(
            patch("src.retrieval.documents.encoder", return_value=self.docs.embed)
        )
        self.enterContext(owned(self.store))
        self.store.settings()

    def page(self, query, **filters):
        return page(self.store, self.docs, "recall_search", query, **filters)

    def test_pagination(self):
        for i in range(5):
            self.store.save(str(i), "same", "answer")
        first = self.page("same", limit="2")
        second = self.page("same", limit="2", cursor=first["cursor"])
        third = self.page("same", limit="2", cursor=second["cursor"])
        rows = first["items"] + second["items"] + third["items"]
        self.assertEqual([r["seq"] for r in rows], [1, 3, 5, 7, 9])
        self.assertEqual(len(set(r["id"] for r in rows)), 5)
        self.assertTrue(third["end"])
        self.assertEqual(self.page("same", after="1", before="4")["items"], [rows[1]])
        self.assertEqual(self.page("same", until=rows[0]["created"])["items"], [])
        self.assertEqual(self.page("id:" + rows[4]["id"])["items"], [rows[4]])
        self.assertTrue(self.page("absent")["end"])
        with self.assertRaises(Expired):
            self.page("changed", limit="2", cursor=first["cursor"])
        other = Documents(replace(self.session, thread="sibling"))
        other.store.settings()
        with self.assertRaises(PermissionError):
            page(self.store, other, "recall_search", "*")
        with self.assertRaises(Expired):
            page(
                other.store,
                other,
                "recall_search",
                "same",
                limit="2",
                cursor=first["cursor"],
            )
        self.store.clear()
        with self.assertRaises(Expired):
            self.page("same", limit="2", cursor=first["cursor"])
        self.assertEqual(self.page("*")["total"], 0)

    def test_no_cross_owner_page(self):
        self.store.save("one", "visible", "done")
        cursor = self.page("*", limit="1")["cursor"]
        root = self.root / "other"
        root.mkdir()
        (root / "owner.json").write_text('{"owner":"second"}')
        separate = Documents(local_session(Settings(root=root), "thread"))
        separate.store.save("one", "foreign", "done")
        with self.assertRaises(Expired):
            page(
                separate.store, separate, "recall_search", "*", limit="1", cursor=cursor
            )
        self.assertNotIn("foreign", str(self.page("*")))
        self.store.delete_thread()
        with self.assertRaises(Expired):
            self.page("*")

    def test_delayed(self):
        self.store.save("old", "Registry note one", "ordinary")
        self.store.save("target", "Registry note cobalt-912", "filed")
        for i in range(16):
            self.store.save(str(i), "other", "ok")
        first = self.page("Registry", limit="1")
        seen = []

        def model(messages):
            seen.append(str(messages))
            if len(seen) == 1:
                return tool("recall_search", query="Registry", limit="1")
            if len(seen) == 2:
                return tool(
                    "recall_search", query="Registry", limit="1", cursor=first["cursor"]
                )
            return "cobalt-912"

        # Isolate paging from recursive summaries in this recent-only control.
        agent = MemoryAgent(
            local_session(self.session.cfg, "thread"), model, rolling=False
        )
        result = agent.chat("Which Registry code?")
        self.assertEqual(result["answer"], "cobalt-912")
        self.assertEqual(["cobalt-912" in x for x in seen], [False, False, True])
        self.assertEqual(result["diagnostics"]["requests"][-1]["recalled"], 1)
        self.assertEqual(len(result["recalled"]), 1)
        agent.store.clear()
        self.assertFalse(self.page("cobalt-912")["items"])

    def test_linked_archive_records_after_context_clear(self):
        notes = ["Key east points to west", "Key west holds sapphire"]
        writer = MemoryAgent(
            self.session, self.model, self.docs, allow_archive_writes=True
        )
        ids = []
        for note in notes:
            self.model.side_effect = [tool("archive_insert", text=note), "saved"]
            ids.append(writer.chat("Store " + note)["archive_id"])
        self.store.clear()

        def follow(messages):
            self.assertIn("archive_search", messages[0]["content"])
            prompt = str(messages)
            if notes[1] in prompt:
                return "sapphire"
            key = "west" if notes[0] in prompt else "east"
            return tool("archive_search", query="Key " + key)

        agent = MemoryAgent(self.session, follow, self.docs)
        out = agent.chat("Follow the archived keys from east")
        self.assertEqual(out["answer"], "sapphire")
        self.assertEqual([a["ids"] for a in out["actions"]], [[i] for i in ids])
        self.assertEqual(out["usage"]["pages"], 2)

    def test_archive(self):
        note = "violet beacon"
        insert = tool("archive_insert", text=note)
        agent = MemoryAgent(self.session, Mock(return_value=insert))
        self.assertEqual(agent.chat("Save " + note)["status"], "denied")
        self.assertEqual(
            page(self.store, self.docs, "archive_search", "*")["items"], []
        )
        agent = MemoryAgent(
            self.session,
            Mock(side_effect=[insert, "saved"]),
            self.docs,
            allow_archive_writes=True,
        )
        result = agent.chat("Save " + note, "put")
        self.assertEqual(result["status"], "ok")
        agent.store.clear()
        docs = Documents(local_session(self.session.cfg, "thread"), self.docs.embed)
        model = Mock(side_effect=[tool("archive_search", query="beacon"), "found it"])
        agent = MemoryAgent(docs.session, model, docs)
        self.assertFalse(agent.allow_archive_writes)
        self.assertEqual(agent.chat("What was the beacon?")["answer"], "found it")
        self.assertIn(note, str(model.call_args))
        lookup = page(
            agent.store, docs, "archive_search", "id:" + result["archive_id"]
        )["items"]
        self.assertEqual(lookup[0]["text"], note)
        self.assertEqual(lookup[0]["author"], "model")
        self.assertEqual(
            page(agent.store, docs, "archive_search", "semantic:signal")["total"], 1
        )
        agent.chat("/forget-archive CONFIRM " + result["archive_id"])
        self.assertFalse(page(agent.store, docs, "archive_search", "beacon")["items"])
        self.assertFalse(agent.store.tail())
        self.assertEqual(agent.chat("Save " + note, "put")["status"], "expired")

    def test_archival_document(self):
        path = self.root / "ledger.txt"
        path.write_text("cobalt register")
        entry = self.docs.add(path, path.name)
        record = page(
            self.store, self.docs, "archive_search", "id:" + entry["source_id"]
        )
        self.assertEqual(record["items"][0]["version"], entry["version"])
        self.store.clear(path.name)
        self.assertEqual(
            page(self.store, self.docs, "archive_search", "cobalt")["items"], []
        )
