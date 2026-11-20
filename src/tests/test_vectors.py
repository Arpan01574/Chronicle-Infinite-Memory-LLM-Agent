"""Durability tests use real embedded Chroma and synthetic isolated workspaces."""

from contextlib import contextmanager
from dataclasses import replace
import os
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np

from src.retrieval import vectors
from src.memory import recall
from src.storage import retention
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import initialize, local_session
from src.core.service import exclusive
from src.tests.support import vector_workspace


def embed(texts):
    data = np.zeros((len(texts), 384), dtype="<f4")
    for i, text in enumerate(texts):
        data[i, 0 if "blue" in text else 1] = 1
    return data


@contextmanager
def open_index(cfg):
    with exclusive(cfg.root):
        docs = Documents(local_session(cfg, "lab"), embed)
        with vectors.owned(docs.store) as index:
            yield docs, index


def add(docs, text, replace=None):
    source = docs.session.cfg.root.parent / "synthetic.txt"
    source.write_text(text, encoding="utf8")
    return docs.add(source, source.name, replace=replace)


def interrupt(phase):
    with open_index(Settings()) as (docs, index):

        def crash(*args, **kwargs):
            os._exit(72)

        if phase == "before":
            index.drain = crash
        else:
            index.ack = crash
        if phase == "delete":
            docs.store.clear("synthetic.txt")
        else:
            add(docs, "blue " + phase)
    raise RuntimeError("Expected simulated exit")


class Persistence(unittest.TestCase):
    def setUp(self):
        self.base = self.enterContext(vector_workspace())
        self.cfg = Settings(root=self.base / "home", embedding=self.base / "missing")
        initialize(self.cfg, "owner", "synthetic-testing-password")

    def test_two_stage_retrieval_pages_and_scopes(self):
        from src.retrieval import reranking

        with open_index(replace(self.cfg, rerank=True)) as (docs, index):
            for number in range(22):
                name = f"s{number}.txt"
                path = self.base / name
                path.write_text(f"blue {number}", encoding="utf8")
                self.assertEqual(docs.add(path, name)["status"], "indexed")

            def by_position(query, texts):
                return list(range(len(texts)))

            with patch.object(reranking, "score", side_effect=by_position):
                first = docs.search("blue")
                candidates = docs.trace["candidates"]
                self.assertEqual(len(candidates), 20)
                self.assertEqual([hit["id"] for hit in first], candidates[::-1][:5])
                self.assertEqual(docs.trace["next_offset"], 5)
                self.assertTrue(all(hit["score"] == 1 for hit in first))
                ids = [hit["id"] for hit in first]
                while docs.trace["next_offset"] is not None:
                    page = docs.search("blue", offset=docs.trace["next_offset"])
                    ids.extend(hit["id"] for hit in page)
                self.assertEqual(len(ids), 22)
                self.assertEqual(len(set(ids)), 22)
                self.assertEqual(ids[:20], candidates[::-1])
                self.assertEqual(docs.search("green"), [])
                chosen = docs.search("blue", only=("s9.txt",))
                self.assertEqual([h["source"] for h in chosen], ["s9.txt"])
                self.assertEqual(len(docs.trace["candidates"]), 1)
                self.assertEqual(docs.search("blue", offset=28), [])

    def test_literal_matches_survive_weak_cosine_only_in_live_document_scope(self):
        from src.retrieval import reranking

        with open_index(replace(self.cfg, rerank=True)) as (docs, _):
            add(docs, "blue programming languages include Python and SQL.")
            unrelated = self.base / "other.txt"
            unrelated.write_text("blue sailing skills", encoding="utf8")
            docs.add(unrelated, unrelated.name)
            question = "What are my technical skills?"
            with patch.object(
                reranking, "score", side_effect=lambda q, texts: [1.0] * len(texts)
            ):
                hits = docs.search(question)
                self.assertEqual([h["source"] for h in hits], ["synthetic.txt"])
                self.assertEqual(docs.trace["lexical"], [hits[0]["id"]])
                self.assertEqual(hits[0]["score"], 0)
                self.assertEqual(docs.search(question, only=("other.txt",)), [])
                self.assertEqual(docs.search(question, offset=5), [])
                self.assertEqual(docs.search(question, cutoff=0.6), [])
                self.assertEqual(docs.search("What are my accounting skills?"), [])
                self.assertEqual(docs.search("programming language"), [])
                self.assertEqual(len(docs.search("programming languages")), 1)

    def test_rerank_failure_and_stale_result(self):
        from src.retrieval import reranking
        from src.retrieval.documents import EncoderUnavailable
        from src.storage import operations

        with open_index(replace(self.cfg, rerank=True)) as (docs, index):
            add(docs, "blue 1")
            with patch.object(reranking, "CACHE", self.base / "missing"):
                with self.assertRaises(EncoderUnavailable):
                    docs.search("blue")
            self.assertEqual(docs.trace["returned"], [])

            def changed(query, texts):
                docs.store.clear("synthetic.txt")
                return [1.0]

            with patch.object(reranking, "score", side_effect=changed):
                with self.assertRaises((operations.Expired, vectors.Pending)):
                    docs.search("blue")
            self.assertEqual(docs.trace["returned"], [])

    def test_cross_encoder_cached(self):
        if os.getenv("CHRONICLE_TEST_CACHED_ENCODER") != "1":
            self.skipTest("Requires cached cross-encoder")
        from src.retrieval.reranking import probe

        probe()
        with open_index(replace(self.cfg, rerank=True)) as (docs, index):
            for name, text in (("a.txt", "blue train schedule"), ("b.txt", "blue car")):
                path = self.base / name
                path.write_text(text, encoding="utf8")
                docs.add(path, name)
            result = docs.search("What color is the blue car?")
            self.assertEqual(result[0]["source"], "b.txt")
            self.assertEqual(len(docs.trace["ranked"]), 2)

    def test_delayed_native_release(self):
        from unittest.mock import Mock

        folder = Mock(name="temporary workspace")
        folder.name = str(self.base)
        locked = PermissionError(13, "busy", "chroma.sqlite3")
        locked.winerror = 32
        with patch(
            "src.tests.support.tempfile.TemporaryDirectory", return_value=folder
        ):
            folder.cleanup.side_effect = [locked, None]
            with vector_workspace():
                pass
            self.assertEqual(folder.cleanup.call_count, 2)
            folder.cleanup.side_effect = PermissionError("unrelated failure")
            with self.assertRaisesRegex(PermissionError, "unrelated failure"):
                with vector_workspace():
                    pass
            folder.cleanup.side_effect = locked
            with patch("src.tests.support.time.monotonic", side_effect=[0, 3]):
                with self.assertRaises(PermissionError):
                    with vector_workspace():
                        pass

    def test_closed_index_cannot_reopen_from_late_work(self):
        with open_index(self.cfg) as (docs, index):
            add(docs, "blue")
            self.assertIsNotNone(index.client)
        self.assertIsNone(index.client)
        self.assertIsNone(index.collection)
        with self.assertRaises(vectors.Pending):
            index.drain()
        with open_index(self.cfg) as (docs, restarted):
            self.assertEqual(restarted.collection.count(), 1)

    def test_replay_on_process_restart(self):
        env = dict(os.environ, CHRONICLE_HOME=str(self.cfg.root))
        for phase in ("before", "after", "delete"):
            child = subprocess.run(
                [sys.executable, "-B", "-m", "src.tests.test_vectors", phase],
                env=env,
                timeout=45,
                capture_output=True,
                text=True,
            )
            self.assertEqual(child.returncode, 72, child.stderr[-300:])
            with open_index(self.cfg) as (docs, index):
                index.drain()
                index.drain()
                self.assertEqual(
                    index.collection.count(),
                    {"before": 1, "after": 2, "delete": 1}[phase],
                )
                self.assertFalse(index.pending("lab"))
                hits = docs.search("blue")
                self.assertEqual(len(hits), index.collection.count())
                self.assertTrue(
                    all(
                        h["source"] in {r["name"] for r in docs.inventory()}
                        for h in hits
                    )
                )
                active = index.collection.name
            with (
                patch.object(
                    vectors.Index,
                    "rebuild",
                    side_effect=AssertionError("unrequested rebuild"),
                ),
                open_index(self.cfg) as (docs, index),
            ):
                self.assertEqual(index.collection.name, active)
                self.assertEqual(len(docs.search("blue")), index.collection.count())

    def test_retirement_and_notes(self):
        with open_index(self.cfg) as (docs, index):
            first = add(docs, "blue cable")
            self.assertEqual(first["status"], "indexed")
            self.assertEqual(index.collection.count(), 1)
            with patch.object(index, "apply", side_effect=OSError("interrupted")):
                new = add(docs, "green wire", "synthetic.txt")
                self.assertEqual(new["status"], "index_pending")
                self.assertTrue(index.pending("lab"))
                with self.assertRaises(vectors.Pending):
                    docs.search("blue")
            index.drain()
            self.assertFalse(docs.search("blue"))
            self.assertEqual(docs.search("green")[0]["version"], new["version"])
            snapshot = index.collection.get()
            self.assertEqual(snapshot["documents"], [None])
            self.assertNotIn("wire", str(snapshot))
            self.assertNotIn(first["version"], str(snapshot))
            self.assertNotIn("synthetic.txt", str(snapshot))
            with docs.store.transaction() as db:
                record = recall.insert(db, docs.session, "note", "blue note")
            self.assertTrue(index.pending("lab", "note"))
            self.assertFalse(index.pending("lab", "document"))
            with patch("src.retrieval.documents.encoder", return_value=embed):
                index.drain()
            self.assertEqual(index.collection.count(), 2)
            with docs.store.transaction() as db:
                self.assertTrue(recall.revoke(db, docs.store, record))
            self.assertEqual(index.collection.count(), 1)
            with patch.object(index, "apply", side_effect=OSError("busy")):
                with docs.store.transaction() as db:
                    retention.purge(docs.store, db, "synthetic.txt")
                self.assertTrue(index.pending("lab"))
                self.assertGreater(retention.cleanup(docs.store, "lab"), 0)
                with self.assertRaises(vectors.Pending):
                    docs.search("green")
            index.drain()
            self.assertEqual(index.collection.count(), 0)
            self.assertFalse(docs.search("green"))
            add(docs, "blue again")
            docs.store.delete_thread()
            self.assertEqual(index.collection.count(), 0)

    def test_shadow_and_restore(self):
        from src.storage.recovery import backup, restore

        with open_index(self.cfg) as (docs, index):
            add(docs, "blue line")
            original = index.collection.name
            with patch.object(
                index, "verify", side_effect=RuntimeError("failed validation")
            ):
                with self.assertRaises(vectors.Pending):
                    docs.rebuild()
                self.assertEqual(index.collection.name, original)
                self.assertEqual(index.collection.count(), 1)
            index.drain()
            self.assertNotEqual(index.collection.name, original)
            self.assertEqual(docs.search("blue")[0]["text"], "blue line")
            session = docs.session
        snapshot = self.base / "backup"
        with exclusive(self.cfg.root):
            backup(session, snapshot)
        recovered = replace(self.cfg, root=self.base / "restored")
        restore(snapshot, recovered.root, "owner")
        with open_index(recovered) as (docs, index):
            self.assertEqual(index.collection.count(), 1)
            self.assertEqual(docs.search("blue")[0]["text"], "blue line")
            with self.assertRaises(RuntimeError):
                Documents(docs.session).search("blue")

    def test_restore_with_pending_note(self):
        from src.storage.recovery import backup, restore

        with open_index(self.cfg) as (docs, index):
            add(docs, "blue wire")
            with docs.store.transaction() as db:
                recall.insert(db, docs.session, "note", "green note")
            self.assertTrue(index.pending("lab", "note"))
        with exclusive(self.cfg.root):
            backup(docs.session, self.base / "snapshot")
        recovered = replace(self.cfg, root=self.base / "recovered")
        restore(self.base / "snapshot", recovered.root, "owner")
        with open_index(recovered) as (docs, index):
            self.assertTrue(index.pending("lab", "note"))
            self.assertEqual(docs.search("blue")[0]["text"], "blue wire")
            with patch("src.retrieval.documents.encoder", return_value=embed):
                index.drain()
            self.assertEqual(index.collection.count(), 2)

    def test_rollback(self):
        with open_index(self.cfg) as (docs, index):
            with self.assertRaises(ValueError), docs.store.transaction() as db:
                docs.store.ensure(db)
                recall.insert(db, docs.session, "note", "blue note")
                self.assertEqual(
                    db.execute("SELECT count(*) FROM vector_jobs").fetchone()[0], 1
                )
                raise ValueError
            self.assertFalse(index.pending("lab"))


if __name__ == "__main__":
    interrupt(sys.argv[1])
