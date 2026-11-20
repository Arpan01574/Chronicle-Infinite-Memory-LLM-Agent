"""Real LangChain retrieval, embedded Chroma and a deterministic local encoder."""

from dataclasses import replace
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.retrievers import BaseRetriever
from src.retrieval import vectors
from src.storage import operations
from src.memory import recall
from src.core.config import Settings
from src.retrieval.evidence import Selection
from src.retrieval.documents import Documents
from src.core.identity import initialize, local_session
from src.tests.test_vectors import open_index, embed, add


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Settings(root=self.root / "one")
        initialize(self.cfg, "owner", "synthetic-owner-pass")
        self.docs, self.index = self.enterContext(open_index(self.cfg))
        self.enterContext(
            patch.dict(
                os.environ,
                LANGSMITH_TRACING="true",
                LANGCHAIN_TRACING_V2="true",
                LANGSMITH_API_KEY="synthetic",
                LANGSMITH_ENDPOINT="http://127.0.0.1:1",
            )
        )
        self.first = add(self.docs, "blue cable")
        self.second = add(self.docs, "blue rope")

    def test_calls_pages_and_scope(self):
        other = Documents(local_session(self.cfg, "foreign"), embed)
        add(other, "blue cable")
        cfg = replace(self.cfg, root=self.root / "two")
        initialize(cfg, "owner", "different-secret-test")
        with open_index(cfg) as (isolated, _):
            add(isolated, "blue cable")
            self.assertNotEqual(
                self.index.scope("lab"), vectors.current(isolated.session).scope("lab")
            )
            original = BaseRetriever.invoke
            calls = []

            def invoke(obj, *args, **kwargs):
                calls.append(type(obj).__name__)
                return original(obj, *args, **kwargs)

            collection = self.index.collection
            with (
                patch.object(BaseRetriever, "invoke", invoke),
                patch.object(collection, "query", wraps=collection.query) as query,
            ):
                first = self.docs.search("blue", k=1)
                second = self.docs.search("blue", k=1, offset=1)
                self.assertEqual(len(calls), 2)
                self.assertEqual(query.call_count, 2)
                self.assertNotEqual(first[0]["id"], second[0]["id"])
                self.assertEqual(first + second, self.docs.search("blue", k=2))
                self.assertAlmostEqual(first[0]["score"], 1)
                self.assertEqual(first[0]["page"], 1)
                self.assertEqual(first[0]["position"], 0)
                self.assertEqual(self.docs.trace["backend"], "chroma")
                self.assertEqual(self.docs.trace["chroma_queries"], 1)
                selection = Selection({self.first["canonical"]: self.first["version"]})
                self.assertEqual(
                    [r["version"] for r in self.docs.search("blue", only=selection)],
                    [self.first["version"]],
                )
                where = str(query.call_args.kwargs["where"])
                self.assertIn(self.index.scope("lab"), where)
                self.assertNotIn(self.second["version"], where)
                self.assertNotIn(other.inventory()[0]["version"], where)
                add(self.docs, "green wire", self.first["canonical"])
                with self.assertRaises(operations.Expired):
                    self.docs.search("blue", only=selection)
                self.assertEqual(len(isolated.search("blue")), 1)

    def test_note_and_cursor(self):
        with (
            patch("src.retrieval.documents.encoder", return_value=embed),
            self.docs.store.transaction() as db,
        ):
            key = recall.insert(db, self.docs.session, "note", "blue note")
        self.assertEqual(len(self.docs.search("blue")), 2)
        collection = self.index.collection
        with patch.object(collection, "query", wraps=collection.query) as query:
            page = recall.page(
                self.docs.store, self.docs, "archive_search", "semantic:blue", limit="1"
            )
            self.assertEqual(query.call_count, 1)
            self.assertEqual(page["total"], 3)
            self.assertIn("note", str(query.call_args.kwargs["where"]))
            self.assertTrue(page["cursor"])
            literal = recall.page(
                self.docs.store, self.docs, "archive_search", "id:" + key
            )
            self.assertEqual(literal["items"][0]["text"], "blue note")
            self.assertEqual(query.call_count, 1)
        with self.docs.store.transaction() as db:
            recall.revoke(db, self.docs.store, key)
        with self.assertRaises(operations.Expired):
            recall.page(
                self.docs.store,
                self.docs,
                "archive_search",
                "semantic:blue",
                cursor=page["cursor"],
            )
        self.assertEqual(
            recall.page(self.docs.store, self.docs, "archive_search", "semantic:blue")[
                "total"
            ],
            2,
        )

    def test_no_hidden_fallback(self):
        from src.agent.runtime import MemoryAgent
        from unittest.mock import Mock

        model = Mock(return_value="unexpected generation")
        agent = MemoryAgent(self.docs.session, model, self.docs)
        with patch(
            "src.retrieval.documents.rank", side_effect=AssertionError("exact fallback")
        ):
            self.assertEqual(self.docs.search("green"), [])
            for target in (
                patch.object(BaseRetriever, "invoke", side_effect=RuntimeError()),
                patch.object(
                    self.index.collection, "query", side_effect=RuntimeError()
                ),
                patch("src.retrieval.vectors.current", return_value=None),
            ):
                with target:
                    with self.assertRaises(RuntimeError):
                        self.docs.search("blue")
                    self.assertIn(
                        agent.chat("/ask blue")["status"],
                        {"retrieval", "index_pending"},
                    )
            with patch.object(self.docs, "embed", return_value=[[1.0]]):
                with self.assertRaises(ValueError):
                    self.docs.search("blue")
                self.assertIn(
                    agent.chat("/ask blue")["status"],
                    {"retrieval", "encoder_unavailable"},
                )
            model.assert_not_called()
            self.assertFalse(agent.store.tail())

    def test_revoked_during_query(self):
        collection = self.index.collection
        original = collection.query

        def replace_source(**kwargs):
            response = original(**kwargs)
            self.docs.store.clear(self.first["canonical"])
            return response

        with (
            patch.object(collection, "query", replace_source),
            self.assertRaises(operations.Expired),
        ):
            self.docs.search("blue")
        self.assertFalse(self.docs.trace["returned"])
