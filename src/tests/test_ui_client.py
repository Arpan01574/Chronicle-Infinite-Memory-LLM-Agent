"""UI calls the same HTTP endpoints as an independent local client."""

import ast
from pathlib import Path
import secrets
import tempfile
import unittest

from src.ui.client import Client, ClientError
from src.core.config import Settings, PROJECT
from src.core.identity import initialize
from src.tests.test_backend import serve


class Boundaries(unittest.TestCase):
    def test_import_boundary(self):
        for name in ("chat", "history", "client", "frontend"):
            tree = ast.parse((PROJECT / f"src/ui/{name}.py").read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [item.name for item in node.names]
                else:
                    modules = []
                for mod in modules:
                    self.assertNotIn(
                        mod.partition(".")[0],
                        {"sqlite3", "onnxruntime", "chromadb", "langchain", "ollama"},
                    )
                    if mod == "src" or mod.startswith("src."):
                        self.assertIn(
                            mod, {"src.ui.client", "src.core.config", "src.ui.history"}
                        )
                if isinstance(node, ast.Call):
                    called = getattr(node.func, "id", getattr(node.func, "attr", ""))
                    self.assertNotIn(
                        called,
                        {
                            "Store",
                            "MemoryAgent",
                            "PersistentClient",
                            "Documents",
                            "encoder",
                        },
                    )


class UIClient(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_upload_guidance(self):
        from unittest.mock import patch
        from src.retrieval.documents import extract

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = Settings(root=directory)
        password = secrets.token_urlsafe(20)
        initialize(cfg, "reader", password)
        with (
            serve(cfg) as (api, _),
            patch(
                "src.retrieval.documents.Documents.parts",
                side_effect=lambda raw, suffix, stop: extract(raw, suffix),
            ),
        ):
            client = Client(api.base_url.port)
            await client.login("reader", password)
            await client.ensure("imports")
            for filename, raw, code, hint in (
                ("blank.txt", b"  ", "blank", "text-bearing"),
                ("empty.txt", b"", "blank", "text-bearing"),
                ("broken.md", b"\xff", "invalid", "UTF-8"),
                ("other.bin", b"x", "unsupported", "Markdown"),
            ):
                with (
                    self.subTest(filename=filename),
                    self.assertRaises(ClientError) as caught,
                ):
                    await client.upload("imports", filename, raw)
                self.assertEqual(caught.exception.code, code)
                self.assertIn(hint, str(caught.exception))
            self.assertEqual(
                (await client.request("GET", "threads/imports/documents"))["documents"],
                [],
            )
            await client.logout()

    async def test_api_driven_history(self):
        from src.ui.history import History
        from chainlit.types import Feedback, Pagination, ThreadFilter

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = Settings(root=directory)
        password = secrets.token_urlsafe(20)
        initialize(cfg, "reader", password)
        with serve(cfg) as (api, server):
            client = Client(api.base_url.port)
            await client.login("reader", password)
            self.assertNotIn(client.token, repr(client))
            history = History(lambda: client)
            await client.ensure("first")
            await history.update_thread(
                "first", "Notes", "reader", {"private": password}
            )
            result = await client.turn("first", "demo", "/calc 20+5")
            self.assertEqual(result["answer"], "25")
            self.assertTrue(
                (await client.turn("first", "demo", "/calc 20+5"))["cached"]
            )
            page = await history.list_threads(
                Pagination(first=10), ThreadFilter(userId="reader")
            )
            self.assertEqual([r["name"] for r in page.data], ["Notes"])
            reply = result["reply_id"]
            key = await history.upsert_feedback(
                Feedback(threadId="first", forId=reply, value=1)
            )
            record = await history.get_thread("first")
            self.assertEqual(record["steps"][-1]["feedback"]["value"], 1)
            self.assertNotIn(password, str(record))
            self.assertNotIn(client.token, str(record))
            self.assertTrue(await history.delete_feedback(key))
            self.assertNotIn(
                "feedback", (await history.get_thread("first"))["steps"][-1]
            )
            settings = await client.settings("first", {"mode": "Teacher Mode"})
            self.assertEqual(settings["mode"], "Teacher Mode")
            self.assertEqual(settings["consents"], [])
            await client.request(
                "POST", "threads/first/consents", json={"allow": ["working"]}
            )
            self.assertEqual((await client.settings("first"))["consents"], ["working"])
            await client.logout()
            self.assertFalse(client.valid)
            with self.assertRaises(ClientError):
                await history.get_thread("first")
            await client.login("reader", password)
            self.assertEqual((await client.settings("first"))["consents"], [])
            self.assertEqual((await client.settings("first"))["mode"], "Teacher Mode")
        with self.assertRaises(ClientError) as error:
            await client.turn("first", "unavailable", "/calc 0")
        self.assertEqual(error.exception.status, 503)
        with server.backend.store.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM turns").fetchone()[0], 1)
