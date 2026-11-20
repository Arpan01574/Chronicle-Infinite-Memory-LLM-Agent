from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import tempfile
import unittest
from unittest.mock import patch
import multiprocessing

from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.core.identity import local_session
from src.storage.store import Store
from src.files.pdf import save_cli


def hold(root, started, release, out):
    def model(messages):
        started.set()
        if not release.wait(15):
            raise TimeoutError
        return "old answer"

    session = local_session(Settings(root=root), "example")
    result = MemoryAgent(session, model).chat("delayed", "late")
    out.send(result["status"])
    out.close()


class Retry(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.session = local_session(Settings(root=self.root), "example")
        self.agent = MemoryAgent(self.session, lambda messages: "answer")
        self.other = Store(self.session)

    def test_admin_receipts(self):
        self.agent.chat("/name Sam", "n")
        self.agent.chat("/forget name", "erase")
        self.assertEqual(self.agent.chat("/name Sam", "n")["status"], "expired")
        self.assertNotIn("name", self.other.profile())
        self.agent.chat("/name Alex", "new")
        self.assertTrue(self.agent.chat("/forget name", "erase")["cached"])
        self.assertEqual(self.other.profile()["name"], "Alex")
        self.assertEqual(self.agent.chat("/forget notes", "erase")["status"], "invalid")
        self.agent.chat("/clear", "c")
        self.agent.chat("first", "first")
        self.assertTrue(self.agent.chat("/clear", "c")["cached"])
        self.assertTrue(self.other.tail())

    def test_rollback(self):
        for msg in ("/name Sam", "/mode Teacher Mode", "/pdf example", "normal"):
            with patch.object(self.agent.store, "save", side_effect=OSError):
                self.assertEqual(self.agent.chat(msg)["status"], "storage")
            self.assertNotIn("name", self.other.profile())
            self.assertEqual(self.other.settings()["mode"], "General Assistant")
            self.assertEqual(self.other.tail(), [])

    def test_pdf(self):
        first = self.agent.chat("/pdf story", "printed")
        pdf = first["pdf"]
        path = save_cli(self.session, pdf)
        replay = MemoryAgent(self.session).chat("/pdf story", "printed")
        self.assertEqual(replay["pdf"], pdf)
        self.assertEqual(save_cli(self.session, pdf), path)
        self.assertEqual(len(list(self.root.rglob("*.pdf"))), 1)
        self.other.clear()
        self.assertEqual(self.agent.chat("/pdf story", "printed")["status"], "expired")
        with self.assertRaises(PermissionError):
            save_cli(self.session, pdf)

    def test_barriers(self):
        for action in ("clear", "forget", "stop", "settings", "delete"):
            ready = threading.Event()
            release = threading.Event()
            stop = threading.Event()

            def model(messages):
                ready.set()
                release.wait(5)
                return "old answer"

            self.agent.model = model
            with ThreadPoolExecutor(1) as executor:
                future = executor.submit(self.agent.chat, "delayed", action, stop=stop)
                self.assertTrue(ready.wait(3))
                try:
                    if action == "stop":
                        stop.set()
                    elif action == "clear":
                        self.other.clear()
                    elif action == "forget":
                        self.other.change("name", None, "forget")
                    elif action == "settings":
                        self.other.settings(memory=False)
                    else:
                        self.other.delete_thread()
                finally:
                    release.set()
                out = future.result()
                self.assertIn(out["status"], {"cancelled", "expired"})
                self.assertNotIn("old answer", str(out))
            self.assertFalse(Store(self.session).tail())
        self.assertEqual(self.agent.chat("again")["status"], "expired")

    def test_other_process(self):
        ctx = multiprocessing.get_context("spawn")
        ready, release = ctx.Event(), ctx.Event()
        read, write = ctx.Pipe(duplex=False)
        process = ctx.Process(target=hold, args=(self.root, ready, release, write))
        process.start()
        write.close()
        try:
            self.assertTrue(ready.wait(15))
            self.other.delete_thread()
            release.set()
            self.assertTrue(read.poll(15))
            self.assertEqual(read.recv(), "expired")
        finally:
            release.set()
            process.join(15)
            read.close()
        self.assertEqual(process.exitcode, 0)
        self.assertFalse(Store(self.session).tail())

    def test_replace_inflight(self):
        import numpy as np
        from src.retrieval.documents import Documents

        docs = Documents(self.session, lambda texts: np.ones((len(texts), 384)))
        source = self.root / "a.txt"
        source.write_text("before")
        self.assertEqual(docs.add(source, "a.txt")["status"], "indexed")
        prompt = "Summarize these attached documents individually."
        from src.retrieval.evidence import Selection

        args = dict(
            selected=Selection({"a.txt": docs.inventory()[0]["version"]}, summary=True)
        )
        self.assertEqual(self.agent.chat(prompt, "read", **args)["status"], "ok")
        self.assertEqual(
            self.agent.chat(prompt, "read", selected=[])["status"], "invalid"
        )

        def model(messages):
            source.write_text("after")
            self.assertEqual(
                docs.add(source, "a.txt", replace="a.txt")["status"], "indexed"
            )
            return "old answer"

        self.agent.model = model
        self.assertEqual(self.agent.chat(prompt, "late", **args)["status"], "expired")
        self.assertEqual(self.agent.chat(prompt, "read", **args)["status"], "expired")
        self.assertEqual(docs.preview(["a.txt"])[0]["text"], "after")
        self.assertFalse(self.other.tail())
        source.write_text("too late")

        def embed(texts):
            self.other.delete_thread()
            return np.ones((len(texts), 384))

        docs.embed = embed
        self.assertEqual(docs.add(source, "b.txt")["status"], "cancelled")
        self.assertFalse(docs.rows())

    def test_delivery_interrupted(self):
        import os

        pdf = self.agent.chat("/pdf trial", "print")["pdf"]
        with (
            patch("src.files.pdf.os.link", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            save_cli(self.session, pdf)
        self.assertEqual(list(self.root.rglob("*.part")), [])
        link = os.link

        def interrupted(source, target):
            link(source, target)
            raise OSError

        with (
            patch("src.files.pdf.os.link", side_effect=interrupted),
            self.assertRaises(OSError),
        ):
            save_cli(self.session, pdf)
        self.assertEqual(save_cli(self.session, pdf).read_bytes(), pdf["content"])
        self.assertEqual(len(list(self.root.rglob("*.pdf"))), 1)
