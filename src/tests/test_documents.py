from unittest.mock import Mock, patch
import threading
import dataclasses
import numpy as np
from src.tests.support import Sandbox
from src.retrieval.documents import Documents, chunk_text, encoder
from src.core.session import Session
from src.core.config import Settings


class Library(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.s = Session(Settings(), "sam", "first")
        self.embed = Mock(side_effect=lambda batch: np.ones((len(batch), 384)))
        self.docs = Documents(self.s, self.embed, reference=True)

    def put(self, name, raw, **opts):
        path = self.root / name
        path.write_bytes(raw)
        return self.docs.add(path, name, **opts)

    def test_blank_documents_and_empty_previews(self):
        from src.files.pdf import render
        from pypdf import PdfWriter
        from io import BytesIO

        pdf = PdfWriter()
        pdf.add_blank_page(300, 500)
        blank = BytesIO()
        pdf.write(blank)
        for name, raw, expected in [
            ("blank.pdf", blank.getvalue(), "blank"),
            ("empty.txt", b" ", "blank"),
            ("bad.txt", b"\xff", "invalid"),
            ("x.bin", b"1", "unsupported"),
            ("broken.pdf", b"bad", "invalid"),
            ("report.pdf", render("Report", "details")["content"], "indexed"),
        ]:
            self.assertEqual(self.put(name, raw)["status"], expected)
        self.assertEqual(len(self.docs.rows()), 1)
        self.embed.side_effect = RuntimeError()
        self.assertEqual(self.put("fail.md", b"new")["status"], "index_failed")

    def test_boundaries(self):
        for length in (0, 1, 500, 501, 905, 950, 951):
            parts = list(chunk_text("é" * length))
            self.assertTrue(all(len(p) <= 500 for p in parts))
            self.assertEqual(sum(map(len, parts)) - 50 * max(0, len(parts) - 1), length)
        self.assertEqual(list(map(len, chunk_text("a" * 905))), [500, 455])
        with patch("src.retrieval.documents.BATCH", 1):
            self.put("n.md", b"x" * 951)
            self.assertEqual(self.embed.call_count, 3)
        self.assertEqual(
            self.put("big.txt", b"_" * (self.s.cfg.max_bytes + 1))["status"], "oversize"
        )
        event = threading.Event()
        self.embed.side_effect = lambda batch: event.set() or np.ones((len(batch), 384))
        self.assertEqual(
            self.put("cancel.txt", b"ignore", stop=event)["status"], "cancelled"
        )
        self.assertEqual(len(self.docs.rows()), 1)

    def test_replace(self):
        self.put("a.txt", b"eight" * 150)
        self.assertEqual(self.put("b.txt", b"eight" * 150)["status"], "duplicate")
        self.put("a.txt", b"another")
        self.assertEqual(len(self.docs.rows()), 2)
        self.embed.side_effect = ValueError()
        self.assertEqual(
            self.put("new.txt", b"twenty", replace="a.txt")["status"], "index_failed"
        )
        self.assertIn("eight", self.docs.rows(["a.txt"])[0]["chunks"])
        self.embed.side_effect = lambda batch: np.ones((len(batch), 384))
        self.assertEqual(self.put("new.txt", b"twenty", replace="a.txt")["chunks"], 1)
        self.assertNotIn("eight", str([r["chunks"] for r in Documents(self.s).rows()]))
        self.assertEqual(
            Documents(dataclasses.replace(self.s, thread="other")).rows(), []
        )

    def test_contract(self):
        self.put("a.txt", b"alpha")
        with self.docs.store.transaction() as db:
            db.execute("UPDATE documents SET model='old'")
        with self.assertRaises(RuntimeError):
            self.docs.search("alpha")
        self.embed.side_effect = ValueError()
        with self.assertRaises(ValueError):
            self.docs.rebuild()
        self.assertEqual(self.docs.rows()[0]["model"], "old")
        self.embed.side_effect = lambda batch: np.ones((len(batch), 384))
        self.assertEqual(self.docs.rebuild(), 1)
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            encoder(self.root / "missing")

    def test_logical_identity(self):
        a = self.put("a.txt", b"original")
        b = self.put("b.txt", b"other")
        before = [dict(x) for x in self.docs.rows()]
        for target, data, status in [
            ("a.txt", b"other", "conflict"),
            ("a.txt", b"original", "duplicate"),
            ("missing", b"other", "missing"),
        ]:
            self.assertEqual(
                self.put("new.txt", data, replace=target)["status"], status
            )
            self.assertEqual([dict(x) for x in self.docs.rows()], before)
        replacement = self.put("edit.txt", b"third", replace="a.txt")
        self.assertEqual(replacement["source_id"], a["source_id"])
        self.assertNotEqual(a["version"], replacement["version"])
        self.assertEqual(b["version"], self.docs.rows(["b.txt"])[0]["version"])
        returned = self.put("edit.txt", b"original", replace="a.txt")
        self.assertNotEqual(a["version"], returned["version"])
        hits = Documents(self.s, self.embed, reference=True).search(
            "original", only=["a.txt"]
        )
        self.assertEqual([x["version"] for x in hits], [returned["version"]])

    def test_parallel_duplicate(self):
        from concurrent.futures import ThreadPoolExecutor

        gate = threading.Barrier(2, timeout=10)

        def add(name):
            docs = Documents(self.s, self.embed)

            def vectors(*args):
                gate.wait()
                return np.ones((1, 384), dtype="<f4") / np.float32(np.sqrt(384))

            docs.vectors = vectors
            file = self.root / name
            file.write_text("same bytes")
            return docs.add(file, name)

        with ThreadPoolExecutor(2) as workers:
            results = list(workers.map(add, ["first.txt", "second.txt"]))
        self.assertEqual({r["status"] for r in results}, {"indexed", "duplicate"})
        for key in ("source_id", "version", "canonical", "chunks"):
            self.assertEqual(results[0][key], results[1][key])
        self.assertEqual(len(self.docs.inventory()), 1)

    def test_reader_revision(self):
        from src.storage import operations

        self.put("a.txt", b"original")
        self.put("b.txt", b"other")
        from src.retrieval.documents import rank

        def swap(*args):
            self.put("a2.txt", b"replacement", replace="a.txt")
            return rank(*args)

        with (
            patch("src.retrieval.documents.rank", side_effect=swap),
            self.assertRaises(operations.Expired),
        ):
            self.docs.search("original")
        self.assertFalse(self.docs.trace["returned"])
        self.assertEqual(
            self.docs.search("anything", only=["b.txt"])[0]["text"], "other"
        )

    def test_upload_names_and_failures(self):
        from types import SimpleNamespace
        from src.files.uploads import receive_files
        from src.agent.runtime import MemoryAgent

        base = self.s.cfg.ui_root / ".files"
        base.mkdir(parents=True)
        files = []
        for name in ("first.txt", "second.md", "bad.bin", "blank.txt"):
            path = base / name
            path.write_text("My name is " + name if "blank" not in name else "")
            files.append(SimpleNamespace(path=path, name=name))
        selected, prompt, reports = receive_files(
            self.docs.session, self.docs, files, "", threading.Event()
        )
        self.assertEqual(selected, ["first.txt", "second.md"])
        self.assertIn("unsupported", reports[2])
        self.assertIn("blank", reports[3])
        agent = MemoryAgent(self.s, self.model, self.docs)
        result = agent.chat(prompt, selected=selected)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([item["source"] for item in result["evidence"]], selected)
        self.assertNotIn("name", agent.store.profile())
        self.assertFalse(
            receive_files(
                self.docs.session, self.docs, files[2:], "", threading.Event()
            )[1]
        )
        self.assertEqual(
            receive_files(
                self.docs.session,
                self.docs,
                files[:2],
                "actual question",
                threading.Event(),
            )[1],
            "actual question",
        )
        self.assertEqual(self.model.call_count, 1)

    def test_cleanup(self):
        from src.agent.runtime import MemoryAgent

        agent = MemoryAgent(self.s, self.model, self.docs)
        alternate = dataclasses.replace(self.s, thread="second")
        other = MemoryAgent(alternate, self.model)
        other.chat("other question")
        agent.chat("My name is Mira Shah")
        agent.chat("question")
        agent.chat("/clear")
        self.assertFalse(agent.store.tail())
        self.assertTrue(other.store.tail())
        self.assertEqual(agent.store.profile()["name"], "Mira Shah")
        agent.chat("/forget name")
        self.assertNotIn("name", other.store.profile())
        self.assertFalse(other.store.tail())
        self.put("old.txt", b"remove me")
        agent.chat("/remove CONFIRM old.txt")
        self.assertEqual(Documents(self.s).rows(), [])
        self.assertEqual(agent.tools.search_knowledge_base("old"), [])
        other.chat("new question")
        agent.store.delete_thread()
        agent.store.delete_thread()
        self.assertTrue(other.store.tail())

    def test_parser_limits(self):
        from src.files.pdf_reader import read, Rejected
        from io import BytesIO
        from pypdf import PdfWriter
        from reportlab.pdfgen.canvas import Canvas
        from reportlab.lib.utils import ImageReader
        from PIL import Image

        buf = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(100, 100)
        writer.encrypt("synthetic-password")
        writer.write(buf)
        self.assertEqual(self.put("secret.pdf", buf.getvalue())["status"], "encrypted")
        scan = BytesIO()
        page = Canvas(scan)
        page.drawImage(ImageReader(Image.new("RGB", (10, 10))), 30, 40)
        page.save()
        self.assertEqual(self.put("scan.pdf", scan.getvalue())["status"], "scanned")
        self.assertEqual(
            self.put("broken.pdf", b"%PDF-1.2 broken")["status"], "invalid"
        )
        long = BytesIO()
        page = Canvas(long)
        page.drawString(10, 100, "a" * 250010)
        page.save()
        self.assertEqual(self.put("long.pdf", long.getvalue())["status"], "oversize")
        with self.assertRaisesRegex(Rejected, "timeout"):
            read(buf.getvalue(), timeout=0)
        self.assertFalse(self.docs.rows())

    def test_rebuild_verified_originals(self):
        from src.retrieval.indexing import signature

        self.put("a.txt", b"alpha")
        self.put("b.md", b"beta")
        with self.docs.store.transaction() as db:
            db.execute("UPDATE documents SET chunks='[]',model='old'")
        before = [dict(r) for r in self.docs.rows()]
        self.embed.side_effect = [np.ones((1, 384)), RuntimeError()]
        with self.assertRaises(RuntimeError):
            self.docs.rebuild()
        self.assertEqual(before, [dict(r) for r in self.docs.rows()])
        self.embed.side_effect = lambda batch: np.ones((len(batch), 384))
        self.docs.rebuild()
        self.assertIn("alpha", self.docs.rows()[0]["chunks"])
        for bad in [float("nan"), 0.0, 2.0]:
            vectors = np.full(384, bad, dtype="<f4").tobytes()
            chunks = self.docs.rows()[0]["chunks"]
            with self.docs.store.transaction() as db:
                db.execute(
                    "UPDATE documents SET embeddings=?,signature=? WHERE name='a.txt'",
                    (vectors, signature(chunks, vectors)),
                )
            with self.assertRaises(RuntimeError):
                self.docs.search("alpha")
        with self.docs.store.transaction() as db:
            db.execute("UPDATE documents SET original=x'00' WHERE name='a.txt'")
        with self.assertRaisesRegex(ValueError, "verification"):
            self.docs.rebuild()

    def test_coverage_and_cache(self):
        from src.retrieval.indexing import coverage, validate_cache, HASHES
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokens = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokens.pre_tokenizer = pre_tokenizers.Whitespace()
        text = "中文. " * 400 + "tailmarker"
        pieces = list(coverage(text, tokens))
        self.assertTrue(all(len(tokens.encode(piece).ids) <= 256 for piece in pieces))
        self.assertIn("tailmarker", pieces[-1])
        self.assertGreater(len(pieces), 1)
        for name in HASHES:
            (self.root / name).write_text("wrong contents")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            validate_cache(self.root)

    def test_cli(self):
        import os
        from src.ingest import main
        from src.retrieval.documents import extract
        from src.core.identity import initialize

        root = self.root / "fresh"
        initialize(Settings(root=root), "operator", "synthetic-password")
        with patch.dict(os.environ, CHRONICLE_HOME=str(root)):
            with self.assertRaises(SystemExit):
                main([str(self.root / "missing"), "--rebuild"])
            self.assertFalse((root / "chronicle.sqlite3").exists())
            self.assertEqual(main(["--rebuild"]), 0)
            folder = self.root / "inputs"
            folder.mkdir()
            (folder / "a.md").write_text("alpha")
            (folder / "b.pdf").write_bytes(b"broken")
            with (
                patch(
                    "src.retrieval.documents.Documents.parts",
                    side_effect=lambda raw, suffix, stop: extract(raw, suffix),
                ),
                patch("src.retrieval.documents.encoder", return_value=self.embed),
            ):
                self.assertEqual(main([str(folder)]), 1)
                self.assertEqual(main([str(folder / "a.md")]), 0)
