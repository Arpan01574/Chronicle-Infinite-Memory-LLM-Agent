import io
from contextlib import closing, redirect_stdout
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from src.core import health
from src.core.config import EMBEDDING_FILES, Settings
from src.core.identity import initialize


class Readiness(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Settings(root=self.root, embedding=self.root / "encoder")
        self.cfg.embedding.mkdir()
        for name in EMBEDDING_FILES:
            (self.cfg.embedding / name).touch()

    def test_dependencies(self):
        real = health.version

        def missing(name):
            if name == "reportlab":
                raise PackageNotFoundError()
            return real(name)

        with patch("src.core.health.version", side_effect=missing):
            with self.assertRaisesRegex(health.Unavailable, "reportlab"):
                health.dependencies()

    def test_partial_embedding_cache(self):
        with patch("src.retrieval.documents.encoder") as enc:
            enc.return_value.return_value = np.ones((1, 384))
            health.embeddings(self.cfg)
            enc.return_value.return_value = np.full((1, 384), np.nan)
            with self.assertRaises(health.Unavailable):
                health.embeddings(self.cfg)
            for name in EMBEDDING_FILES:
                if name not in {"tokenizer.json", "model.onnx"}:
                    (self.cfg.embedding / name).unlink()
            with self.assertRaisesRegex(health.Unavailable, "Missing"):
                health.embeddings(self.cfg)

    def test_owner_and_schema(self):
        initialize(self.cfg, "audit", "synthetic-operator-test")
        self.assertEqual(health.owner(self.cfg)["owner"], "audit")
        health.database(self.cfg)
        db = self.root / "chronicle.sqlite3"
        self.assertFalse(db.exists())
        with closing(sqlite3.connect(db)) as con:
            con.execute("PRAGMA user_version=99")
        before = db.read_bytes()
        with self.assertRaisesRegex(health.Unavailable, "Unsupported schema"):
            health.database(self.cfg)
        self.assertEqual(db.read_bytes(), before)
        record = self.root / "owner.json"
        record.write_text('{"owner":"audit","hash":"bad"}')
        with self.assertRaises(health.Unavailable):
            health.owner(self.cfg)
        self.assertIn("bad", record.read_text())

    def test_service(self):
        client = Mock()
        responses = {
            "/api/tags": {"models": [{"name": self.cfg.model, "digest": "local"}]},
            "/api/version": {"version": "synthetic"},
        }
        client.get.side_effect = lambda path: Mock(
            **{"raise_for_status.return_value.json.return_value": responses[path]}
        )
        info = {"model_info": {"demo.context_length": 4096}}
        client.post.return_value.raise_for_status.return_value.json.return_value = info
        with patch("httpx.Client") as http:
            http.return_value.__enter__.return_value = client
            self.assertEqual(health.model_identity(self.cfg)["model_digest"], "local")
            with self.assertRaises(ValueError):
                replace(self.cfg, context=1024)
            for window in [8192]:
                with self.assertRaises(health.Unavailable):
                    health.model_identity(replace(self.cfg, context=window))
            current = responses["/api/tags"]["models"][0]
            current["remote_host"] = "hosted"
            with self.assertRaisesRegex(health.Unavailable, "Remote"):
                health.model_identity(self.cfg)
            del current["remote_host"]
            info["remote_model"] = "hosted"
            with self.assertRaisesRegex(health.Unavailable, "Remote"):
                health.model_identity(self.cfg)
            responses["/api/tags"]["models"] = []
            with self.assertRaisesRegex(health.Unavailable, "Install"):
                health.model_identity(self.cfg)

    def test_doctor_distinguishes_new_workspace(self):
        stream = io.StringIO()
        with (
            redirect_stdout(stream),
            patch.object(
                health,
                "checks",
                return_value={"Database": lambda: health.database(self.cfg)},
            ),
        ):
            self.assertEqual(health.doctor(self.cfg), 0)
        self.assertIn("created on first use", stream.getvalue())
        self.assertFalse((self.root / "chronicle.sqlite3").exists())

    def test_doctor_redacts(self):
        stream = io.StringIO()
        with (
            redirect_stdout(stream),
            patch.object(
                health,
                "checks",
                return_value={"X": Mock(side_effect=ValueError("fake-private-marker"))},
            ),
        ):
            self.assertEqual(health.doctor(self.cfg), 1)
        self.assertNotIn("fake-private-marker", stream.getvalue())
