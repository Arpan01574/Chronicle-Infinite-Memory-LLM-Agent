"""Guard aggregate benchmark output and cold-process comparison failures."""

import json
import secrets
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.evaluation import deployed
from src.storage import upgrades
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import initialize, local_session
from src.storage.recovery import backup, check, restore
from src.core.service import exclusive
from src.tests.test_backend import serve


class Benchmark(unittest.TestCase):
    def test_temporary_collection_is_benchmark_only(self):
        import numpy as np
        from src.evaluation import benchmark_index

        matrix = np.eye(3, dtype=np.float32)
        args = (["first", "second", "third"], matrix, matrix[1], 1)
        with patch.object(benchmark_index, "ephemeral", side_effect=AssertionError):
            self.assertEqual(benchmark_index.rank(*args, "exact"), [("second", 1.0)])
        self.assertEqual(benchmark_index.rank(*args, "chroma"), [("second", 1.0)])
        with self.assertRaises(ValueError):
            benchmark_index.rank(*args, "fallback")

    def test_upgrade_purge_restore_and_rollback(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = Settings(root=base / "old")
        password = secrets.token_urlsafe(20)
        initialize(cfg, "bench", password)
        text = "The ferry departs at noon."
        path = base / "test.txt"
        path.write_text(text, encoding="utf8")

        def embed(texts):
            return [[1.0] + [0.0] * 383 for _ in texts]

        def before_index():
            return patch.multiple(upgrades, VERSION=10, STEPS=upgrades.STEPS[:10])

        session = local_session(cfg, "trial")
        with exclusive(cfg.root), before_index():
            library = Documents(session, embed, reference=True)
            item = library.add(path, path.name)
            self.assertEqual(item["status"], "indexed")
            self.assertEqual(library.search("ferry")[0]["text"], text)
        for phase in ("upgrade", "restart", "restore"):
            with exclusive(cfg.root), serve(cfg) as (client, server):
                server.backend.agent = lambda s: MemoryAgent(
                    s, documents=Documents(s, embed)
                )
                token = (
                    client.post(
                        "sessions", json={"username": "bench", "password": password}
                    )
                    .raise_for_status()
                    .json()["token"]
                )
                client.headers["Authorization"] = "Bearer " + token
                url = "threads/trial/"
                record = client.get(url + "documents").raise_for_status().json()
                self.assertFalse(record["index_pending"])
                self.assertEqual(record["documents"][0]["version"], item["version"])
                result = (
                    client.post(
                        url + "turns",
                        json={"operation": phase, "prompt": "/search-docs ferry"},
                    )
                    .raise_for_status()
                    .json()
                )
                self.assertIn(text, result["answer"])
                self.assertEqual(result["routing"]["chroma_queries"], 1)
                self.assertEqual(result["routing"]["generation_calls"], 0)
                if phase == "restart":
                    resource = url + "documents/" + item["source_id"]
                    headers = {"If-Match": item["version"]}
                    self.assertEqual(
                        client.delete(resource, headers=headers).status_code, 403
                    )
                    headers["X-Confirm-Purge"] = item["source_id"]
                    self.assertEqual(
                        client.delete(resource, headers=headers).json()["status"],
                        "purged",
                    )
                    self.assertFalse(client.get(url + "documents").json()["documents"])
                    self.assertNotIn(text, client.get(url + "history").text)
            if phase == "upgrade":
                rollback = next((cfg.root / "backups").iterdir())
                self.assertEqual(check(rollback, "bench")["version"], 10)
                with exclusive(cfg.root):
                    backup(session, base / "saved")
            elif phase == "restart":
                cfg = Settings(root=base / "current")
                restore(base / "saved", cfg.root, "bench")
                self.assertFalse((cfg.root / "vectors").exists())

        target = base / "rollback"
        restore(rollback, target, "bench")
        with closing(sqlite3.connect(target / "chronicle.sqlite3")) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 10)
            self.assertIsNone(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='vector_state'"
                ).fetchone()
            )
        with exclusive(target), before_index():
            old = Documents(
                local_session(Settings(root=target), "trial"), embed, reference=True
            )
            self.assertEqual(old.search("ferry")[0]["text"], text)
            self.assertEqual(old.inventory()[0]["version"], item["version"])

    def test_partial_recall_and_no_answer(self):
        data = {
            "small": (["one", "two"], [("one", [0]), ("both", [0, 1]), ("none", [])])
        }
        with patch.object(deployed, "SETS", data):
            result = deployed.evaluate([[0], [1], [1]])
            self.assertEqual(result["recall_at_3"], 0.75)
            self.assertEqual(result["positive_questions"], 2)
            self.assertEqual(result["no_answer_errors"], [1, 1])
            with self.assertRaises(ValueError):
                deployed.evaluate([[0]])
        sample = deployed.summary([0.001, 0.002, 0.003])
        self.assertEqual(sample, {"n": 3, "p50_ms": 2, "p95_ms": 2.9})

    def test_cold_failure_exit(self):
        with (
            patch.object(
                deployed, "compare", side_effect=RuntimeError("synthetic path")
            ),
            redirect_stdout(StringIO()) as out,
        ):
            self.assertEqual(deployed.main(), 1)
        self.assertNotIn("synthetic path", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["status"], "incomplete")

    def test_reject_unmatched_vectors(self):
        from types import SimpleNamespace

        def child(*args, **kwargs):
            _, backend, stage = json.loads(kwargs["input"])
            data = (
                {}
                if stage == "build"
                else {
                    "answers": [[] for _, qs in deployed.SETS.values() for _ in qs],
                    "signature": backend,
                }
            )
            return SimpleNamespace(stdout=json.dumps(data), returncode=0)

        with (
            patch("src.evaluation.deployed.subprocess.run", side_effect=child),
            self.assertRaisesRegex(RuntimeError, "embedding mismatch"),
        ):
            deployed.compare()
