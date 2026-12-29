"""Verify provenance from a synthetic export without reading personal files."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.evaluation.dataset import corpus, plan
from src.evaluation.runner import execute
from src.core.config import PROJECT


class Identity(unittest.TestCase):
    def test_temporary_store_cleanup_preserves_private_store_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            self.assertEqual(workspace, workspace.resolve(strict=True))
            for name in ("uploads", "data", ".chainlit"):
                (workspace / name).mkdir()
                # POSIX cleanup emits just this basename, even with dir_fd.
                sys.audit("open", name, None, os.O_RDONLY)
                with self.assertRaisesRegex(AssertionError, "Private store access"):
                    sys.audit("open", str(PROJECT / name), None, os.O_RDONLY)

    def test_inventory_excludes_local_state(self):
        from src.evaluation.provenance import files

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = root / "src/tests/release-files.txt"
            manifest.parent.mkdir(parents=True)
            for name in (
                "uploads/note.md",
                "user_downloads/report.pdf",
                "exports/ticket.txt",
                "runs/example.json",
                "src/evaluation/results/old.json",
                "src/evaluation/results/old.py",
                "src/ui/assets/extra.py",
                "src/evaluation/prompt.py",
                "data/verification_results.json",
                ".venv-local/start.py",
                "src/owner.sqlite3",
                "src/tests/.files/private.py",
                ".env.local",
            ):
                with self.subTest(name=name):
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("synthetic", encoding="utf8")
                    manifest.write_text(name, encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "Invalid release entry"):
                        list(files(root))

    def test_ui_child_on_project_only_import_path(self):
        # The UI launcher intentionally discards the caller's PYTHONPATH.
        private = str(PROJECT / "data/chronicle.sqlite3")
        for event, expected in (
            ("'socket.connect', None, ('192.0.2.1', 443)", b"Unexpected network"),
            (f"'open', {private!r}", b"Private store access"),
        ):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as cwd:
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", f"import sys; sys.audit({event})"],
                    env=dict(os.environ, PYTHONPATH=str(PROJECT)),
                    cwd=cwd,
                    capture_output=True,
                    timeout=15,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(expected, proc.stderr)

    def test_network_denied_in_parent_and_child(self):
        # Exercise the audit events without making an actual network request.
        with self.assertRaisesRegex(AssertionError, "Unexpected network"):
            sys.audit("socket.getaddrinfo", "example.invalid", 443, 0, 0, 0)
        with self.assertRaisesRegex(AssertionError, "Unexpected network"):
            sys.audit("socket.sendto", None, ("192.0.2.1", 443))
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; sys.audit('socket.connect',None,('192.0.2.1',443))",
            ],
            capture_output=True,
            timeout=15,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"Unexpected network", proc.stderr)

    def test_private_file_is_never_opened(self):
        original = Path.read_text

        def guarded(path, *args, **kwargs):
            if path.name == "prompt.py" and path.parent.name == "evaluation":
                raise AssertionError("Private sentinel was opened")
            return original(path, *args, **kwargs)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(Path, "read_text", guarded),
        ):
            execute(corpus(), plan(corpus()), "offline", Path(d), "unused")

    def test_identity_and_resume(self):
        from src.evaluation.provenance import export, revision

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            copy = base / "copy"
            export(copy, documentation=False)
            ignored = copy / "src/evaluation/prompt.py"
            self.assertFalse(ignored.exists())
            identity = revision(copy)
            ignored.write_text("unrelated", encoding="utf8")
            self.assertEqual(identity, revision(copy))
            with patch("src.core.config.PROJECT", copy):
                data = corpus()
                args = data, plan(data), "offline", base, "unused"
                folder, _ = execute(*args)
                ignored.write_text("changed", encoding="utf8")
                execute(*args, resume=folder)
                for name in (
                    "src/storage/schema.sql",
                    "src/__init__.py",
                    "src/evaluation/__init__.py",
                    "src/agent/prompt.py",
                ):
                    path = copy / name
                    old = path.read_bytes()
                    path.write_bytes(old + b"\n")
                    self.assertNotEqual(identity, revision(copy), name)
                    with self.assertRaisesRegex(ValueError, "Incompatible"):
                        execute(*args, resume=folder)
                    path.write_bytes(old)

    def test_private_access_in_child(self):
        for name in (
            "src/evaluation/prompt.py",
            "data/chronicle.sqlite3",
            ".files/example",
        ):
            code = (
                f"from pathlib import Path; Path({str(PROJECT / name)!r}).read_bytes()"
            )
            p = subprocess.run(
                [sys.executable, "-B", "-c", code],
                capture_output=True,
                env=os.environ.copy(),
                timeout=15,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(b"Private store access", p.stderr)
