"""Isolated user state and explicit doubles. Keep private evaluation inputs outside the test process."""

import os
from contextlib import contextmanager
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[2]
NOTE = "The bellflower museum closes on Tuesdays."


@contextmanager
def vector_workspace():
    """Wait for Windows to release the temporary native database handle."""
    folder = tempfile.TemporaryDirectory()
    try:
        yield Path(folder.name)
    finally:
        deadline = time.monotonic() + 2
        while True:
            try:
                folder.cleanup()
                break
            except PermissionError as exc:
                if (
                    getattr(exc, "winerror", None) != 32
                    or Path(exc.filename or "").name != "chroma.sqlite3"
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.025)


def transport_clock(case):
    """Start the short deadline when the transport actually sees a request."""
    clock = case.enterContext(patch("src.agent.control.time", wraps=time))

    def arm(work):
        offset = work.deadline - time.monotonic() - 0.3
        clock.monotonic.side_effect = lambda: time.monotonic() + offset

    return arm


class Sandbox(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(
            patch.dict(
                os.environ,
                CHRONICLE_HOME=str(self.root),
                HF_HUB_OFFLINE="1",
                ANONYMIZED_TELEMETRY="False",
                CHRONICLE_ONLINE="0",
            )
        )
        self.model = Mock(return_value="A short reply")
        self.search = Mock(return_value=["Fictional search result"])
        self.clock = Mock(return_value="2026-01-01T00:00:00Z")
        # Windows asyncio creates its wakeup socket on loopback. The inherited
        # audit hook still prevents all external connections for these tests.
        if self._testMethodName not in {
            "test_cancel",
            "test_four_waits",
            "test_transport_stop",
            "test_cli",
        }:
            self.enterContext(
                patch(
                    "socket.socket.connect",
                    side_effect=AssertionError("Unexpected network"),
                )
            )
        self.db = self.root / "test.sqlite"
        sqlite3.connect(self.db).close()

        import builtins
        import io

        original = builtins.open

        def guarded(name, mode="r", *args, **kwargs):
            if not isinstance(name, int):
                path = Path(name).resolve()
                if (
                    path.is_relative_to(PROJECT / "data")
                    or path == PROJECT / "src/evaluation/prompt.py"
                ):
                    raise AssertionError("Personal store access")
                if any(c in mode for c in "wax+") and not path.is_relative_to(
                    self.root
                ):
                    raise AssertionError("Unexpected output")
            return original(name, mode, *args, **kwargs)

        self.enterContext(patch.object(builtins, "open", guarded))
        self.enterContext(patch.object(io, "open", guarded))
