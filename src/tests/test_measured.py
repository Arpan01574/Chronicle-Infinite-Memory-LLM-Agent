"""Tamper and replay controls for the private, measured capture route."""

import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from src.evaluation import capture, measured, runner
from src.evaluation.dataset import digest


class Measured(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = root / "controlled"
        run = uuid4().hex
        self.plan = measured.design(run, {"provider": "scripted-http"}, rehearsal=True)
        measured.freeze(self.folder, self.plan)
        self.rows = []
        version = source = None
        keys = [s.key for s in measured.STEPS] + list(measured.PROBES)
        for i, key in enumerate(keys):
            mid, work, policy = [uuid4().hex for _ in range(3)]
            start = i * 100
            end = start + 75
            row = dict(
                key=key,
                mid=mid,
                work=work,
                policy=policy,
                run=run,
                opened=start,
                closed=end,
                id=capture.bind(run, key, mid, work, policy, start, end),
                calls=[],
            )
            if i < len(measured.STEPS):
                step = measured.STEPS[i]
                if step.upload:
                    source = source or uuid4().hex
                    version = uuid4().hex
                if key == "remove":
                    source = version = None
                data = b"\x89PNG\r\n\x1a\n" + key.encode()
                name = measured.folder_frame_name(key)
                (self.folder / name).write_bytes(data)
                action = (
                    capture.expected_action(key) if key in ("prefer", "calc") else None
                )
                row.update(
                    frame=name,
                    frame_hash=sha256(data).hexdigest(),
                    shot=step.shot,
                    prompt=step.prompt,
                    answer=step.marker,
                    visible=True,
                    source=source,
                    version=version,
                    upload=self.plan["samples"][step.upload]["sha256"]
                    if step.upload
                    else None,
                    process=capture.opaque(
                        run, "phase", int(i > 0) + int(i >= keys.index("updated"))
                    ),
                    thread=capture.opaque(run, "thread", i == 0),
                    status="ok",
                    receipt="ok",
                    decision="allowed",
                    actions=[dict(tool=action[0], args=action[1], completed=True)]
                    if action
                    else [],
                    state={"preferences": ["concise answers"]},
                    routing=dict(
                        generation_calls=0, retriever_calls=0, chroma_queries=0
                    ),
                    citations=[],
                    evidence=[],
                    download="b" * 64 if key == "export" else None,
                )
            else:
                row.update(
                    status="failed", observations=dict(reason="negative control")
                )
            self.rows.append(row)
        self.save(self.rows)

    def save(self, rows):
        previous = digest(self.plan)
        for row in rows:
            entry = measured.seal(previous, row)
            runner.write(self.folder / f"event-{row['key']}.json", entry)
            previous = entry["checksum"]
        finish = dict(run=self.plan["run"], elapsed_ms=len(rows) * 100, calls=0)
        runner.write(self.folder / "finish.json", measured.seal(previous, finish))

    def test_diagnostic_preserves_failures(self):
        self.assertEqual(len({r["key"] for r in self.rows}), len(self.rows))
        self.rows[0]["state"] = {}
        self.save(self.rows)
        result = measured.import_run(self.folder)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["probes"]["opener"], "failed")
        self.assertEqual(result["label"], "Timed rehearsal")
        self.assertEqual(result, measured.import_run(self.folder))

    def test_invalid_journal_and_frame(self):
        for delta in (
            dict(opened=1000),
            dict(prompt="swapped"),
            dict(visible=False),
            dict(frame_hash="0" * 64),
            dict(receipt="failed"),
            dict(citations=["retired.0"]),
            dict(work=self.rows[1]["work"]),
            dict(process=self.rows[1]["process"]),
        ):
            with self.subTest(fields=list(delta)):
                rows = deepcopy(self.rows)
                rows[0].update(delta)
                self.save(rows)
                with self.assertRaises(ValueError):
                    measured.import_run(self.folder)
        self.assertFalse((self.folder / "diagnostic.json").exists())
        self.save(self.rows)
        self.assertEqual(measured.import_run(self.folder)["passed"], 2)
        (self.folder / "event-working.json").unlink()
        with self.assertRaises(ValueError):
            measured.import_run(self.folder)
