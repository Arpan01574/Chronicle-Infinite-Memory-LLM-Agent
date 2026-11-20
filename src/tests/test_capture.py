"""Synthetic browser packets only. No browser, weights or provider required."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.evaluation import capture as c, runner
from src.evaluation.dataset import digest
from src.evaluation.import_capture import import_run
from src.evaluation.publication import approved
from src.evaluation.rehearse import probe


def example(run):
    source = version = None
    mode = "General Assistant"
    profile = "concise"
    records = []
    for i, step in enumerate(c.STEPS):
        key = step.key
        mid, work, policy = [c.opaque(i, x) for x in ("mid", "work", "policy")]
        opened, closed = c.offsets(i)
        event = c.bind(run, key, mid, work, policy, opened, closed)
        retrieval = int(
            key in ("brief", "direct", "choice", "vendor", "revision", "technical")
        )
        generation = (
            2
            if key in ("choice", "allocation")
            else int(key in ("brief", "revision", "technical", "code", "explain"))
        )
        attachment = None
        if step.upload:
            source = c.opaque("source")
            version = c.opaque(key)
            attachment = dict(
                work=work,
                policy=policy,
                id=c.opaque(run, key, mid, policy, work, version),
            )
        if key == "remove":
            source = version = None
        if key in ("coder", "teacher", "general"):
            mode = step.marker
        if key == "edit":
            profile = "short"
        if key == "forget":
            profile = "none"
        action = c.expected_action(key)
        records.append(
            dict(
                run=run,
                id=event,
                key=key,
                shot=step.shot,
                role=step.role,
                mid=mid,
                work=work,
                policy=policy,
                thread=c.opaque("thread", i > 0),
                process=c.opaque("pid", i > 0),
                decision="denied" if key == "denial" else "allowed",
                mode=mode,
                opened=opened,
                closed=closed,
                visible=True,
                profile=profile,
                source=source,
                version=version,
                upload=bool(step.upload),
                attachment=attachment,
                download=key == "export",
                outcome=digest(step.marker),
                reply=c.opaque(i),
                status="denied"
                if key == "denial"
                else "indexed"
                if key == "replace"
                else "ok",
                actions=[action[0]] if action else [],
                arguments=[action[1]] if action else [],
                citations=[version + ".0"] if retrieval and key != "vendor" else [],
                chroma=retrieval,
                retrieval=[c.opaque(event, "retrieval", j) for j in range(retrieval)],
                generation=[
                    c.opaque(event, "generation", j) for j in range(generation)
                ],
            )
        )
    return records


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self.run = c.opaque("synthetic")
        self.records = example(self.run)

    def test_swaps_and_missing(self):
        rows = self.records
        c.check_steps(self.run, rows)
        for bad in (rows[:-1], rows[::-1], rows[:1] + rows):
            with self.assertRaises(ValueError):
                c.check_steps(self.run, bad)
        for i, key, value in [
            (0, "work", rows[1]["work"]),
            (1, "process", rows[0]["process"]),
            (3, "opened", 5),
            (4, "mode", "Teacher Mode"),
            (4, "retrieval", rows[3]["retrieval"]),
            (4, "arguments", [dict(query="unreviewed")]),
            (3, "generation", rows[4]["generation"]),
            (5, "closed", rows[5]["closed"] + 1),
            (6, "outcome", digest("wrong")),
            (8, "decision", "allowed"),
            (10, "token", "unexpected"),
            (15, "citations", rows[2]["citations"]),
            (17, "download", False),
            (19, "profile", "short"),
            (22, "version", rows[2]["version"]),
        ]:
            bad = deepcopy(rows)
            bad[i][key] = value
            with self.subTest(i=i, key=key), self.assertRaises(ValueError):
                c.check_steps(self.run, bad)

    def test_import_once(self):
        plan = c.design()
        self.assertEqual(
            plan["samples"][c.PDF]["normalized"],
            plan["samples"]["project-aurora.md"]["normalized"],
        )
        run = self.run
        frozen = dict(run=run, plan=plan, checksum=digest([run, plan]))
        probes = [
            probe(run, k, t, digest(k), n)
            for k, t, n in [
                ("flush", "committed", 3),
                ("delayed", "source-verified", 2),
                ("opener", "source-verified", 2),
                ("later", "cited-page-2", 2),
                ("nested", "terminal-checked", 5),
            ]
        ]
        data = dict(
            run=run,
            plan=frozen["checksum"],
            steps=self.records,
            research=probes,
            elapsed_ms=300,
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("src.agent.llm.generate", side_effect=AssertionError),
            patch("src.core.health.model_identity", side_effect=AssertionError),
        ):
            folder = Path(temp)
            runner.write(folder / "plan.json", frozen)
            runner.write(folder / "events.json", dict(data=data, checksum=digest(data)))
            report = import_run(folder)
            self.assertTrue(runner.success(report))
            self.assertEqual(len(report["rows"]), 2)
            self.assertEqual(report["usage"]["generation_calls"], 0)
            with self.assertRaises(ValueError):
                approved(report)

            def stamps():
                return {p: p.stat().st_mtime_ns for p in folder.rglob("*")}

            before = stamps()
            self.assertEqual(report, import_run(folder))
            self.assertEqual(stamps(), before)
            for key in ("source", "mode", "samples"):
                bad = deepcopy(plan)
                if key == "samples":
                    bad[key][c.PDF]["version"] = "AUR-17"
                else:
                    bad[key] = "other"
                runner.write(
                    folder / "plan.json",
                    dict(run=run, plan=bad, checksum=digest([run, bad])),
                )
                with self.assertRaises(ValueError):
                    import_run(folder)
            runner.write(folder / "plan.json", frozen)
            data["research"][-1]["calls"] = 2
            runner.write(folder / "events.json", dict(data=data, checksum=digest(data)))
            with self.assertRaises(ValueError):
                runner.rebuild(report.folder)
