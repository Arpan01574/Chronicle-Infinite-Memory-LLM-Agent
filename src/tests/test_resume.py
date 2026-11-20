"""Clock, interruption, immutable selection and diagnostic controls."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.evaluation import evaluate, runner
from src.evaluation.dataset import corpus, plan
from src.evaluation.retrieval import fingerprint
from src.evaluation.run_state import once


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def tick(self, seconds):
        self.now += seconds


class Resume(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clock = Clock()
        self.data = corpus()
        self.enterContext(redirect_stdout(StringIO()))

    def run_plan(self, *, manifest=None, **extra):
        return runner.execute(
            self.data,
            manifest or plan(self.data),
            "offline",
            self.root,
            "stub",
            clock=self.clock,
            **extra,
        )

    def folder(self):
        return next(p for p in self.root.iterdir() if p.is_dir())

    def state(self):
        return runner.read(self.folder() / "progress.json")["state"]

    def test_setup_and_resume(self):
        def unavailable(*args):
            self.assertTrue((self.folder() / "selection.json").exists())
            self.clock.tick(2)
            raise TimeoutError("preflight")

        with (
            patch.object(runner, "runtime", side_effect=unavailable),
            self.assertRaises(TimeoutError),
        ):
            self.run_plan()
        self.assertEqual(self.state()["setup"], 2)
        folder, report = self.run_plan(resume=self.folder())
        self.assertEqual(report["progress"]["elapsed"], 2)
        self.assertEqual(report["progress"]["resumes"], 1)
        self.assertEqual(runner.rebuild(folder), report)

    def test_mid_turn_and_repeat(self):
        touched = []
        stop = True

        def program(item):
            nonlocal stop
            key = item["id"]

            def work(label):
                touched.append((key, label))
                self.clock.tick(1)
                return label

            once("lookup", lambda: work("lookup"))
            if key == "name.1" and stop:
                stop = False
                raise InterruptedError
            once("reply", lambda: work("reply"))
            return runner.fixture(item)

        with self.assertRaises(InterruptedError):
            self.run_plan(simulate=program)
        start = self.state()
        self.assertTrue(start["calls"])
        first = start["partial"][0]["operation"]
        folder, report = self.run_plan(simulate=program, resume=self.folder())
        self.assertEqual(report["progress"]["elapsed"], 22)
        self.assertEqual(len(touched), 22)
        self.assertEqual(len(set(touched)), 22)
        self.assertIn(first, [r["operation"] for r in report["rows"]])
        reference = self.run_plan()[1]
        for field in ("counts", "success", "routing", "checks", "retrieval"):
            self.assertEqual(report["summary"][field], reference["summary"][field])
        _, twice = self.run_plan(manifest=plan(self.data, repeats=2))
        self.assertEqual(len({r["operation"] for r in twice["rows"]}), 22)
        self.assertEqual(twice["summary"]["scenario_counts"]["passed"], 16)
        self.assertEqual(runner.rebuild(folder), report)

    def test_final_write_and_incompatible_resume(self):
        write = runner.write

        def failure(path, body):
            if path.name == "report.json":
                raise OSError
            write(path, body)

        with (
            patch.object(runner, "write", side_effect=failure),
            self.assertRaises(OSError),
        ):
            self.run_plan()
        folder = self.folder()
        self.assertEqual(self.state()["outstanding"], [])
        original = {
            p: p.read_bytes()
            for p in folder.glob("*.json")
            if p.name != "progress.json"
        }
        state_before = (folder / "progress.json").read_bytes()
        with (
            patch.object(runner, "runtime", return_value={"changed": True}),
            self.assertRaises(ValueError),
        ):
            self.run_plan(resume=folder)
        self.assertEqual(state_before, (folder / "progress.json").read_bytes())
        never = Mock(side_effect=AssertionError("ran twice"))
        self.run_plan(resume=folder, simulate=never)
        never.assert_not_called()
        self.assertEqual(original, {p: p.read_bytes() for p in original})
        payload = runner.read(folder / "progress.json")
        payload["state"]["elapsed"] = 0
        runner.write(folder / "progress.json", payload)
        with self.assertRaises(ValueError):
            runner.rebuild(folder)

    def test_overrun_and_setup_cap(self):
        manifest = plan(self.data, budget=12, seconds=1)
        calls = 0

        def slow(item):
            nonlocal calls
            calls += 1
            self.clock.tick(3 if calls == manifest["turns"] else 1)
            return runner.fixture(item)

        with self.assertRaises(TimeoutError):
            self.run_plan(manifest=manifest, simulate=slow)
        self.assertEqual(self.state()["status"], "overrun")
        self.assertGreater(self.state()["elapsed"], 12)
        self.assertTrue(self.state()["outstanding"])
        self.assertFalse((self.folder() / "report.json").exists())
        with self.assertRaises(TimeoutError):
            self.run_plan(manifest=manifest, simulate=slow, resume=self.folder())
        self.assertEqual(calls, manifest["turns"])

        def preflight(*args):
            self.clock.tick(12)
            return {}

        with (
            patch.object(runner, "runtime", side_effect=preflight),
            self.assertRaises(TimeoutError),
        ):
            self.run_plan(manifest=manifest, simulate=slow)
        self.assertEqual(calls, manifest["turns"])

    def test_commands(self):
        path = str(self.root)
        self.assertEqual(
            evaluate.main(["--plan", "--repeats", "2", "--output-dir", path]), 0
        )
        frozen = next(self.root.glob("plan-*.json"))
        for arm in ("reference", "candidate"):
            self.assertEqual(
                evaluate.main(
                    [
                        "--offline",
                        "--frozen-plan",
                        str(frozen),
                        "--arm",
                        arm,
                        "--output-dir",
                        path,
                    ]
                ),
                0,
            )
        a, b = [str(p) for p in self.root.iterdir() if p.is_dir()]
        self.assertEqual(
            evaluate.main(["--rebuild-from-saved", "--resume", a, "--compare", b]), 0
        )
        self.assertEqual(evaluate.main(["--offline", "--resume", a]), 0)
        body = runner.read(frozen)
        body["manifest"]["seed"] += 1
        runner.write(frozen, body)
        with self.assertRaises(ValueError):
            evaluate.frozen(self.data, frozen)

    def test_missed_retrieval_replays_only_one_failure(self):
        manifest = plan(self.data, "calibration")

        def missing(payload):
            files = []
            for i, body in enumerate(payload["files"]):
                files.append(
                    dict(
                        sha256=fingerprint(body),
                        version="v" + str(i),
                        name=f"source-{i:04d}.txt",
                        spans=[[1, 0, len(body), fingerprint(body)]],
                    )
                )
            call = dict(
                call=1,
                backend="chroma",
                score_unit="cosine_similarity",
                cutoff=0.42,
                raw=[["v0.0", 0.01]],
                windows=[],
                returned=[],
                retriever_calls=1,
                chroma_queries=1,
            )
            return dict(
                files=files,
                rows=[
                    dict(
                        answer="",
                        actions=[],
                        status="ok",
                        state={},
                        visible=[],
                        ms=2,
                        routing=dict(retriever_calls=1),
                        calls=[call],
                    )
                ],
            )

        with (
            patch("src.evaluation.retrieval.execute", side_effect=missing),
            patch.object(
                runner, "runtime", return_value=dict(backend="retrieval", model="stub")
            ),
        ):
            run, report = runner.execute(
                self.data, manifest, "retrieval", self.root, "stub"
            )
        self.assertFalse(runner.success(report))
        original = {p: p.read_bytes() for p in run.iterdir() if p.is_file()}
        with (
            patch("src.evaluation.retrieval.execute", side_effect=AssertionError),
            patch.object(runner, "runtime", side_effect=AssertionError),
        ):
            self.assertEqual(
                evaluate.main(["--replay-failure", "harbor.0", "--resume", str(run)]), 1
            )
            with self.assertRaises(ValueError):
                evaluate.main(["--replay-failure", "no-map.0", "--resume", str(run)])
        (target,) = self.root.glob("replay-*/diagnostic.json")
        self.assertEqual(runner.read(target)["provider_calls"], 0)
        self.assertFalse(runner.read(target)["promotable"])
        self.assertEqual(
            original, {p: p.read_bytes() for p in run.iterdir() if p.is_file()}
        )
