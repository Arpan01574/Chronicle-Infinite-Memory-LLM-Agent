import copy
from pathlib import Path
import tempfile
import unittest

from src.evaluation.dataset import corpus, plan, scenario, turn
from src.evaluation.runner import execute, read, rebuild, write, success
from src.evaluation.publication import approved
from src.evaluation.metrics import compare
from src.evaluation.charts import draw


class Integrity(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        data = corpus()
        self.args = (data, plan(data), "offline", self.base, "stub")
        self.folder, self.report = execute(*self.args)

    def test_mode_switch_and_edits(self):
        for edit in (
            lambda r: r.update(mode="live"),
            lambda r: r["rows"][0].update(answer=r["rows"][0]["answer"] + "."),
            lambda r: r["rows"].reverse(),
            lambda r: r["manifest"]["ids"].append("phantom"),
            lambda r: r["manifest"]["ids"].reverse(),
            lambda r: r["manifest"].update(limit=11),
            lambda r: r["runtime"].update(model="stranger"),
        ):
            altered = copy.deepcopy(self.report)
            edit(altered)
            write(self.folder / "report.json", altered)
            with self.assertRaises(ValueError):
                rebuild(self.folder)
            with self.assertRaises(ValueError):
                approved(altered)
            with self.assertRaises(ValueError):
                draw(altered, self.folder)
            with self.assertRaises(ValueError):
                compare(self.report, altered)
            with self.assertRaises(ValueError):
                execute(*self.args, resume=self.folder)
            self.assertEqual(read(self.folder / "report.json"), altered)

    def test_checkpoints(self):
        other, _ = execute(*self.args)
        key = self.report["manifest"]["ids"][0]
        file = self.folder / (key + ".json")
        before = file.read_bytes()
        file.write_bytes((other / file.name).read_bytes())
        with self.assertRaises(ValueError):
            rebuild(self.folder)
        file.unlink()
        with self.assertRaises(ValueError):
            execute(*self.args, resume=self.folder)
        file.write_bytes(before)
        self.assertEqual(rebuild(self.folder), self.report)
        cfg = read(self.folder / "plan.json")
        cfg["model"] = "other"
        write(self.folder / "plan.json", cfg)
        with self.assertRaises(ValueError):
            rebuild(self.folder)

    def test_small_large(self):
        for n in (1, 200):
            data = [
                scenario(
                    "story",
                    "development",
                    "Coding",
                    *[turn(f"example {i}", "ok") for i in range(n)],
                ),
                scenario("check", "calibration", "Math", turn("compute", "42")),
                scenario("other", "test", "Memory", turn("question", "yes")),
            ]
            folder, report = execute(data, plan(data), "offline", self.base, "stub")
            self.assertEqual(rebuild(folder, data=data), report)
            self.assertEqual(report["summary"]["counts"]["passed"], n)

    def test_miss_cannot_pass(self):
        summary = {
            "counts": {
                "errors": 0,
                "ungraded": 1,
                "passed": 0,
                "failed": 0,
                "planned": 1,
            },
            "retrieval": {"one": {"returned": {"complete": 0}}},
        }
        self.assertFalse(success(dict(mode="retrieval", summary=summary)))
