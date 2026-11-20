"""Counterexamples to exact string and tool-name scoring."""

from copy import deepcopy
import unittest

from src.evaluation.dataset import corpus, plan, turn
from src.evaluation.runner import fixture, story_rows
from src.evaluation import metrics


class Grading(unittest.TestCase):
    def test_current_citation_and_claim(self):
        from src.evaluation.dataset import ALLOWED, SOURCES, SUPPORT
        from src.evaluation.retrieval import fingerprint
        from src.retrieval.evidence import cite

        case = next(s for s in corpus() if s["id"] == "harbor")["turns"][0]
        docs = list(ALLOWED["calibration"])
        files = []
        for i, key in enumerate(docs):
            text = SOURCES[key]
            files.append(
                dict(
                    name=f"source-{i:04d}.txt",
                    version=f"v{i}",
                    sha256=fingerprint(text),
                    spans=[[1, 0, len(text), fingerprint(text)]],
                )
            )
        hit = dict(source=files[0]["name"], version="v0", page=1, position=0)
        row = dict(
            fixture(case),
            files=files,
            documents=docs,
            visible=["v0.0", "v2.0"],
            citations=["v0.0"],
            answer=cite(SUPPORT["harbor"], hit),
        )
        self.assertEqual(metrics.grade(case, row), "passed")
        from src.evaluation.quality import answers

        def review(**changes):
            return answers([metrics.assess(case, dict(row, **changes))])

        self.assertEqual(review()["extractive_faithfulness"], 1)
        stale = review(visible=["v2.0"])
        self.assertEqual(stale["unsupported_quote_rate"], 1)
        wrong = review(answer=cite("Harbor library opens at dawn.", hit))
        self.assertEqual(wrong["extractive_faithfulness"], 0)
        other = dict(hit, source=files[2]["name"], version="v2")
        irrelevant = review(citations=["v2.0"], answer=cite(SOURCES[docs[2]], other))
        self.assertEqual(irrelevant["extractive_faithfulness"], 1)
        self.assertEqual(irrelevant["document_accuracy"], 0)
        refused = review(citations=[], answer="No evidence", support="unsupported")
        self.assertIsNone(refused["extractive_faithfulness"])
        self.assertEqual(refused["over_refusal_rate"], 1)
        for wrong in [
            dict(citations=["old.0"]),
            dict(answer=cite("Harbor library opens at dawn.", hit)),
            dict(visible=["v2.0"]),
            dict(answer=cite(SUPPORT["harbor"], dict(hit, version="old"))),
        ]:
            self.assertEqual(metrics.grade(case, dict(row, **wrong)), "failed")
        row["files"][0]["version"] = "new"
        self.assertEqual(metrics.grade(case, row), "failed")

    def test_multiple_steps_and_unavailable(self):
        case = turn(
            "Read both",
            "ok",
            tool="primary",
            alternatives=[[dict(tool="first", args={}), dict(tool="second", args={})]],
        )
        row = dict(
            fixture(case),
            actions=[
                dict(tool=name, completed=True, args={}) for name in ("first", "second")
            ],
        )
        self.assertEqual(metrics.grade(case, row), "passed")
        row["actions"].reverse()
        self.assertFalse(metrics.assess(case, row)["order"])
        self.assertEqual(metrics.grade(case, row), "failed")
        self.assertEqual(
            metrics.grade(case, dict(row, status="unavailable")), "ungraded"
        )

    def test_route_and_effect(self):
        case = next(s for s in corpus() if s["id"] == "area")["turns"][0]
        row = fixture(case)
        row["actions"][0]["args"] = {"expression": "6 * 14"}
        self.assertEqual(metrics.grade(case, row), "failed")
        row["actions"][0]["args"] = {"expression": " 12  * 7 "}
        self.assertEqual(metrics.grade(case, row), "passed")
        case["alternatives"] = [[{"tool": "calculate", "args": {"value": "area"}}]]
        row["actions"] = [
            dict(tool="calculate", completed=True, args={"value": "area"})
        ]
        self.assertEqual(metrics.grade(case, row), "passed")
        decision = metrics.assess(case, row)
        self.assertFalse(decision["exact_tool"])
        self.assertTrue(decision["route"])
        row["actions"].append(dict(tool="read", args={}, completed=True))
        self.assertEqual(metrics.grade(case, row), "failed")
        case["budget"] = 0
        self.assertFalse(metrics.assess(case, row)["budget"])
        edit = next(s for s in corpus() if s["id"] == "name")["turns"][0]
        saved = fixture(edit)
        saved["state"] = {}
        self.assertFalse(metrics.assess(edit, saved)["effect"])
        self.assertEqual(metrics.grade(edit, saved), "failed")

    def test_citations(self):
        case = next(s for s in corpus() if s["id"] == "lark")["turns"][0]
        row = fixture(case)
        for stage in ("raw", "returned", "used"):
            row[stage].append("lark-office")
        self.assertEqual(metrics.grade(case, row), "passed")
        for field, value in [
            ("citations", ["fake"]),
            ("citations", []),
            ("used", []),
            ("answer", "I don't know."),
            ("answer", "dock eight or dock nine"),
        ]:
            self.assertEqual(metrics.grade(case, dict(row, **{field: value})), "failed")
        self.assertEqual(metrics.assess(case, row)["citation_precision"], 1)
        self.assertTrue(
            metrics.assess(case, dict(row, answer="I don't know."))[
                "unnecessary_refusal"
            ]
        )

    def test_facts_and_units(self):
        case = turn(
            "How far?", "12 km", facts=["12"], units=["km"], forbidden=["15 km"]
        )
        for text, expected in [
            ("12 km", "passed"),
            ("12 mi", "failed"),
            ("112 km", "failed"),
            ("12 km and 15 km", "failed"),
            ("not 12 km", "failed"),
        ]:
            self.assertEqual(
                metrics.grade(case, dict(fixture(case), answer=text)), expected
            )
        abstain = turn("Unknown", "No evidence", gold=[])
        self.assertEqual(metrics.grade(abstain, fixture(abstain)), "passed")
        self.assertEqual(
            metrics.grade(abstain, dict(fixture(abstain), answer="Guess")), "failed"
        )


class Counts(unittest.TestCase):
    def test_incompatible_stages(self):
        next(row for row in self.rows if row["id"] == "lark.0")["raw"] = []
        with self.assertRaises(ValueError):
            metrics.summarize(self.manifest, self.rows, self.data)

    def test_retrieval_comparison(self):
        def report(ids):
            return dict(
                mode="retrieval",
                manifest=dict(ids=["item"]),
                summary=dict(
                    trials=[
                        dict(family="group", trial=1, scenario="item", success=None)
                    ],
                    retrieval={
                        "item.0": dict(returned=metrics.retrieval(["A"], ids, 3))
                    },
                ),
            )

        delta = metrics.compare(report([]), report(["A"]))
        self.assertEqual(
            (delta["wins"], delta["delta"], delta["inference"]), (1, 1, "inconclusive")
        )
        with self.assertRaises(ValueError):
            metrics.compare(report([]), dict(report(["A"]), mode="live"))

    def setUp(self):
        self.data = corpus()
        self.manifest = plan(self.data)
        self.rows = [
            r
            for s in self.data
            if s["split"] == "development"
            for r in story_rows(s, "offline", None, None)
        ]

    def test_denominators(self):
        selected = {r["id"]: r for r in self.rows}
        for i, r in enumerate(self.rows):
            r["ms"] = i * 10
        selected["name.0"]["actions"] = []
        selected["tuple.0"]["actions"] = [dict(tool="run", completed=True, args={})]
        summary = metrics.summarize(self.manifest, self.rows, self.data)
        self.assertEqual(summary["routing"], dict(tp=3, tn=6, fp=1, fn=1))
        self.assertEqual(
            (summary["precision"], summary["recall"], summary["f1"]), (0.75, 0.75, 0.75)
        )
        self.assertEqual((summary["p50"], summary["p95"]), (50, 95))
        self.assertEqual(summary["scenario_counts"]["passed"], 6)
        self.assertEqual(summary["scenario_counts"]["planned"], 8)
        for key, status in [
            ("capital", "timeout"),
            ("note", "cancelled"),
            ("root", "unavailable"),
            ("area", "offline"),
        ]:
            selected[key + ".0"]["status"] = status
        summary = metrics.summarize(self.manifest, self.rows, self.data)
        counts = summary["scenario_counts"]
        self.assertEqual(
            (
                counts["timeout"],
                counts["cancelled"],
                counts["unavailable"],
                counts["errors"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(
            (counts["attempted"], counts["graded"], counts["passed"]), (7, 4, 2)
        )
        self.assertIsNone(summary["success"]["root"])
        self.assertEqual(summary["slices"]["World QA"]["timeout"], 1)
        from src.evaluation.scorecard import scorecard

        report = scorecard(
            dict(
                summary=summary,
                mode="offline",
                manifest=self.manifest,
                revision="test",
                usage={},
            )
        )
        self.assertEqual(report["routing_scored"], len(self.rows) - 4)
        self.assertEqual(report["routing_matrix"], summary["routing"])
        for key in ("precision", "recall", "f1"):
            self.assertEqual(report["routing_" + key], summary[key])
        self.assertIsNone(report["repeat_reliability"])

    def test_repeated_trials(self):
        repeated = [dict(r, trial=2) for r in deepcopy(self.rows)]
        repeated[0]["answer"] = "wrong"
        manifest = dict(self.manifest, repeats=2, turns=len(self.rows) * 2)
        report = metrics.summarize(manifest, self.rows + repeated, self.data)
        self.assertEqual(report["scenario_counts"]["planned"], 16)
        self.assertEqual(report["scenario_counts"]["passed"], 15)
        self.assertEqual(report["repeat_reliability"], {"all_passed": 7, "planned": 8})
        from src.evaluation.scorecard import scorecard

        trial = dict(
            mode="offline", manifest=manifest, summary=report, revision="test", usage={}
        )
        self.assertEqual(
            scorecard(trial)["repeat_reliability"],
            {"all_passed": 7, "planned": 8, "trials_per_scenario": 2},
        )
        self.assertIsNone(
            scorecard(dict(trial, mode="retrieval"))["repeat_reliability"]
        )
        with self.assertRaises(ValueError):
            metrics.summarize(manifest, self.rows + self.rows, self.data)
        a = dict(mode="offline", manifest=manifest, summary=report)
        b = deepcopy(a)
        self.assertEqual(metrics.compare(a, b)["pairs"], 16)
        b["summary"]["trials"][0]["family"] = "wrong"
        with self.assertRaises(ValueError):
            metrics.compare(a, b)
