import unittest
from src.evaluation.dataset import corpus, inventory, plan


class Evaluation(unittest.TestCase):
    def test_context_ranks_and_empty_denominators(self):
        from src.evaluation.metrics import retrieval
        from src.evaluation.quality import ranking

        hit = retrieval(["a", "b"], ["a", "a", "b"], 3)
        self.assertAlmostEqual(hit["ap"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(hit["ndcg"], 1.5 / (1 + 1 / 1.584962500721156))
        self.assertEqual(hit["duplicates"], 1)
        missed = retrieval(["b"], [], 3)
        self.assertEqual(missed["ap"], 0)
        self.assertEqual(missed["ndcg"], 0)
        result = ranking([hit, missed, None, retrieval([], ["c"], 3)])
        self.assertEqual(result["context_precision"], 1)
        self.assertEqual(result["precision_queries"], 1)
        self.assertEqual(result["context_recall"], 0.5)
        self.assertEqual(result["context_f1"], 0.5)
        self.assertIsNone(ranking([])["context_f1"])
        partial = retrieval(["a", "b"], ["a", "x", "x"], 3)
        self.assertEqual(partial["context_f1"], 0.5)
        self.assertAlmostEqual(retrieval(["a"], ["a", "b"], 3)["context_f1"], 2 / 3)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["false_retrieval_rate"], 1)
        self.assertIsNone(ranking([])["context_recall"])

    def test_provider_accounting(self):
        from src.evaluation.quality import generation

        requests = [
            dict(input=13, output=15, duration_ns=dict(eval=1_500_000_000)),
            dict(input=2, output=3, duration_ns=dict(eval=0)),
            dict(input=3, output=3, duration_ns=dict(eval=500_000_000), truncated=True),
            dict(reason="fixture"),
        ]
        stats = generation([dict(diagnostics=dict(requests=requests))])
        self.assertEqual(stats["output_tokens"], 21)
        self.assertEqual(stats["decode_tokens_per_second"], 9)
        self.assertEqual(stats["timed_samples"], 2)
        self.assertEqual(stats["truncations"], 1)
        self.assertIsNone(generation([])["output_tokens"])
        requests[0]["output"] = -1
        with self.assertRaises(ValueError):
            generation([dict(diagnostics=dict(requests=requests))])

    def test_ragas_inputs_and_parity(self):
        from src.evaluation.metrics import STAGES
        from src.evaluation.scorecard import samples, crosscheck
        from src.evaluation.runner import fixture

        rows = [
            dict(fixture(t), id=t["id"], status="retrieved")
            for s in corpus()
            if s["split"] == "calibration"
            for t in s["turns"]
        ]
        report = dict(mode="retrieval", rows=rows, summary={"context_at_k": {"k": 3}})
        payload = samples(report)
        self.assertEqual(len(payload["rankings"]), 2)
        self.assertEqual(payload["answers"], [])
        self.assertEqual(set(payload["rankings"][0]), {"reference", *STAGES})
        for mode in ("offline", "retrieval", "browser"):
            with self.assertRaises(ValueError):
                samples(dict(report, mode=mode), judge=True)
        reference = {
            k: dict(
                context_precision=None,
                precision_queries=0,
                context_recall=0.5,
                answerable=2,
            )
            for k in STAGES
        }
        actual = {
            k: dict(precision=dict(mean=None, count=0), recall=dict(mean=0.5, count=2))
            for k in STAGES
        }
        crosscheck(reference, actual)
        actual["used"]["recall"]["count"] = 1
        with self.assertRaises(ValueError):
            crosscheck(reference, actual)

    def test_false_answers_and_refusals(self):
        from src.evaluation.grading import assess
        from src.evaluation.runner import fixture
        from src.evaluation.quality import answers

        case = next(s for s in corpus() if s["id"] == "absent")["turns"][0]
        valid = fixture(case)
        wrong = dict(valid, answer="A fictional car")
        score = answers([assess(case, valid), assess(case, wrong)])
        self.assertEqual(score["false_answer_rate"], 0.5)
        self.assertEqual(score["abstention_accuracy"], 0.5)
        self.assertIsNone(score["over_refusal_rate"])
        self.assertIsNone(score["extractive_faithfulness"])

    def test_inventory(self):
        data = corpus()
        self.assertEqual(inventory(data), inventory(corpus()))
        for rows in [[], data[:-4], data + [data[0]]]:
            with self.assertRaises(ValueError):
                inventory(rows)
        for field in ("family", "id"):
            data = corpus()
            data[-1][field] = data[0][field]
            with self.assertRaises(ValueError):
                inventory(data)
        data = corpus()
        data[-1]["turns"][0]["question"] = data[0]["turns"][0]["question"] + "!"
        with self.assertRaises(ValueError):
            inventory(data)
        data = corpus()
        data[-1]["turns"][0]["gold"] = ["unknown"]
        with self.assertRaises(ValueError):
            inventory(data)

    def test_plan(self):
        data = corpus()
        first = plan(data)
        self.assertEqual(first, plan(corpus()))
        self.assertTrue(
            any(plan(data, seed=i)["ids"] != first["ids"] for i in range(8))
        )
        self.assertEqual(plan(data, limit=first["turns"])["turns"], first["turns"])
        self.assertEqual(plan(data, budget=99999)["ids"], first["ids"])
        self.assertNotIn("name", plan(data, budget=90)["ids"])
        for kwargs in [dict(limit=999), dict(limit=0), dict(budget=1)]:
            with self.assertRaises(ValueError):
                plan(data, **kwargs)

    def test_intersection(self):
        from src.evaluation.metrics import retrieval

        for ranked, recall, precision, rr in [
            ("XAY", 0.5, 1 / 3, 0.5),
            ("AAB", 1, 2 / 3, 1),
            ("A", 0.5, 1 / 3, 1),
            ("", 0, 0, 0),
        ]:
            r = retrieval("AB", ranked, 3)
            self.assertEqual(
                (r["recall"], r["precision"], r["rr"]), (recall, precision, rr)
            )
        self.assertIsNone(retrieval([], None, 3))
        self.assertEqual(retrieval([], ["wrong"], 3), {"false_retrieval": 1})
        self.assertEqual(
            retrieval(["owner2-v2"], ["owner1-v2", "owner2-v1"], 3)["recall"], 0
        )

    def test_outages_and_empty_answers_fail(self):
        from src.evaluation.metrics import grade
        from src.evaluation.dataset import turn
        import json

        case = turn("compute", "42", "evaluate_math_expression")
        row = dict(
            answer="42", status="ok", actions=[dict(tool=case["tool"], completed=True)]
        )
        self.assertEqual(grade(case, row), "passed")
        for change in [
            dict(status="offline"),
            dict(answer=""),
            dict(answer="4" + "2" * 1000),
            dict(answer="number 42 coins"),
            dict(actions=[dict(tool="clock", completed=True)]),
            dict(actions=[dict(tool=case["tool"], completed=False)]),
        ]:
            self.assertNotEqual(grade(case, {**row, **change}), "passed")
        row.update(actions=[], state={}, used=["wrong"])
        self.assertEqual(
            grade(turn("remember", "42", state={"name": "Mira"}), row), "failed"
        )
        self.assertEqual(grade(turn("answer", "42", gold=["right"]), row), "failed")
        row.update(answer="a" * 1200 + "b")
        self.assertEqual(
            grade(turn("full", row["answer"]), json.loads(json.dumps(row))), "passed"
        )

    def test_resume(self):
        from pathlib import Path
        import tempfile
        from src.evaluation.runner import execute, fixture, rebuild
        from unittest.mock import Mock

        data = corpus()
        manifest = plan(data)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            count = 0

            def stop(t):
                nonlocal count
                if t["id"].split(".")[0] == manifest["ids"][1]:
                    raise TimeoutError()
                count += 1
                return fixture(t)

            with self.assertRaises(TimeoutError):
                execute(data, manifest, "offline", base, "mock", simulate=stop)
            run = next(base.iterdir())
            with self.assertRaises(ValueError):
                execute(data, manifest, "offline", base, "wrong", run)
            resume = Mock(side_effect=fixture)
            _, result = execute(data, manifest, "offline", base, "mock", run, resume)
            self.assertEqual(resume.call_count + count, manifest["turns"])
            self.assertEqual(result, rebuild(run))
            resume.reset_mock()
            execute(data, manifest, "offline", base, "mock", run, resume)
            resume.assert_not_called()

    def test_reject_failed_or_limited_publication(self):
        from src.evaluation.runner import success
        from src.evaluation.publication import approved
        from src.evaluation.dataset import scenario, turn
        from src.evaluation.metrics import summarize
        from src.evaluation.runner import story_rows

        for size in (1, 200):
            data = [
                scenario("test", "test", "Coding", turn("test", "ok")),
                scenario("cal", "calibration", "Coding", turn("calibration", "ok")),
                scenario(
                    "whole",
                    "development",
                    "Coding",
                    *[turn(f"question {i}", "ok") for i in range(size)],
                ),
            ]
            manifest = plan(data, limit=size)
            rows = story_rows(data[-1], "offline", None, None)
            report = dict(
                mode="offline",
                manifest=manifest,
                rows=rows,
                summary=summarize(manifest, rows, data),
            )
            self.assertTrue(success(report))
            with self.assertRaises(ValueError):
                approved(report)
            for row in rows:
                row["status"] = "offline"
            report["summary"] = summarize(manifest, rows, data)
            self.assertFalse(success(report))
            self.assertEqual(report["summary"]["counts"]["errors"], size)

    def test_unique_keys_and_recomputed_totals(self):
        from src.evaluation.metrics import summarize, percentile
        from src.evaluation.runner import story_rows

        data = corpus()
        manifest = plan(data)
        rows = [
            row
            for s in data
            if s["split"] == "development"
            for row in story_rows(s, "offline", None, None)
        ]
        result = summarize(manifest, rows, data)
        self.assertEqual(result["routing"], dict(tp=4, tn=7, fp=0, fn=0))
        self.assertEqual(result["counts"]["passed"], 11)
        self.assertEqual(result["chats"]["name"], 4)
        self.assertEqual(percentile([0, 10], 0.95), 9.5)
        self.assertIsNone(percentile([], 0.95))
        for bad in [
            rows[:-1],
            rows + [rows[0]],
            rows[:-1] + [rows[0]],
            [dict(rows[0], ms=-1)] + rows[1:],
            [dict(rows[0], case_hash="wrong")] + rows[1:],
        ]:
            with self.assertRaises(ValueError):
                summarize(manifest, bad, data)
        self.assertEqual(summarize(manifest, list(reversed(rows)), data), result)

    def test_paired(self):
        from src.evaluation.metrics import compare

        def arm(xs):
            return dict(
                mode="offline",
                manifest={"ids": list(range(len(xs)))},
                summary={"success": dict(enumerate(xs))},
            )

        a = arm([1, 0, 1])
        b = arm([0, 1, 1])
        self.assertEqual(compare(a, b)["ties"], 1)
        self.assertIsNone(compare(a, b)["interval"])
        with self.assertRaises(ValueError):
            compare(a, arm([0]))
        b["summary"]["success"].pop(0)
        with self.assertRaises(ValueError):
            compare(a, b)
        self.assertEqual(compare(arm([1] * 20), arm([0] * 20))["losses"], 20)
        self.assertIsNotNone(compare(arm([1, 0] * 12), arm([0, 1] * 12))["interval"])

    def test_charts(self):
        from src.evaluation.charts import draw
        from src.evaluation.runner import execute
        from src.evaluation.publication import approved
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d:
            run, report = execute(corpus(), plan(corpus()), "offline", Path(d), "test")
            self.assertEqual(approved(report)["counts"]["passed"], 11)
            before = (run / "report.json").read_bytes()
            from matplotlib import pyplot as plt

            with (
                patch.object(plt.Figure, "savefig", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                draw(report, run)
            self.assertFalse(list(run.glob("charts-*")))
            self.assertEqual((run / "report.json").read_bytes(), before)
            report["summary"]["categories"]["private"] = {}
            with self.assertRaises(ValueError):
                draw(report, run)
