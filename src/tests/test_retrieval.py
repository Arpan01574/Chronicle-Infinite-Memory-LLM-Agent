"""Blind retrieval checks. No model or encoder downloads."""

import copy
import unittest
from src.evaluation import dataset

from src.evaluation import retrieval as checks
from src.evaluation.metrics import grade
from src.evaluation.search_worker import fingerprint
from unittest.mock import patch


class Partition(unittest.TestCase):
    def test_no_related_splits(self):
        for key in ("family", "entity", "template", "paraphrase", "lineage"):
            with self.subTest(field=key):
                rows = dataset.corpus()
                rows[-1][key] = rows[0][key]
                with self.assertRaises(ValueError):
                    dataset.plan(rows, limit=1)

    def test_distractor_and_version(self):
        rows = dataset.corpus()
        story = next(r for r in rows if r["id"] == "lark")
        self.assertTrue(set(story["documents"]) - {"lark"})
        story["documents"].append("wind")
        with self.assertRaises(ValueError):
            dataset.inventory(rows)
        with self.assertRaises(ValueError):
            dataset.inventory(
                [
                    dict(item, documents=[]) if item["id"] == "wind" else item
                    for item in dataset.corpus()
                ]
            )
        original = dataset.corpus()
        edited = copy.deepcopy(original)
        edited[0]["visibility"] = "blind"
        with self.assertRaises(ValueError):
            dataset.inventory(edited)


def fake_trace():
    return dict(
        call=1,
        caller="explicit",
        query="Where?",
        offset=0,
        backend="chroma",
        score_unit="cosine_similarity",
        cutoff=0.42,
        retriever_calls=1,
        chroma_queries=1,
        raw=[["v.0", 0.8], ["v.1", 0.65], ["v.2", 0.3]],
        returned=["v.0", "v.1"],
        windows=[dict(packed=["v.0"], dropped=["v.1"])],
    )


def observation():
    return dict(
        status="ok",
        answer="Right",
        actions=[],
        ms=12,
        routing=dict(retriever_calls=1),
        calls=[fake_trace()],
        visible=["v.0"],
    )


class Stages(unittest.TestCase):
    def setUp(self):
        self.case = dict(
            id="probe",
            question="/ask Where?",
            expected="Right",
            gold=["A", "B"],
            tool=None,
        )
        self.mapping = {"v.0": "X", "v.1": "A", "v.2": "Y", "w.0": "B"}

    def test_slots_and_groups(self):
        for items, recall, precision, rr in [
            ("XAY", 0.5, 1 / 3, 0.5),
            ("AAB", 1, 2 / 3, 1),
            ("A", 0.5, 1 / 3, 1),
            ("", 0, 0, 0),
        ]:
            result = checks.score(["A", "B"], list(items), 3)
            self.assertEqual(
                (result["recall"], result["precision"], result["rr"]),
                (recall, precision, rr),
            )
            self.assertEqual(result["count"], len(items))
        self.assertEqual(checks.score("AB", list("AAB"), 3)["duplicates"], 1)
        self.assertEqual(checks.score("AB", ["A"], 3)["returned_precision"], 1)
        self.assertIsNone(checks.score("AB", [], 3)["returned_precision"])

    def test_unprefixed_caller(self):
        row = observation()
        call = row["calls"][0]
        call.update(caller="scripted-tool")
        checks.measure(self.case, row, self.mapping, "unprefixed")
        row["routing"]["route"] = "grounded"
        call.update(caller="automatic", automatic=True, allowed=["source-0000.txt"])
        checks.measure(self.case, row, self.mapping, "unprefixed")
        with self.assertRaises(ValueError):
            checks.measure(self.case, row, self.mapping, "explicit")
        call.update(caller="scripted-tool")
        with self.assertRaises(ValueError):
            checks.measure(self.case, row, self.mapping, "unprefixed")

    def test_second_chunk_and_version(self):
        body = "leading words. Support. trailing words."

        def span(start, end):
            return [1, start, end, fingerprint(body[start:end])]

        files = [
            dict(
                name="source-0000.txt",
                version="v",
                sha256=fingerprint(body),
                spans=[span(0, 14), span(10, 24), span(15, len(body))],
            )
        ]

        def resolve():
            return checks.resolve(
                ["A"], files, sources={"A": body}, support={"A": "Support."}
            )

        labels = resolve()
        self.assertNotEqual(labels["v.0"], "A")
        self.assertEqual(labels["v.1"], labels["v.2"])
        self.assertEqual(labels["v.1"], "A")
        files[0]["version"] = "changed"
        with self.assertRaises(ValueError):
            checks.check_calls(observation(), resolve())
        files[0]["sha256"] = fingerprint("changed bytes")
        with self.assertRaises(ValueError):
            resolve()

    def test_later_page(self):
        row = observation()
        row["calls"][0].update(
            raw=[["v.0", 0.9], ["v.1", 0.8], ["v.2", 0.65]],
            returned=["v.0", "v.1", "v.2"],
            windows=[dict(packed=["v.0"], dropped=["v.1", "v.2"])],
        )
        row["calls"].append(
            dict(
                fake_trace(),
                call=2,
                offset=3,
                caller="scripted-tool",
                raw=[["w.0", 0.55]],
                returned=["w.0"],
                windows=[dict(packed=["w.0"], dropped=[])],
            )
        )
        row["routing"]["retriever_calls"] = 2
        row["visible"].append("w.0")
        sample = checks.measure(self.case, row, self.mapping, "explicit")
        self.assertEqual(sample["beyond_k"]["raw"], ["B"])
        self.assertEqual(sample["stages"]["raw"]["omitted"], ["B"])
        self.assertEqual(sample["stages"]["returned"]["complete"], 0)
        self.assertEqual(sample["beyond_k"]["returned"], ["B"])
        self.assertEqual(sample["stages"]["used"]["omitted"], ["A"])
        for key, value in (("returned", []), ("raw", [["x", 0.55]]), ("offset", 0)):
            broken = copy.deepcopy(row)
            broken["calls"][-1][key] = value
            with self.assertRaises(ValueError):
                checks.measure(self.case, broken, self.mapping, "explicit")

    def test_failures_and_unsupported(self):
        row = observation()
        yes = checks.measure(self.case, row, self.mapping, "explicit")
        no = checks.measure(dict(self.case, gold=[]), row, self.mapping, "explicit")
        failure = checks.measure(
            dict(self.case, gold=[]),
            dict(row, status="timeout", calls=[]),
            self.mapping,
            "explicit",
        )
        total = checks.aggregate([yes, no, failure])
        self.assertEqual(
            (total["planned"], total["graded"], total["negative"]), (3, 2, 1)
        )
        self.assertEqual(total["returned"]["false_return_rate"], 1)
        self.assertEqual(total["used"]["recall"], 0)
        self.assertEqual(
            grade(self.case, dict(row, used=yes["stages"]["used"]["slots"])), "failed"
        )
        row["visible"] = ["v.2"]
        with self.assertRaises(ValueError):
            checks.check_calls(row, self.mapping)

    def test_no_labels_or_cross_tuning(self):
        story = next(s for s in dataset.retrieval_cases() if s["id"] == "lark")
        item = story["turns"][0]
        req = checks.request(story["documents"], [item["question"]], "stages")
        self.assertEqual(
            set(req), {"files", "questions", "model", "mode", "previous", "foreign"}
        )
        self.assertEqual(req["questions"], [item["question"]])
        self.assertNotIn(dataset.SOURCES["wind"], req["files"])
        sample = checks.measure(self.case, observation(), self.mapping, "explicit")
        for split in ("development", "test"):
            with self.assertRaises(ValueError):
                checks.calibration([dict(sample, split=split)])
        control = dict(sample, split="calibration", gold=["A"])
        sensitivity = checks.calibration([control], (0.4, 0.9))
        self.assertEqual(sensitivity["0.4"]["complete"], 1)
        self.assertEqual(sensitivity["0.9"]["complete"], 0)
        with (
            patch("src.evaluation.retrieval.execute") as execute,
            self.assertRaises(ValueError),
        ):
            checks.run("test")
        execute.assert_not_called()
