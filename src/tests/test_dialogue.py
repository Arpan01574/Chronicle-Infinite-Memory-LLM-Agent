import unittest
from src.evaluation import dialogue as d


class Dialogue(unittest.TestCase):
    def test_matched_arms(self):
        report = d.run()
        self.assertEqual(report["plan"], d.digest(d.planned("scripted")))
        self.assertEqual(len(report["rows"]), 12)
        for row in report["rows"]:
            timeline = report["histories"][row["story"]]["timeline"]
            self.assertEqual(len(timeline), 5)
            self.assertNotIn(row["episode"], [r["episode"] for r in timeline])
            self.assertEqual(row["pages"], int(row["arm"] == "full"))
            self.assertFalse(row["score"]["revoked"])
            if row["task"] == "opener":
                self.assertIsNone(row["score"]["sim_h_human"])
                self.assertEqual(row["score"]["useful"], row["arm"] != "recent")
            else:
                self.assertEqual(row["score"]["provenance"], row["arm"] == "full")
                self.assertEqual(
                    row["score"]["rouge_l_recall"], int(row["arm"] == "full")
                )

    def test_broken_interventions(self):
        s = d.STORIES[0]

        def grade(task, answer, seen=(), outline=False):
            return d.grade(s, task, answer, source="a", seen=seen, outline=outline)

        self.assertFalse(grade("delayed", s.call_sign, outline=True)["passed"])
        self.assertFalse(grade("delayed", s.call_sign, ["b"])["passed"])
        self.assertTrue(grade("delayed", s.call_sign, ["a"])["passed"])
        self.assertFalse(grade("delayed", s.call_sign + " or another", ["a"])["passed"])
        self.assertTrue(grade("opener", s.revoked)["revoked"])
        self.assertTrue(grade("opener", d.STORIES[1].hobby)["unsupported"])
        self.assertTrue(
            grade("opener", f"How is your {s.hobby} going this Saturday?")[
                "unsupported"
            ]
        )
        self.assertTrue(grade("opener", "Something else?")["ungraded"])

    def test_hand_scores(self):
        plan = d.planned("scripted")
        packet = dict(manifest=plan, checksum=d.digest(plan))
        self.assertEqual(d.check_plan(packet, "scripted"), packet["checksum"])
        plan["budget"] += 1
        with self.assertRaises(ValueError):
            d.check_plan(packet, "scripted")
        self.assertEqual(d.rouge_l_recall("the blue lake", "lake blue"), 0.5)
        self.assertEqual(d.rouge_l_recall("a long red road", "red road"), 1)
        self.assertEqual(d.similarity("Rain", "snow"), 0)
        self.assertAlmostEqual(d.similarity("red blue", "red"), 2**-0.5)
        self.assertEqual(d.similarity("", "red"), 0)
        self.assertNotEqual(d.digest(d.planned("a")), d.digest(d.planned("b")))
