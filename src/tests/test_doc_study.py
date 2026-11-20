import unittest
from dataclasses import replace
from uuid import UUID
from src.evaluation import readers as qa, lookup
from src.core.config import Settings


class Lookups(unittest.TestCase):
    def test_full_matrix(self):
        graphs = list(lookup.cases())
        self.assertEqual(len(graphs), 152)
        for depth in range(5):
            group = graphs[depth * 30 : depth * 30 + 30]
            self.assertEqual(len({g.pairs for g in group}), 30)
            for g in group:
                expectation = lookup.design(g)
                self.assertEqual(expectation["pairs"], 140)
                self.assertEqual(len(set(k for k, v in g.pairs)), 140)
                self.assertEqual(expectation["reads"], depth + 1)
                self.assertEqual(expectation["terminal_checks"], 1)
                for line in lookup.material(g):
                    label, key, field, value = line.split()
                    self.assertEqual((label, field), ("Key", "Value"))
                    self.assertEqual((UUID(key).version, UUID(value).version), (4, 4))
                self.assertEqual(lookup.graph(depth, g.ordering), g)
        results = lookup.run()
        self.assertEqual(len(results), 456)
        for row in results:
            if row["arm"] == "research":
                self.assertTrue(row["passed"])
            elif row["arm"] == "default" and row["design"]["kind"] == "path":
                self.assertEqual(row["passed"], row["design"]["depth"] < 2)
        self.assertTrue(any(not r["passed"] for r in results if r["arm"] == "fixed"))

    def test_terminal_and_budget(self):
        g = lookup.graph(4, 13)
        result = lookup.scan(g, "research")
        self.assertEqual(len(result["path"]), 6)
        for update in [
            dict(path=result["path"][:-1]),
            dict(budget=5),
            dict(status="exhausted"),
            dict(answer=result["path"][1]),
            dict(path=list(reversed(result["path"]))),
        ]:
            self.assertFalse(lookup.grade(g, dict(result, **update))["passed"])
        for kind in ["cycle", "missing"]:
            bad = lookup.graph(2, 0, kind)
            control = lookup.scan(bad, "research")
            self.assertEqual(control["status"], kind)
            self.assertTrue(lookup.grade(bad, control)["passed"])
            self.assertFalse(
                lookup.grade(bad, dict(control, status="terminal", answer=bad.start))[
                    "passed"
                ]
            )
        with self.assertRaises(ValueError):
            lookup.solve(replace(g, pairs=g.pairs[:-1] + (g.pairs[0],)))


class Readers(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(context=4096)
        self.pool = [
            dict(
                source=key + ".txt",
                page=1,
                id=f"{i:032d}.0",
                version=f"{i:032d}",
                text=text,
            )
            for i, (key, text) in enumerate(qa.books().items())
        ]

    def test_k_and_placement(self):
        rows = qa.sweep(self.cfg, {case: self.pool for case in qa.CASES})
        self.assertEqual(len(rows), 60)
        for row in rows:
            self.assertTrue(
                all(
                    n + row["reserve"] <= self.cfg.context
                    for n in row["estimated_input"]
                )
            )
            if row["arm"] == "paged":
                self.assertTrue(row["passed"])
                if row["layout"] == "later":
                    self.assertEqual(row["pages"], 2)
            if row["arm"] == "truncate" and row["k"] == 12:
                self.assertGreater(row["truncated_chars"], 0)
            if row["arm"] == "fixed" and row["k"] == 12 and row["layout"] == "last":
                self.assertEqual(row["miss"], "context")

    def test_evidence_separate_from_answer(self):
        correct = {"permit": qa.PERMIT}
        valid = {"permit": self.pool[0]["id"]}
        wrong = {"permit": self.pool[2]["id"]}
        for problem, answer, citations, visible, pool in [
            ("retrieval", {}, {}, [], self.pool[1:]),
            ("context", {}, {}, [], self.pool),
            ("answer", {"permit": "guess"}, valid, self.pool, self.pool),
            ("citation", correct, wrong, self.pool, self.pool),
        ]:
            self.assertEqual(
                qa.check("single", answer, citations, visible, pool)["miss"], problem
            )
        self.assertFalse(
            qa.check("joint", correct, valid, self.pool, self.pool)["passed"]
        )
        self.assertTrue(qa.check("missing", {}, {}, self.pool, self.pool)["passed"])
        self.assertFalse(
            qa.check("missing", correct, valid, self.pool, self.pool)["passed"]
        )
