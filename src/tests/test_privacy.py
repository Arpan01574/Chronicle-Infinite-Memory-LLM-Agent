from src.tests.support import Sandbox
from src.evaluation.publication import counters


class Publication(Sandbox):
    def test_fields(self):
        good = dict(planned=2, passed=1, failed=0, ungraded=0, errors=1)
        self.assertEqual(counters(good), good)
        for field in (
            "prompt",
            "note",
            "answer",
            "path",
            "retrieval",
            "arguments",
            "errors",
        ):
            with self.assertRaises(ValueError):
                counters({**good, field: "fictional-private-" + field})
