import json
from unittest.mock import Mock
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.core.identity import local_session
from src.agent.prompt import plan, pressure, TooLarge, RESERVE
from src.memory.profile import Full
from src.tests.support import Sandbox


class Context(Sandbox):
    def test_configured_evaluation(self):
        import os
        from unittest.mock import patch
        from src.evaluation.provenance import runtime

        with patch.dict(os.environ, CHRONICLE_CONTEXT="8192"):
            self.assertEqual(runtime("test", "offline")["context"], 8192)

    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.session = local_session(Settings(), "thread")

    def test_boundaries(self):
        self.assertEqual(
            [pressure(i, 100) for i in (69, 70, 100, 101)],
            ["normal", "warning", "warning", "overflow"],
        )
        with self.assertRaises(ValueError):
            Settings(context=1024)
        cfg = Settings(context=2048)
        total = plan(cfg, "system", {}, [], "x", [], []).diagnostics["predicted_input"]
        question = "q" * (1 + cfg.context - total - RESERVE)
        window = plan(cfg, "system", {}, [], question, [], [])
        self.assertEqual(window.diagnostics["predicted_input"] + RESERVE, cfg.context)
        with self.assertRaises(TooLarge):
            plan(cfg, "system", {}, [], question + "x", [], [])
        with self.assertRaises(Full):
            plan(cfg, "system", {"notes": ["x" * 500] * 8}, [], "x", [], [])
        with self.assertRaises(TooLarge):
            plan(
                cfg,
                "system",
                {},
                [],
                "q",
                [],
                [
                    dict(role="assistant", content="call"),
                    dict(role="tool", content="x" * 2048),
                ],
            )
        with self.assertRaises(TooLarge):
            plan(cfg, "system", {}, [], question, [], [], schemas=[dict(name="calc")])

    def test_unicode(self):
        window = plan(
            Settings(),
            "system",
            {"name": "张明"},
            [],
            "def f(a):\n    return '🛟' * a",
            [],
            [],
            schemas=[{"type": "function"}],
            summary="summary",
            recall=["first"],
        )
        report = window.diagnostics
        self.assertTrue(report["parts"]["schemas"])
        self.assertTrue(report["parts"]["working"])
        self.assertEqual(report["recalled"], 1)
        self.assertTrue(report["summarized"])
        self.assertEqual(sum(report["parts"].values()), report["predicted_input"])
        self.assertNotIn("张明", str(report))

    def test_visibility(self):
        # Explicit recent-only comparison arm.
        agent = MemoryAgent(self.session, self.model, rolling=False)
        for i in range(13):
            agent.store.save(str(i), str(i), "answer")
        view = agent.chat("/status")["answer"]
        self.assertIn("13 stored", view)
        self.assertIn("12 recent candidates", view)
        self.assertIn("1 outside", view)
        unavailable = dict(
            done=False,
            done_reason="length",
            message=dict(content="partial"),
            prompt_eval_count=123,
            eval_count=511,
        )
        agent.model = Mock(return_value=unavailable)
        out = agent.chat("hello")
        self.assertEqual(out["status"], "truncated")
        self.assertNotIn("partial", str(out))
        request = out["diagnostics"]["requests"][0]
        self.assertEqual(
            (request["input"], request["output"], request["stored"], request["active"]),
            (123, 511, 13, 12),
        )
        self.assertEqual(request["omitted"], 1)
        self.assertNotIn("partial", str(agent.store.tail()))
        cmd = json.dumps(
            {"tool": "evaluate_math_expression", "args": {"expression": "2+2"}}
        )
        agent.model = Mock(
            side_effect=[
                cmd,
                dict(
                    done=True,
                    done_reason="stop",
                    message=dict(content="four"),
                    prompt_eval_count=420,
                    eval_count=1,
                ),
            ]
        )
        out = agent.chat("calculate")
        self.assertEqual(out["diagnostics"]["calls"], 2)
        self.assertGreater(
            out["diagnostics"]["requests"][1]["parts"]["tool_history"], 0
        )
        self.assertNotIn("calculate", str(out["diagnostics"]))
        self.assertIn(
            "Last model request",
            MemoryAgent(self.session, self.model).chat("/status")["answer"],
        )
