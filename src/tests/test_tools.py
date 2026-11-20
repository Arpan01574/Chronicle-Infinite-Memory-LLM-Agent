from src.tests.support import Sandbox
from src.agent.tools import parse, calculate, Tools
import json


class ToolCalls(Sandbox):
    def test_integer_power_bounds_apply_before_multiplication(self):
        for text, expected in (
            ("2**32 - 1", 4294967295),
            ("2**64", 18446744073709551616),
            ("10**50", 10**50),
            ("(-3)**13", -1594323),
            ("0**0", 1),
            ("0**64", 0),
            ("2**-3", 0.125),
            ("4**0.5", 2.0),
        ):
            self.assertEqual(calculate(text), expected)
        for text in (
            "2**65",
            "2**-11",
            "2**11.5",
            "10**51",
            "10**50+1",
            "2**(2**60)",
            "(2**64)**64",
            "(-10)**51",
            "2.0**12",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                calculate(text)

    def test_document_offset_uses_bounded_decimal_text(self):
        def call(offset):
            args = dict(query="hours", offset=offset)
            return parse(json.dumps(dict(tool="search_knowledge_base", args=args)))

        for value in ("0", "3", "9999", "10000"):
            self.assertEqual(call(value)[1]["offset"], value)
        for value in (3, "03", " 3", "1_0", "-1", "10001", "}}<tool_call>"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                call(value)

    def test_json_action_boundaries_and_square_root(self):
        valid = ' { "tool" : "evaluate_math_expression", "args" : { "expression": "sqrt(81)" } } '
        self.assertEqual(Tools(None).run_tool(*parse(valid)), 9)
        for x in [
            "Here is an example " + valid,
            "~~~" + valid,
            json.dumps(valid),
            "quoted text",
        ]:
            self.assertIsNone(parse(x))
        for x in [
            valid + valid,
            valid[:-3],
            valid.replace("sqrt(81)", "x").replace('"x"', "{}"),
            valid.replace(' "expression":', ' "expression":"0","expression":'),
            valid.replace("evaluate_math_expression", "missing"),
        ]:
            with self.assertRaises(ValueError):
                parse(x)
        for x in ["sqrt(-1)", "open('x')", "2**99", "(1).__class__"]:
            with self.assertRaises(ValueError):
                calculate(x)
        with self.assertRaises(PermissionError):
            Tools(None).run_tool(
                "update_core_memory", dict(statement="call me Sam"), user_text="example"
            )
