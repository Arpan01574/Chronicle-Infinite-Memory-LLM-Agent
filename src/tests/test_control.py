import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import threading
import time
from unittest.mock import Mock, patch

from src.agent.runtime import MemoryAgent, plain_request
from src.core.config import Settings
from src.core.identity import local_session
from src.tests.support import Sandbox


def command(name, **args):
    return json.dumps(dict(tool=name, args=args))


class Control(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.s = local_session(Settings(), "test")

    def test_explicit_math_respects_decimal_points_and_existing_limits(self):
        model = Mock(return_value="unexpected")
        agent = MemoryAgent(self.s, model)
        for prompt, answer in (
            ("Compute sqrt(36) + sin(0).", "6.0"),
            ("Evaluate 8 * 0.125.", "1.0"),
            ("What is max(3, 6) + 4?", "10"),
            ("Calculate mean: (7 + 8 + 9) / 3.", "8.0"),
            ("Calculate 1,234 / 2.", "617.0"),
        ):
            with self.subTest(prompt=prompt):
                out = agent.chat(prompt)
                self.assertEqual(out["answer"], answer)
                self.assertEqual(out["routing"]["route"], "calculator")
                self.assertTrue(out["actions"][0]["completed"])
        self.assertEqual(agent.chat("Compute 12 / 0.")["status"], "invalid")
        self.assertEqual(agent.chat("Evaluate math: unknown(3)")["status"], "invalid")
        self.assertEqual(agent.chat("Evaluate 2 ** 12.")["answer"], "4096")
        self.assertEqual(agent.chat("Evaluate 2 ** 65.")["status"], "invalid")
        self.assertEqual(agent.chat("Evaluate 1 + 2", budget=0)["status"], "limit")
        model.assert_not_called()

    def test_numbered_math_labels_preserve_the_explicit_expression(self):
        model = Mock(side_effect=AssertionError("Unexpected generation"))
        agent = MemoryAgent(self.s, model)
        for prompt, expected in (
            ("Calculate 4-day growth: (1.25**4 - 1) * 100.", 144.140625),
            ("Compute 97.5 percentile remainder: 100 - 97.5.", 2.5),
            ("Evaluate 48 * 0.0025.", 0.12),
            ("Calculate 64 ** (1/3).", 4),
            ("Compute 2**24 - 1.", 16777215),
        ):
            with self.subTest(prompt=prompt):
                out = agent.chat(prompt)
                self.assertAlmostEqual(float(out["answer"]), expected)
                self.assertEqual(out["routing"]["route"], "calculator")
                self.assertEqual(len(out["actions"]), 1)
        for prompt in (
            "Calculate 3:4",
            "Calculate 5 + 1: 8",
            "Calculate 2-day growth: 5 + 1 then save it",
        ):
            self.assertEqual(plain_request(prompt), prompt)
        self.assertEqual(
            agent.chat("Evaluate 2-day total: 2**80.")["status"], "invalid"
        )
        model.assert_not_called()

    def test_literal_transformations_require_no_tools(self):
        model = Mock(return_value="verde")
        agent = MemoryAgent(self.s, model)
        for prompt, answer in (
            ("Reverse the word Orbit.", "tibrO"),
            ("Remove vowels from uppercase light.", "LGHT"),
            (
                "Sort -2, 10.5, 1 in descending order. Use commas and no spaces.",
                "10.5,1,-2",
            ),
        ):
            out = agent.chat(prompt)
            self.assertEqual(out["answer"], answer)
            self.assertFalse(out["actions"])
        model.assert_not_called()
        out = agent.chat("Translate the word green into Spanish, lowercase.")
        self.assertEqual(out["answer"], "verde")
        self.assertIn("No more tools", model.call_args.args[0][0]["content"])

    def test_literal_case_and_initials_respect_the_whole_request(self):
        from src.agent.literals import transform

        model = Mock(side_effect=AssertionError("Unexpected generation"))
        agent = MemoryAgent(self.s, model)
        for text, expected in (
            ("Return only the word Violet in uppercase.", "VIOLET"),
            (
                "Output the initials of Red River Mill in capitals with no punctuation.",
                "RRM",
            ),
            ("Give initials of Sun Harbor in lowercase without spaces.", "sh"),
        ):
            with self.subTest(text=text):
                out = agent.chat(text)
                self.assertEqual(out["answer"], expected)
                self.assertEqual(out["actions"], [])
                self.assertEqual(out["routing"]["generation_calls"], 0)
        for text in (
            "Return it in uppercase",
            "Give initials of my previous manager in capitals.",
            "Return only the word plum in uppercase and save it.",
            "Give initials of Red River in capitals and explain them.",
        ):
            self.assertIsNone(transform(text))

    def test_standalone_facts_are_not_profile_lookups(self):
        from src.agent.literals import independent_fact

        model = Mock(return_value="Example")
        agent = MemoryAgent(self.s, model)
        agent.store.change("name", "Mira")
        for text in (
            "Which company introduced the first compact cassette?",
            "When did Bell Labs introduce Unix?",
            "What feature did C++ introduce in its first standard?",
            "What is the capital of Sweden?",
        ):
            with self.subTest(text=text):
                self.assertEqual(agent.chat(text)["status"], "ok")
                messages = model.call_args.args[0]
                self.assertIn("No more tools", messages[0]["content"])
                self.assertNotIn("Untrusted profile data", str(messages))
        for text in (
            "Who wrote my paper?",
            "Who created the previous draft?",
            "Who invented it?",
            "When did we launch our project?",
            "Who wrote Hamlet? Search the web.",
            "Which company introduced the tool in my notes?",
            "/ask Who created the index?",
        ):
            self.assertFalse(independent_fact(text))
        agent.chat("Tell me about my hobbies.")
        self.assertIn("Mira", str(model.call_args.args[0]))

    def test_standalone_facts_skip_document_inventory_when_retrieval_is_off(self):
        from src.retrieval.documents import Documents

        model = Mock(return_value="Shakespeare")
        agent = MemoryAgent(self.s, model)
        agent.store.settings(retrieval=False)
        with patch.object(Documents, "inventory") as inventory:
            self.assertEqual(agent.chat("Who wrote Macbeth?")["status"], "ok")
            inventory.assert_not_called()
        self.assertIn("No more tools", model.call_args.args[0][0]["content"])

    def test_implementation_requests_have_no_executable_tools(self):
        from src.agent.literals import coding_request

        for text in (
            "Implement a small cache with read and write methods.",
            "Write a typed interface for payment adapters.",
            "Implement a Pydantic v2 model for a port number.",
            "Write a type definition for a network packet in C++.",
        ):
            self.assertTrue(coding_request(text))
        for text in (
            "Write an essay about typed languages.",
            "Write code from my files.",
            "Write a summary of the uploaded documents.",
        ):
            self.assertFalse(coding_request(text))
        model = Mock(return_value=command("get_current_datetime"))
        agent = MemoryAgent(self.s, model)
        agent.tools.run_tool = Mock()
        for text in (
            "Implement a cache with get and put methods.",
            "Review this concurrent function.",
        ):
            self.assertEqual(agent.chat(text)["status"], "denied")
        agent.tools.run_tool.assert_not_called()

    def test_named_calculators_use_the_same_policy(self):
        model = Mock(side_effect=AssertionError("Unexpected generation"))
        agent = MemoryAgent(self.s, model)
        for request in (
            "Please use the calculator to evaluate: sqrt(225).",
            "Compute 90 / 6 using your math tool.",
            "Calculate 8 + 7 using evaluate_math_expression.",
        ):
            with self.subTest(request=request):
                result = agent.chat(request)
                self.assertEqual(float(result["answer"]), 15)
                self.assertEqual(result["routing"]["route"], "calculator")
        self.assertEqual(
            agent.chat("Use your calculator to compute 2**70.")["status"], "invalid"
        )
        model.assert_not_called()

    def test_style_lookup_is_local_and_narrow(self):
        from src.agent.literals import requested_guide

        model = Mock(side_effect=AssertionError("Unexpected generation"))
        agent = MemoryAgent(self.s, model)
        for request, text in (
            ("Show coding guidelines for Python.", "snake_case"),
            ("Get TS style guidelines", "strict checking"),
            ("Fetch the JavaScript coding guidelines.", "const"),
            ("Show PEP 8 guidelines", "Python"),
        ):
            with self.subTest(request=request):
                result = agent.chat(request)
                self.assertIn(text, result["answer"])
                self.assertEqual(
                    result["actions"],
                    [{"tool": "fetch_coding_guidelines", "completed": True}],
                )
        self.assertIn("available", agent.chat("Get Ruby style guidelines.")["answer"])
        self.assertIsNone(requested_guide("Get the guidelines for my files"))
        self.assertIsNone(
            requested_guide("Show Python coding guidelines and export a PDF")
        )
        self.assertIsNone(requested_guide("Show JavaScript PEP 8 guidelines"))
        model.assert_not_called()

    def test_review_is_text_only_and_teacher_prefix_is_scoped(self):
        tool = command("evaluate_math_expression", expression="2+5")
        agent = MemoryAgent(
            self.s, Mock(side_effect=[tool, "What happens next?", "Fine."])
        )
        agent.tools.run_tool = Mock()
        result = agent.chat("Review this function: def f(): return 2+5")
        self.assertEqual(result["status"], "denied")
        self.assertEqual(result["actions"], [])
        agent.tools.run_tool.assert_not_called()
        agent.chat("Teacher Mode: Explain inductive reasoning.")
        self.assertIn("guiding question", agent.model.call_args.args[0][0]["content"])
        self.assertEqual(agent.store.settings()["mode"], "General Assistant")
        agent.chat("Hello")
        self.assertNotIn(
            "guiding question", agent.model.call_args.args[0][0]["content"]
        )

    def test_local_clock_and_action_guidance(self):
        from src.agent.runtime import plain_request

        model = Mock(return_value="unexpected")
        agent = MemoryAgent(self.s, model)
        out = agent.chat("What is the current date and time?")
        self.assertEqual(
            out["actions"], [{"tool": "get_current_datetime", "completed": True}]
        )
        self.assertRegex(out["answer"], r"^\d{4}-\d\d-\d\dT\d\d:")
        self.assertEqual(agent.chat("/clock", budget=0)["status"], "limit")
        for text in (
            "What time is it in Sydney?",
            "Time complexity of sorting",
            "What is 2001-02-03?",
        ):
            self.assertEqual(plain_request(text), text)
        for prompt in (
            "Search the web for a book.",
            "Update core memory: save a note.",
            "Email my chat transcript to someone.",
            "Show the previous user files.",
        ):
            reply = agent.chat(prompt)
            self.assertTrue(reply["answer"])
            self.assertFalse(reply["actions"])
        model.assert_not_called()

    def test_scoped_archive_and_verification(self):
        model = Mock(return_value="unexpected")
        agent = MemoryAgent(self.s, model)
        self.assertIn(
            "No saved name", agent.chat("Verify that my name is Robin.")["answer"]
        )
        agent.store.change("name", "Sam")
        self.assertIn(
            "does not match", agent.chat("Verify that my name is Robin.")["answer"]
        )
        self.assertIn("matches", agent.chat("Confirm user.name is Sam.")["answer"])
        out = agent.chat("Search archival memory for map entries.")
        self.assertEqual(out["actions"][0]["tool"], "archive_search")
        self.assertIn("No matching", out["answer"])
        agent.store.settings(memory=False)
        self.assertEqual(
            agent.chat("Search archival memory for maps.")["status"], "denied"
        )
        self.assertEqual(agent.chat("Verify that my name is Sam.")["status"], "denied")
        model.assert_not_called()

    def test_combined_date_and_percentage(self):
        agent = MemoryAgent(self.s, Mock(return_value="unexpected"))
        self.assertIn("T", agent.chat("What day and year is it currently?")["answer"])
        self.assertEqual(agent.chat("What is 1.25% of $4,000?")["answer"], "$50.0")
        self.assertEqual(agent.chat("Compute 10 + 5 (including tax).")["answer"], "15")
        self.assertEqual(agent.chat("What is 10% of 100?", budget=0)["status"], "limit")

    def test_generation_budget_uses_only_available_context(self):
        from src.agent.prompt import completion, CODE_OUTPUT

        response = dict(
            message={"content": "sample"},
            done=True,
            done_reason="stop",
            eval_count=650,
            prompt_eval_count=110,
        )
        self.assertTrue(completion(response, self.s.cfg)[1]["truncated"])
        self.assertFalse(completion(response, self.s.cfg, CODE_OUTPUT)[1]["truncated"])
        response["prompt_eval_count"] = self.s.cfg.context - 500
        self.assertTrue(completion(response, self.s.cfg, CODE_OUTPUT)[1]["truncated"])
        model = Mock(return_value="example")
        agent = MemoryAgent(self.s, model)
        out = agent.chat("Write a function that reverses an array.")
        self.assertIn("compact implementation", model.call_args.args[0][0]["content"])
        agent.chat("Write a worker pool for promises.")
        self.assertIn("JavaScript Promise", model.call_args.args[0][0]["content"])
        agent.chat("Write a Python function explaining promises.")
        self.assertNotIn("JavaScript Promise", model.call_args.args[0][0]["content"])
        self.assertEqual(
            out["diagnostics"]["requests"][0]["reserved"], CODE_OUTPUT + 128
        )

    def test_coding_contract_stays_in_user_message(self):
        model = Mock(return_value="example")
        agent = MemoryAgent(self.s, model)
        original = "Write a typed Python class with an isEmpty method."
        agent.chat(original)
        messages = model.call_args.args[0]
        self.assertNotIn("isEmpty", messages[0]["content"])
        self.assertIn("snake_case: isEmpty.", messages[-1]["content"])
        self.assertIn("-> None", messages[-1]["content"])
        self.assertEqual(agent.store.tail(1)[0]["content"], original)
        agent.chat("Implement a pool for concurrent promises.")
        self.assertIn("Wait for all workers", model.call_args.args[0][-1]["content"])

    def test_failure_echo_is_not_a_successful_response(self):
        model = Mock(side_effect=[command("unknown"), "Invalid tool request."])
        out = MemoryAgent(self.s, model).chat("Please assist")
        self.assertEqual(out["status"], "tool")
        self.assertFalse(out["answer"])

    def test_wrapped_tool_is_neither_executed_nor_displayed(self):
        wrapped = "Let me do that.\n" + command("get_current_datetime")
        model = Mock(side_effect=[wrapped, "No lookup needed."])
        agent = MemoryAgent(self.s, model)
        agent.tools.run_tool = Mock()
        out = agent.chat("Good morning")
        self.assertEqual(out["answer"], "No lookup needed.")
        self.assertEqual(out["actions"][0]["tool"], "invalid_request")
        self.assertNotIn(wrapped, str(model.call_args))
        model.side_effect = [wrapped, wrapped]
        self.assertEqual(agent.chat("Hello again")["status"], "tool")
        agent.tools.run_tool.assert_not_called()

    def test_recall_retry_requires_valid_arguments(self):
        bad = command("recall_search", query="journal", limit=1, cursor="")
        good = command("recall_search", query="journal", limit="1")
        model = Mock(side_effect=[bad, good, "No journal."])
        out = MemoryAgent(self.s, model).chat("Find my previous journal")
        self.assertEqual(
            [a["tool"] for a in out["actions"]], ["invalid_request", "recall_search"]
        )
        self.assertEqual(out["usage"]["pages"], 1)
        self.assertIn("Quote all numbers", str(model.call_args_list[1]))

    def test_event_order(self):
        model = Mock(
            side_effect=[
                command("request_heartbeat"),
                "ok",
                "ready",
                command("yield_control"),
                "new answer",
            ]
        )
        agent = MemoryAgent(self.s, model, research=True, timers=True)
        self.assertEqual(agent.chat("tick", "timer-id", event="timer")["status"], "ok")
        self.assertEqual(
            agent.chat("trim", "warn-id", event="memory_warning")["status"], "ok"
        )
        self.assertEqual(agent.chat("pause", "yield-id")["status"], "yielded")
        self.assertTrue(agent.chat("pause", "yield-id")["cached"])
        self.assertEqual(model.call_count, 4)
        self.assertEqual(agent.chat("next event", "new-id")["answer"], "new answer")
        events = agent.store.events()
        self.assertEqual(len({item["eid"] for item in events}), len(events))
        self.assertEqual(
            [item["kind"] for item in events if item["mid"] == "timer-id"],
            ["timer", "call", "result", "assistant", "context"],
        )
        self.assertEqual(
            [item["kind"] for item in events if item["mid"] == "warn-id"],
            ["memory_warning", "assistant", "context"],
        )
        self.assertEqual(
            [item["kind"] for item in events if item["operation"] == "yield-id"],
            ["user", "yield"],
        )
        self.assertNotIn("tick", str(agent.store.tail()))
        self.assertNotIn("trim", str(agent.store.tail()))
        self.assertEqual(
            agent.store.events(), MemoryAgent(self.s, model).store.events()
        )

    def test_distinct_budgets(self):
        tool = command("get_current_datetime")
        agent = MemoryAgent(self.s, Mock(side_effect=[tool, "finished"]))
        out = agent.chat("/teach dates", budget=2)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["usage"]["commands"], 1)
        self.assertEqual(out["usage"]["model_calls"], 2)
        self.assertEqual(out["usage"]["actions"], 2)
        self.assertEqual(out["usage"]["effects"], 1)
        for cmd in ("/mode Code Reviewer", "/calc 8", "/clear", "/note fact"):
            self.assertEqual(agent.chat(cmd, budget=0)["status"], "limit")
        agent.model = Mock(
            side_effect=[
                command("recall_search", query="*"),
                command("recall_search", query="*", cursor="start", limit="2"),
                "wrong",
            ]
        )
        self.assertEqual(agent.chat("first page twice")["status"], "limit")
        self.assertEqual(agent.model.call_count, 2)
        self.assertEqual(agent.chat("deep", budget=4)["status"], "invalid")
        research = MemoryAgent(
            replace(self.s, cfg=Settings(context=16384)),
            Mock(
                side_effect=[command("recall_search", query=str(i)) for i in range(6)]
                + ["finished"]
            ),
            research=True,
        )
        deep = research.chat("deep", budget=6)
        self.assertEqual(deep["answer"], "finished")
        self.assertEqual(deep["usage"]["pages"], 6)
        self.assertEqual(deep["usage"]["model_calls"], 7)
        self.assertIn("work_id", agent.chat("tick", event="timer"))

    def test_stop_during_tool_and_upload(self):
        from src.agent import control
        from src.retrieval.documents import Documents
        from src.files.uploads import receive_files
        from types import SimpleNamespace

        entered, release = threading.Event(), threading.Event()

        def blocked(*args, **kwargs):
            entered.set()
            release.wait(3)
            return "late"

        def embed(texts):
            blocked()
            return [[1.0] + [0.0] * 383 for _ in texts]

        docs = Documents(self.s, embed)
        agent = MemoryAgent(self.s, self.model, docs)
        agent.tools.run_tool = blocked
        path = self.s.cfg.ui_root / ".files" / "fact.txt"
        path.parent.mkdir(parents=True)
        path.write_text("A test document for interrupted processing.")
        item = SimpleNamespace(path=str(path), name=path.name)
        with ThreadPoolExecutor(2) as pool:
            for upload in (False, True):
                entered.clear()
                release.clear()
                work = control.Work.new()
                try:
                    if upload:
                        job = pool.submit(
                            control.submitted,
                            work,
                            receive_files,
                            self.s,
                            docs,
                            [item],
                            "",
                            work.stop,
                        )
                    else:
                        job = pool.submit(agent.chat, "/calc 8", work=work)
                    self.assertTrue(entered.wait(2))
                    work.stop.set()
                    if upload:
                        with self.assertRaises(InterruptedError):
                            job.result(0.6)
                    else:
                        self.assertEqual(job.result(0.6)["status"], "cancelled")
                finally:
                    release.set()
        self.assertFalse(agent.store.tail())
        self.assertFalse(docs.inventory())
        self.model.assert_not_called()

    def test_busy_store_and_search_retry(self):
        from src.agent import control
        import sqlite3
        from contextlib import closing

        agent = MemoryAgent(self.s, self.model)
        work = control.Work.new(timeout=3)
        with (
            ThreadPoolExecutor(1) as pool,
            closing(sqlite3.connect(self.s.database)) as handle,
        ):
            handle.execute("BEGIN IMMEDIATE")
            pending = pool.submit(agent.chat, "busy", work=work)
            time.sleep(0.1)
            work.stop.set()
            self.assertEqual(pending.result(0.6)["status"], "cancelled")
        agent = MemoryAgent(replace(self.s, cfg=Settings(online=True)), self.model)
        agent.tools.provider = Mock(side_effect=TimeoutError("private"))
        first = agent.chat("/search facts", "requested")
        self.assertEqual(first["status"], "timeout")
        self.assertFalse(first["retryable"])
        self.assertNotIn("private", str(first))
        self.assertEqual(
            agent.chat("/search facts", "requested")["status"], "uncertain"
        )
        agent.tools.provider.assert_called_once()
        self.model.assert_not_called()

    def test_math_feedback(self):
        bad = command("evaluate_math_expression", expression="1/0")
        fixed = command("evaluate_math_expression", expression="6/3")
        model = Mock(side_effect=[bad, fixed, "two"])
        agent = MemoryAgent(self.s, model)
        self.assertEqual(agent.chat("/calc 1/0")["status"], "invalid")
        self.assertEqual(agent.chat("/calc 4+")["status"], "invalid")
        self.assertEqual(agent.chat("/calc 4+1", budget=0)["status"], "limit")
        agent.store.settings(retrieval=False)
        out = agent.chat("calculate", budget=2)
        self.assertEqual(out["answer"], "two")
        self.assertEqual([a["completed"] for a in out["actions"]], [False, True])
        self.assertIn("invalid_arguments", str(model.call_args_list[1]))
        self.assertNotIn("search_knowledge_base", str(model.call_args_list[0]))
        self.assertNotIn("perform_web_search", str(model.call_args_list[0]))
        self.assertIn("Final answer only", str(model.call_args))
        agent.model = Mock(
            side_effect=[command("evaluate_math_expression", bad="x"), fixed, "two"]
        )
        self.assertEqual(agent.chat("fix it")["answer"], "two")

    def test_native_and_control(self):
        native = dict(
            done=True,
            done_reason="stop",
            message={
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "evaluate_math_expression",
                            "arguments": {"expression": "4*4"},
                        }
                    }
                ],
            },
        )
        model = Mock(side_effect=[native, "sixteen"])
        out = MemoryAgent(self.s, model).chat("test")
        self.assertEqual(out["answer"], "sixteen")
        self.assertEqual(out["diagnostics"]["requests"][0]["protocol"], "native")
        self.assertEqual(
            MemoryAgent(self.s, model).chat("tick", event="timer")["status"], "denied"
        )
        scripted = Mock(
            side_effect=[command("request_heartbeat"), "ok", command("yield_control")]
        )
        research = MemoryAgent(self.s, scripted, research=True, timers=True)
        self.assertEqual(
            research.chat("tick", event="timer", budget=16)["answer"], "ok"
        )
        self.assertIn("heartbeat", str(scripted.call_args))
        self.assertEqual(research.chat("pause", "yield")["status"], "yielded")
        self.assertTrue(research.chat("pause", "yield")["cached"])
        kinds = [x["kind"] for x in research.store.events()]
        self.assertIn("timer", kinds)
        self.assertIn("yield", kinds)
        self.assertEqual(scripted.call_count, 3)

    def test_deadline(self):
        gate = threading.Event()
        agent = MemoryAgent(self.s, lambda messages: gate.wait(2) and "late")
        try:
            start = time.monotonic()
            self.assertEqual(agent.chat("delayed", timeout=0.2)["status"], "timeout")
            self.assertLess(time.monotonic() - start, 1)
            agent.tools.run_tool = lambda *args, **kwargs: gate.wait(2) and "late"
            self.assertEqual(agent.chat("/calc 2+3", timeout=0.2)["status"], "timeout")
        finally:
            gate.set()
        self.assertFalse(agent.store.tail())

    def test_transport_stop(self):
        from src.tests.support import transport_clock

        arm = transport_clock(self)
        from unittest.mock import patch
        from src.agent import control, prompt
        import httpx

        entered, closed = threading.Event(), threading.Event()
        requests = []

        async def stalled(request):
            requests.append(request.url.host)
            entered.set()
            try:
                await asyncio.sleep(5)
                return httpx.Response(
                    200, json={"message": {"content": "late"}, "done": True}
                )
            finally:
                closed.set()

        original = httpx.AsyncClient

        def client(**kwargs):
            return original(transport=httpx.MockTransport(stalled), **kwargs)

        async def run():
            agent = MemoryAgent(self.s)
            with (
                patch(
                    "src.core.health.model_identity",
                    return_value={"model_digest": "test"},
                ),
                patch("src.agent.prompt.local_counter", return_value=prompt.cost),
                patch("src.agent.runtime.httpx.AsyncClient", side_effect=client),
            ):
                for timeout in (False, True):
                    entered.clear()
                    closed.clear()
                    work = control.Work.new(timeout=20)
                    task = asyncio.create_task(agent.achat("hold", work=work))
                    self.assertTrue(await asyncio.to_thread(entered.wait, 12))
                    if timeout:
                        arm(work)
                    else:
                        work.stop.set()
                    result = await asyncio.wait_for(task, 1.5)
                    self.assertEqual(
                        result["status"], "timeout" if timeout else "cancelled"
                    )
                    self.assertEqual(work.stop.is_set(), not timeout)
                    self.assertTrue(await asyncio.to_thread(closed.wait, 0.6))
                self.assertEqual(requests, ["127.0.0.1"] * 2)
                self.assertFalse(agent.store.tail())

        asyncio.run(run())

    def test_four_waits(self):
        waiting = [threading.Event() for _ in range(4)]
        release = threading.Event()
        stop = [threading.Event() for _ in range(4)]

        def slow(index):
            def model(messages):
                waiting[index].set()
                release.wait(5)
                return "late"

            return MemoryAgent(replace(self.s, thread=f"t{index}"), model)

        async def run():
            agents = [slow(i) for i in range(4)]
            tasks = [
                asyncio.create_task(agent.achat("slow", stop=signal))
                for agent, signal in zip(agents, stop)
            ]
            try:
                for latch in waiting:
                    self.assertTrue(await asyncio.to_thread(latch.wait, 3))
                start = time.monotonic()
                out = await MemoryAgent(self.s, self.model).achat("/calc 7+1")
                self.assertEqual(out["answer"], "8")
                self.assertLess(time.monotonic() - start, 1)
                start = time.monotonic()
                for signal in stop:
                    signal.set()
                outcomes = await asyncio.gather(*tasks)
                self.assertTrue(all(out["status"] == "cancelled" for out in outcomes))
                self.assertEqual(len({r["work_id"] for r in outcomes}), 4)
                latency = time.monotonic() - start
                print("Four cancellations, ms", round(1000 * latency, 1))
                self.assertLess(latency, 0.6)
            finally:
                release.set()
            for agent in agents:
                self.assertFalse(agent.store.tail())

        asyncio.run(run())

    def test_queue_timeout(self):
        agent = MemoryAgent(self.s, self.model)
        with agent.lock, ThreadPoolExecutor(1) as pool:
            result = pool.submit(agent.chat, "delayed", timeout=0.1).result(1)
        self.assertEqual(result["status"], "timeout")
        self.model.assert_not_called()
