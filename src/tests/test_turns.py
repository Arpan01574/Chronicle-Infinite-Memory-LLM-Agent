import dataclasses
from src.tests.support import Sandbox
from src.core.config import Settings
from src.core.session import Session
from src.storage.store import Store


class Turns(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.s = Session(Settings(), "sam", "first")
        self.db1 = Store(self.s)
        self.db1.migrate()

    def test_resume(self):
        other = Store(dataclasses.replace(self.s, thread="second"))
        other.save("1", "secret", "foreign")
        self.db1.settings(mode="Teacher Mode", retrieval=False)
        for n in range(15):
            self.db1.save(str(n), "q" + str(n), "a" + str(n))
        again = Store(self.s)
        self.assertEqual(again.settings()["mode"], "Teacher Mode")
        self.assertEqual(other.settings()["mode"], "General Assistant")
        self.assertEqual(len(again.tail()), 24)
        self.assertNotIn("secret", str(again.tail()))
        self.assertEqual([r["content"] for r in again.tail(1)], ["q14", "a14"])

        from src.agent.runtime import MemoryAgent

        request = MemoryAgent(self.s).messages("next")
        self.assertEqual([x["content"] for x in request[-3:]], ["q14", "a14", "next"])
        self.assertNotIn("foreign", str(request))

    def test_provider_failures_propagate(self):
        from unittest.mock import Mock, patch
        from src.agent.runtime import MemoryAgent
        from src.evaluation.evaluate import succeeded
        import httpx

        agent = MemoryAgent(self.s, Mock())
        for exc, expected in [
            (httpx.ConnectError("private"), "offline"),
            (LookupError(), "missing_model"),
            (TimeoutError(), "timeout"),
        ]:
            agent.model.side_effect = exc
            out = agent.chat("hi")
            self.assertFalse(succeeded(out))
            self.assertEqual(out["status"], expected)
            self.assertNotIn("private", str(out))
        agent.model = Mock(return_value=None)
        self.assertEqual(agent.chat("hi")["status"], "empty")
        agent.model.return_value = "ok"
        with patch.object(agent.store, "save", side_effect=PermissionError):
            self.assertEqual(agent.chat("hi")["status"], "storage")
        library = Mock(session=self.s)
        agent.tools.documents = library
        library.search.return_value = []
        self.assertTrue(succeeded(agent.chat("hi")))
        library.search.side_effect = RuntimeError()
        self.assertEqual(agent.chat("hi")["status"], "ok")
        library.search.assert_not_called()
        self.assertEqual(agent.chat("/ask something")["status"], "retrieval")

    def test_tool_budget_and_terminal_turn(self):
        from unittest.mock import Mock
        from src.agent.runtime import MemoryAgent
        import json

        cmd = lambda n: json.dumps(
            dict(tool="evaluate_math_expression", args=dict(expression=str(n)))
        )
        for n in range(4):
            model = Mock(side_effect=[cmd(i) for i in range(n)] + ["done"])
            agent = MemoryAgent(self.s, model)
            out = agent.chat("prompt", str(n), budget=n)
            self.assertEqual((out["answer"], len(out["actions"])), ("done", n))
            self.assertTrue(agent.chat("prompt", str(n))["cached"])
            self.assertEqual(model.call_count, n + 1)
        for seq, status in [
            ([cmd(1)] * 2, "limit"),
            ([cmd(i) for i in range(4)], "limit"),
            ([""], "empty"),
            ([cmd("1/0")], "tool"),
        ]:
            agent.model = Mock(side_effect=seq)
            self.assertEqual(agent.chat("ask")["status"], status)
        self.assertEqual(len(agent.store.tail()), 8)
        self.assertTrue(all(x["content"] for x in agent.store.tail()))

    def test_cancel(self):
        from src.agent.runtime import MemoryAgent
        import asyncio, threading, time

        ready = threading.Event()

        def slow(messages):
            ready.set()
            time.sleep(5)
            return "late"

        agent = MemoryAgent(self.s, slow)

        async def main():
            stop = threading.Event()
            task = asyncio.create_task(agent.achat("hold", stop=stop))
            self.assertTrue(await asyncio.to_thread(ready.wait, 2))
            start = time.monotonic()
            stop.set()
            other = MemoryAgent(
                dataclasses.replace(self.s, thread="second"), lambda m: "ok"
            )

            async def ping(reader, writer):
                writer.write(b"ok")
                await writer.drain()
                writer.close()

            async with await asyncio.start_server(ping, "127.0.0.1", 0) as server:
                reader, writer = await asyncio.open_connection(
                    "127.0.0.1", server.sockets[0].getsockname()[1]
                )
                self.assertEqual(await reader.read(), b"ok")
                writer.close()
            self.assertEqual((await other.achat("test"))["answer"], "ok")
            self.assertLess(time.monotonic() - start, 1)
            self.assertEqual((await task)["status"], "cancelled")
            self.assertEqual(agent.store.tail(), [])

        asyncio.run(main())

    def test_deduplicated_modes_and_search_names(self):
        from src.agent.runtime import MODES, MemoryAgent
        from unittest.mock import Mock
        from src.agent.tools import REGISTRY

        model = Mock(return_value="hello")
        agent = MemoryAgent(self.s, model)
        for mode in MODES:
            agent.chat("/mode " + mode)
            agent.chat("/mode " + mode)
            for _ in range(2):
                out = agent.chat("help")
                if mode == "Web Researcher":
                    self.assertIn("disabled", out["answer"])
                else:
                    self.assertIn(MODES[mode], model.call_args.args[0][0]["content"])
            self.assertEqual(MemoryAgent(self.s).store.settings()["mode"], mode)
        agent.chat("/teach history")
        self.assertEqual(agent.store.settings()["mode"], "Teacher Mode")
        agent.chat("/mode General Assistant")
        self.assertEqual(agent.store.settings()["mode"], "General Assistant")
        self.assertEqual(len(REGISTRY), 8)
        self.assertIn("T", agent.tools.run_tool("get_current_datetime", {}))
        self.assertIn(
            "const",
            agent.tools.run_tool("fetch_coding_guidelines", dict(language="js")),
        )
        with self.assertRaises(ValueError):
            agent.tools.run_tool("fetch_coding_guidelines", dict(language="fake"))
        self.assertEqual(agent.chat("/calc sqrt(9)")["answer"], "3.0")
        agent.chat("Call me Sam")
        self.assertEqual(agent.store.profile()["name"], "Sam")
        self.assertEqual(agent.chat("/search secret")["status"], "denied")
        online = MemoryAgent(
            dataclasses.replace(self.s, cfg=Settings(online=True)), model
        )
        online.tools.provider = Mock(
            side_effect=[[], RuntimeError(), [dict(href="https://example.org")]]
        )
        self.assertIn("No search", online.chat("/search ok")["answer"])
        self.assertEqual(online.chat("/search ok")["status"], "tool")
        self.assertIn("https://example.org", online.chat("/search ok")["answer"])

    def test_single_pdf_suffix_and_currency(self):
        from src.agent.runtime import MemoryAgent
        from src.files.pdf import render, save_cli
        from pypdf import PdfReader
        from io import BytesIO

        agent = MemoryAgent(self.s)
        for _ in range(2):
            pdf = agent.chat("/pdf Résumé € 45")["pdf"]
            self.assertEqual(pdf["name"], "report.pdf")
            self.assertIn(
                "Résumé € 45",
                PdfReader(BytesIO(pdf["content"])).pages[0].extract_text(),
            )
            self.assertTrue(save_cli(self.s, pdf).exists())
        self.assertEqual(len(list(self.root.rglob("*.pdf"))), 2)
        report = render("Été.PDF", "large " + "W" * 13000)
        self.assertTrue(len(PdfReader(BytesIO(report["content"])).pages) > 1)
        self.assertEqual(report["name"], "Été.pdf")
        with self.assertRaises(ValueError):
            render("../x", "unsafe")

    def test_budget(self):
        from src.agent.prompt import assemble, cost

        small = Settings(context=2048)
        q = "Keep my question"
        history = [
            dict(role="user", content="x" * 500),
            dict(role="assistant", content="y" * 500),
        ]
        items = [
            dict(id=str(i), source="file", page=1, text="z" * 310) for i in range(5)
        ]
        prompts, used = assemble(
            small, "rules", {}, history, q, items, [dict(role="tool", content="ok")]
        )
        self.assertLessEqual(sum(map(cost, prompts)), small.context - 640)
        self.assertIn(q, str(prompts))
        self.assertTrue(0 < len(used) < 5)
        self.assertEqual(prompts[-1]["content"], "ok")
        with self.assertRaises(ValueError):
            assemble(small, "rules", {}, history, "z" * 2000, items, [])
