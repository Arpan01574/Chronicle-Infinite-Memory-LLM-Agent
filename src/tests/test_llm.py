"""Run real ChatOllama against synthetic HTTP replies, with no Ollama daemon."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from src.agent import prompt, control
from src.agent.runtime import MemoryAgent
from src.core.config import Settings, HOST
from src.core.identity import local_session


def completion(content="", **changes):
    body = dict(
        model="test",
        done=True,
        done_reason="stop",
        prompt_eval_count=44,
        eval_count=8,
        load_duration=10,
        prompt_eval_duration=24,
        eval_duration=36,
        total_duration=70,
        message=dict(role="assistant", content=content),
    )
    return {**body, **changes}


class Adapter(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "owner.json").write_text('{"owner":"reader"}', encoding="utf8")
        self.cfg = Settings(root=root, model="test")
        self.agent = MemoryAgent(local_session(self.cfg, "transport"))
        self.incoming = []
        self.results = []
        self.entered = threading.Event()
        self.release = threading.Event()
        test = self

        class Script(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                test.incoming.append(
                    (self.path, "Authorization" in self.headers, json.loads(data))
                )
                test.entered.set()
                reply = test.results.pop(0) if test.results else 500
                if reply == "stall":
                    test.release.wait(6)
                    return
                code = reply if type(reply) is int else 200
                self.send_response(code)
                if code == 307:
                    self.send_header("Location", "/redirect")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(reply if code == 200 else {"error": "scripted"}).encode()
                )

        server = ThreadingHTTPServer((HOST, 0), Script)
        self.addCleanup(server.server_close)
        worker = threading.Thread(
            target=server.serve_forever, args=(0.03,), daemon=True
        )
        worker.start()
        self.addCleanup(worker.join, 3)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.url = f"http://{HOST}:{server.server_port}"
        self.enterContext(
            patch.dict(
                os.environ,
                LANGCHAIN_TRACING_V2="true",
                LANGSMITH_TRACING="true",
                LANGSMITH_ENDPOINT=self.url + "/traces",
                LANGCHAIN_ENDPOINT=self.url + "/traces",
                LANGSMITH_API_KEY="synthetic",
                OLLAMA_API_KEY="synthetic",
                OLLAMA_HOST=self.url + "/other",
                HTTP_PROXY=self.url + "/proxy",
                NO_PROXY="",
            )
        )
        self.enterContext(
            patch(
                "src.core.health.model_identity",
                return_value={"model_digest": "scripted"},
            )
        )
        self.enterContext(
            patch("src.agent.prompt.local_counter", return_value=prompt.cost)
        )
        self.enterContext(patch("src.agent.llm.OLLAMA", self.url))

    def test_inferred_answers_offer_only_visible_sentences(self):
        from src.agent.llm import document_format
        from src.retrieval.evidence import sentence_choices, supported

        hit = dict(
            id="a.0", text="The budget is 80 credits. Split it in half.\n\nPhase two."
        )
        choices = sentence_choices("What is the budget?", [hit])
        shape = document_format([hit], {}, sentences=choices)
        quote = shape["properties"]["claims"]["items"]["properties"]["quote"]
        self.assertEqual(quote["enum"], ["The budget is 80 credits."])
        self.assertEqual(
            sentence_choices("What does the plan say?", [hit]),
            ["The budget is 80 credits.", "Split it in half.", "Phase two."],
        )
        self.assertFalse(sentence_choices("Who is the vendor?", [hit]))
        self.assertFalse(
            sentence_choices("What is the budget and how is it split?", [hit])
        )
        self.assertEqual(
            supported("The budget is 15 credits.", "What is the budget?", [hit])[2],
            "unsupported",
        )

    def test_pdf_introduction_cannot_displace_a_requested_field(self):
        from src.retrieval.evidence import sentence_choices

        budget = "The total budget for the festival is INR 50,000."
        hit = {"text": "Festival\nThe festival opens in May.\n" + budget}
        self.assertEqual(
            sentence_choices("What is the festival budget?", [hit]), [budget]
        )
        self.assertEqual(
            sentence_choices(
                "What is the budget?", [hit, {"text": "The budget is $90."}]
            ),
            [budget, "The budget is $90."],
        )

    def test_grounded_decoding_contract(self):
        from src.agent.llm import document_format, generate
        from src.retrieval.evidence import supported

        hit = dict(id="current.4", text="The light is blue.")
        shape = document_format([hit], {"search_knowledge_base": ("query",)})
        answer, search = shape["anyOf"]
        self.assertEqual(answer, document_format([hit], {}))
        with self.assertRaises(ValueError):
            document_format([], {})
        item = answer["properties"]["claims"]["items"]
        self.assertEqual(item["properties"]["id"]["enum"], ["current.4"])
        self.assertEqual(search["properties"]["tool"]["const"], "search_knowledge_base")
        self.assertEqual(search["properties"]["args"]["required"], ["query"])
        self.assertIn("offset", search["properties"]["args"]["properties"])
        self.results.append(
            completion('{"claims":[{"id":"old.4","quote":"It is red."}]}')
        )
        reply = generate(self.cfg, [{"role": "user", "content": "What color?"}], shape)
        self.assertEqual(self.incoming[0][2]["format"], shape)
        self.assertEqual(
            supported(reply["message"]["content"], "What color?", [hit])[2],
            "unsupported",
        )

    def test_chat_and_tool_history(self):
        from langchain_ollama import ChatOllama
        from langchain_core.messages import SystemMessage, ToolMessage

        original = ChatOllama.ainvoke
        passed = []

        async def record(model, messages, **kwargs):
            passed.append(messages)
            return await original(model, messages, **kwargs)

        self.enterContext(patch.object(ChatOllama, "ainvoke", record))
        self.results.extend(
            [
                completion("Hello"),
                completion(
                    message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "math_01",
                                "function": {
                                    "name": "evaluate_math_expression",
                                    "arguments": {"expression": "8*5"},
                                },
                            }
                        ],
                    }
                ),
                completion("forty"),
            ]
        )
        self.assertEqual(self.agent.chat("hi")["answer"], "Hello")
        out = self.agent.chat("multiply eight by five")
        self.assertEqual(out["answer"], "forty")
        self.assertEqual(out["usage"]["model_calls"], 2)
        self.assertEqual(len(self.incoming), 3)
        self.assertEqual(len(passed), 3)
        for (route, auth, body), objects in zip(self.incoming, passed, strict=True):
            self.assertEqual((route, auth), ("/api/chat", False))
            self.assertFalse(body["stream"])
            self.assertFalse(body.get("tools"))
            self.assertEqual(body["model"], self.cfg.model)
            self.assertEqual(body["options"]["num_ctx"], self.cfg.context)
            self.assertEqual(body["options"]["num_predict"], prompt.OUTPUT)
            self.assertEqual(body["options"]["temperature"], 0)
            self.assertIsInstance(objects[0], SystemMessage)
            self.assertEqual(
                [m.content for m in objects], [m["content"] for m in body["messages"]]
            )
            self.assertIn("You are Chronicle.", objects[0].content)
        self.assertIsInstance(passed[2][-1], ToolMessage)
        self.assertEqual(passed[2][-1].tool_call_id, "math_01")
        history = self.incoming[2][2]["messages"]
        self.assertEqual([m["role"] for m in history[-2:]], ["assistant", "tool"])
        self.assertEqual(
            json.loads(history[-2]["content"])["args"], {"expression": "8*5"}
        )
        self.assertIn("40", history[-1]["content"])
        self.assertIn("Hello", [row["content"] for row in history])
        stats = out["diagnostics"]["requests"][0]
        self.assertEqual(
            (stats["protocol"], stats["reason"], stats["input"], stats["output"]),
            ("native", "stop", 44, 8),
        )
        self.assertEqual(
            stats["duration_ns"], dict(total=70, load=10, prompt_eval=24, eval=36)
        )
        self.assertNotIn("math_01", str(out["diagnostics"]))

    def test_summary_and_json_followup(self):
        import numpy as np
        from src.retrieval.evidence import Selection

        call = {"tool": "evaluate_math_expression", "args": {"expression": "5+2"}}
        self.results.extend([completion(json.dumps(call)), completion("seven")])
        result = self.agent.chat("please add five and two")
        self.assertEqual(result["answer"], "seven")
        history = self.incoming[1][2]["messages"]
        self.assertEqual(json.loads(history[-2]["content"]), call)
        self.assertEqual(history[-1]["role"], "tool")
        source = self.cfg.root / "sample.md"
        source.write_text("Silver costs seven credits.", encoding="utf8")
        docs = self.agent.library()
        docs.embed = lambda batch: np.ones((len(batch), 384))
        version = docs.add(source, source.name)["version"]
        self.results.append(
            completion(
                json.dumps(
                    {"claims": [{"id": version + ".0", "quote": "seven credits"}]}
                )
            )
        )
        out = self.agent.chat(
            "/summarize", selected=Selection({source.name: version}, summary=True)
        )
        self.assertEqual(out["status"], "ok")
        self.assertIn("seven credits", out["answer"])
        self.assertEqual(len(self.incoming), 3)
        self.assertIn(
            "Summarize each passage", self.incoming[-1][2]["messages"][0]["content"]
        )

    def test_maintenance_transport_and_budget(self):
        for i in range(5):
            self.agent.store.save(str(i), "q" * 230, "a" * 230)
        self.results.extend(
            [completion("A short outline"), completion("A current answer")]
        )
        response = self.agent.chat("What next?", budget=1)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["usage"]["maintenance_calls"], 1)
        self.assertEqual(response["usage"]["model_calls"], 2)
        self.assertEqual(
            [path for path, _, _ in self.incoming], ["/api/chat", "/api/chat"]
        )
        self.assertIn("Summarize the oldest", str(self.incoming[0]))
        self.assertIn("A short outline", str(self.incoming[1]))
        self.assertNotIn("What next?", str(self.incoming[0]))
        self.assertIn("What next?", str(self.incoming[1]))
        self.assertNotIn("evaluate_math_expression", str(self.incoming[1]))

    def test_disallow_remote_endpoint(self):
        for name in ("model:cloud", "MODEL:Cloud", "remote-cloud ", "model-CLOUD"):
            with self.assertRaises(ValueError):
                Settings(root=self.cfg.root, model=name)
        with patch("src.agent.llm.OLLAMA", "https://example.invalid"):
            self.assertEqual(self.agent.chat("hello")["status"], "provider")
        self.assertFalse(self.incoming)

    def test_fails_closed(self):
        for response, status in [
            (completion("cut", done_reason="length"), "truncated"),
            (completion("no", done=False), "truncated"),
            (completion("excess", eval_count=513), "truncated"),
            (completion("bad", prompt_eval_count=True), "provider"),
            (completion("bad", total_duration=-1), "provider"),
            (completion("bad", done_reason="alien"), "provider"),
            (completion(message={"role": "user", "content": "bad"}), "provider"),
            (
                completion(message={"role": "assistant", "tool_calls": [{}, {}]}),
                "provider",
            ),
            (404, "missing_model"),
            (503, "provider"),
            (307, "provider"),
        ]:
            with self.subTest(status=status, case=len(self.incoming)):
                self.results.append(response)
                before = len(self.incoming)
                self.assertEqual(self.agent.chat("hello")["status"], status)
                self.assertEqual(len(self.incoming), before + 1)
                self.assertFalse(self.agent.store.tail())

    def test_stop_and_deadline(self):
        from src.tests.support import transport_clock

        arm = transport_clock(self)
        from concurrent.futures import ThreadPoolExecutor
        import langchain_ollama

        self.assertTrue(langchain_ollama.ChatOllama)
        for timed in (False, True):
            self.entered.clear()
            self.results.append("stall")
            work = control.Work.new(timeout=20)
            with ThreadPoolExecutor(max_workers=1) as pool:
                call = pool.submit(self.agent.chat, "wait", work=work)
                self.assertTrue(self.entered.wait(12))
                if timed:
                    arm(work)
                else:
                    work.stop.set()
                self.assertEqual(
                    call.result(2)["status"], "timeout" if timed else "cancelled"
                )
        self.assertFalse(self.agent.store.tail())
