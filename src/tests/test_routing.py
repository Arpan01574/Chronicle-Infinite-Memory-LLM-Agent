"""One routing matrix shared by API, CLI and headless UI checks."""

from pathlib import Path
import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import initialize
from src.core.service import Endpoint, exclusive, published
from src.tests.test_backend import serve


SOURCE = "Harbor has nine boats."
FIND = "/search-docs " + SOURCE
CASES = [
    ("/calc sqrt(81)", "9.0", 0, 0),
    ("Calculate 24 / 6", "4.0", 0, 0),
    (FIND, "Matching passages", 1, 0),
    ("Hello there", "Hello from Chronicle", 0, 1),
    ("From my files, " + SOURCE, "Harbor has nine boats.", 1, 1),
    ("/ask " + SOURCE, "Harbor has nine boats.", 1, 1),
    ("/ask Which orchids bloom in April?", "No relevant evidence", 1, 0),
    ("Look up the harbor", "Harbor has nine boats.", 1, 2),
]


def scripted(messages):
    last = messages[-1]
    if last["content"] == "Hello there":
        return "Hello from Chronicle"
    if last["content"] == "Look up the harbor":
        return json.dumps({"tool": "search_knowledge_base", "args": {"query": SOURCE}})
    return SOURCE


def embed(texts):
    return [
        [0.0, 1.0] + [0.0] * 382 if "orchid" in text else [1.0, 0.0] + [0.0] * 382
        for text in texts
    ]


class Routes(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Settings(root=root / "workspace")
        password = secrets.token_urlsafe(24)
        initialize(self.cfg, "owner", password)
        self.enterContext(exclusive(self.cfg.root))
        self.api, app = self.enterContext(serve(self.cfg))
        backend = app.backend
        self.enterContext(
            published(
                self.cfg,
                Endpoint(self.api.base_url.port, backend.proof, backend.operator),
            )
        )
        token = self.api.post(
            "sessions", json={"username": "owner", "password": password}
        ).json()["token"]
        self.api.headers["Authorization"] = "Bearer " + token
        self.model = Mock(side_effect=scripted)
        backend.agent = lambda s: MemoryAgent(s, self.model, Documents(s, embed))
        self.backend = backend
        self.api.post("threads", json={"id": "lab"}).raise_for_status()
        self.base = "threads/lab/"
        self.add("harbor.txt", SOURCE)

    def add(self, name, text):
        return (
            self.api.post(
                self.base + "documents",
                content=text.encode(),
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Document-Name": name,
                },
            )
            .raise_for_status()
            .json()
        )

    def send(self, query, **options):
        return self.api.post(
            self.base + "turns",
            json={"operation": uuid4().hex, "prompt": query, **options},
        ).json()

    def test_implicit_file_question_uses_grounded_route_before_generation(self):
        fact = "The budget for Project Aurora is INR 250,000."
        self.add("brief.txt", fact)
        self.model.side_effect = [fact, fact, fact]
        for question in (
            "What is Aurora’s budget?",
            "How much was allocated to Aurora?",
            "Aurora budget?",
        ):
            with self.subTest(question=question):
                out = self.send(question)
                route = out["routing"]
                self.assertEqual(route["route"], "grounded")
                self.assertEqual(route["retriever_calls"], 1)
                self.assertEqual(route["generation_calls"], 1)
                self.assertEqual(out["support"], "supported")
                self.assertIn("brief.txt", out["answer"])
                self.assertNotIn(SOURCE, str(self.model.call_args))
                self.assertNotIn("Aurora", str(route))
                self.assertNotIn("working_append", str(self.model.call_args))

    def test_inferred_search_requires_live_thread_and_retrieval(self):
        self.add("project-aurora.md", "The budget is INR 250,000.")
        self.model.side_effect = lambda messages: "General answer"
        question = "What is Aurora's budget?"
        for text in (
            "What is the capital of India?",
            "What are technical skills?",
            "What is my name?",
            "Write a budget class in Python.",
            "Can you write Python code for Aurora?",
            "What did we discuss about Aurora?",
        ):
            out = self.send(text)
            self.assertEqual(out["routing"]["route"], "chat")
            self.assertEqual(out["routing"]["retriever_calls"], 0)
            self.assertNotIn("250,000", str(self.model.call_args))
        settings = self.api.get(self.base + "settings").json()
        self.api.patch(
            self.base + "settings",
            json={"revision": settings["revision"], "retrieval": False},
        ).raise_for_status()
        self.assertEqual(self.send(question)["routing"]["route"], "chat")
        self.assertEqual(self.send("From my files, " + question)["status"], "disabled")
        self.api.post("threads", json={"id": "unrelated"}).raise_for_status()
        self.base = "threads/unrelated/"
        self.assertEqual(self.send(question)["routing"]["route"], "chat")
        self.assertNotIn("250,000", str(self.model.call_args))

    def test_named_file_beats_generic_overlap_and_explicit_scope_wins(self):
        aurora = "The Project Aurora budget is INR 250,000."
        other = "The project budget is INR 90,000."
        self.add("aurora.txt", aurora)
        version = self.add("other.txt", other)["version"]
        self.model.side_effect = [aurora, other]
        out = self.send("What is the budget for Project Aurora?")
        self.assertEqual(out["support"], "supported")
        self.assertNotIn(other, str(self.model.call_args))
        self.assertIn("aurora.txt", out["answer"])
        out = self.send("What is the project budget?", versions=[version])
        self.assertIn("other.txt", out["answer"])

    def test_topic_match_keeps_other_sources_in_the_chat_eligible(self):
        self.add("times.txt", "The Lark ferry departs at noon.")
        dock = "Passengers board at dock eight."
        self.add("boarding.txt", dock)
        self.model.side_effect = [dock]
        out = self.send("Where do passengers board the Lark ferry?")
        self.assertEqual(out["routing"]["route"], "grounded")
        self.assertEqual(out["support"], "supported")
        self.assertIn("boarding.txt", out["answer"])

    def test_matching_balances_topic_overlap_and_unrelated_names(self):
        from src.retrieval.evidence import question_terms, source_match

        def match(question):
            return source_match(
                question_terms(question),
                "brief.txt",
                "The project budget is 15. The ferry visits Lark harbor.",
            )

        self.assertEqual(match("What is the project budget?"), "topic")
        self.assertEqual(match("Which ferry visits the harbor?"), "topic")
        self.assertEqual(match("Give the ferry's harbor stop."), "topic")
        self.assertEqual(
            source_match(
                question_terms("When is Cedar Bay open?"),
                "notice.txt",
                "Cedar Bay opens at noon.",
            ),
            "topic",
        )
        self.assertIsNone(match("What is the budget for Project Aurora?"))
        self.assertIsNone(match("What is the capital of India?"))

    def test_skills_lookup_stays_in_chat_and_profile_notes_are_opt_in(self):
        fact = "Programming languages include Python and SQL."
        self.add("work.txt", fact)
        self.model.side_effect = [fact, "I use Rust."]
        question = "What are my technical skills?"
        out = self.send(question)
        self.assertEqual(out["routing"]["route"], "grounded")
        self.assertEqual(out["support"], "supported")
        self.assertIn("work.txt", out["answer"])
        self.assertNotIn(SOURCE, str(self.model.call_args))
        self.api.post("threads", json={"id": "blank"}).raise_for_status()
        self.base = "threads/blank/"
        blank = self.send(question)
        self.assertIn("Reopen", blank["answer"])
        self.assertNotIn("Python", blank["answer"])
        self.assertEqual(blank["routing"]["generation_calls"], 0)
        self.assertIn("/status", self.send("/ask " + question)["answer"])
        self.base = "threads/lab/"
        self.assertEqual(self.send("/note I use Rust.")["status"], "ok")
        self.base = "threads/blank/"
        self.assertIn("Rust", self.send(question)["answer"])
        self.assertIn("Rust", str(self.model.call_args))
        self.assertNotIn(fact, str(self.model.call_args))

    def test_implicit_file_miss_does_not_fall_back_to_a_guess(self):
        self.add("orchid-trail.txt", "Blossoms open in May.")
        out = self.send("When does the orchid trail close?")
        self.assertEqual(out["routing"]["route"], "grounded")
        self.assertEqual(out["support"], "no_match")
        self.assertEqual(out["routing"]["generation_calls"], 0)
        self.model.assert_not_called()

    def test_matrix(self):
        for transport in ("api", "cli"):
            if transport == "cli":
                self.send("/clear")
            for prompt, expected, retrieval, generation in CASES:
                with self.subTest(transport=transport, prompt=prompt):
                    self.model.reset_mock()
                    if transport == "api":
                        out = self.send(prompt)
                        self.assertEqual(out["status"], "ok")
                        answer = out["answer"]
                        route = out["routing"]
                        if prompt == FIND:
                            self.assertTrue(out["citations"])
                            self.assertIn("harbor.txt", answer)
                    else:
                        response = subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                "-m",
                                "src.engine",
                                "--thread",
                                "lab",
                                "--trace",
                                "--ask",
                                prompt,
                            ],
                            env=dict(os.environ, CHRONICLE_HOME=str(self.cfg.root)),
                            capture_output=True,
                            timeout=45,
                            text=True,
                        )
                        self.assertEqual(response.returncode, 0, response.stderr[-250:])
                        answer = response.stdout
                        route = json.loads(response.stderr.strip().splitlines()[-1])
                    self.assertIn(expected, answer)
                    self.assertEqual(
                        (
                            route["retriever_calls"],
                            route["chroma_queries"],
                            route["generation_calls"],
                        ),
                        (retrieval, retrieval, generation),
                    )
                    self.assertEqual(self.model.call_count, generation)
                    self.assertNotIn("Harbor", str(route))
                    if prompt == "Hello there":
                        self.assertNotIn(SOURCE, str(self.model.call_args))

    def test_natural_requests_only_select_read_only_actions(self):
        from src.agent.runtime import plain_request

        for text in (
            "Calculate my savings",
            "Calculate print(2)",
            "Calculate 1; 2",
            "Please calculate 1+2",
            "From my files,",
        ):
            self.assertEqual(plain_request(text), text)
        self.assertEqual(
            plain_request("From my files, /forget name"), "/ask /forget name"
        )
        self.assertEqual(plain_request("calculate (4 + 2) * 3?"), "/calc (4 + 2) * 3")

    def test_pages_and_status(self):
        for n in range(4):
            self.add(f"extra{n}.txt", SOURCE + str(n))
        self.model.side_effect = [
            json.dumps(
                {
                    "tool": "search_knowledge_base",
                    "args": {"query": SOURCE, "offset": "3"},
                }
            ),
            SOURCE,
        ]
        result = self.send("/ask " + SOURCE)
        self.assertEqual(result["routing"]["retriever_calls"], 2)
        self.assertEqual(result["routing"]["chroma_queries"], 2)
        self.assertEqual(result["routing"]["generation_calls"], 2)
        self.assertEqual(self.send("/search-docs")["status"], "invalid")
        self.assertEqual(self.send("/search " + SOURCE)["status"], "denied")
        self.api.post("threads", json={"id": "blank"}).raise_for_status()
        self.base = "threads/blank/"
        self.assertEqual(self.send(FIND)["support"], "empty")
        self.model.side_effect = scripted
        self.assertEqual(self.send("Hello there")["answer"], "Hello from Chronicle")
        self.assertNotIn("search_knowledge_base", str(self.model.call_args))
        settings = self.api.get(self.base + "settings").json()
        self.api.patch(
            self.base + "settings",
            json={"revision": settings["revision"], "retrieval": False},
        ).raise_for_status()
        self.assertEqual(self.send(FIND)["status"], "disabled")

    def test_provider_down(self):
        self.backend.agent = lambda s: MemoryAgent(s, documents=Documents(s, embed))
        from src.core.health import ModelUnavailable

        with patch(
            "src.core.health.model_identity",
            side_effect=ModelUnavailable("offline", "offline"),
        ) as discover:
            self.assertEqual(self.send("hello")["status"], "offline")
            discover.reset_mock()
            answer = self.send(FIND)
            self.assertEqual(answer["status"], "ok")
            self.assertIn(SOURCE, answer["answer"])
            discover.assert_not_called()
