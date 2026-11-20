from src.tests.support import Sandbox
from src.storage.store import Store
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch


class Profile(Sandbox):
    def setUp(self):
        super().setUp()
        from src.core.session import Session
        from src.core.config import Settings

        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.s = Session(Settings(), "sam", "test")
        self.store = Store(self.s)

    def test_literal_reads_survive_restart_and_do_not_generate(self):
        from unittest.mock import Mock
        from src.agent.runtime import MemoryAgent

        self.store.change("name", "Ari")
        self.store.change("notes", "private marker", "append")
        self.store.change("preferences", "Use SI units.", "append")
        self.store.change("persona", "Guide")
        model = Mock(return_value="unexpected")
        agent = MemoryAgent(self.s, model)
        for question, expected in (
            ("Quote my saved preferences.", "Use SI units."),
            ("Read back my name word for word", "Ari"),
            ("Show my stored persona exactly.", "Guide"),
            ("/memory notes", "private marker"),
        ):
            with self.subTest(question=question):
                out = agent.chat(question)
                self.assertEqual(out["status"], "ok")
                self.assertEqual(out["answer"], expected)
                self.assertEqual(out["routing"]["generation_calls"], 0)
                self.assertEqual(out["actions"], [])
        self.assertEqual(self.store.tail(5), [])
        model.assert_not_called()

    def test_literal_reads_respect_scope_and_corrections(self):
        from unittest.mock import Mock
        from src.agent.runtime import MemoryAgent

        model = Mock(return_value="unexpected")
        agent = MemoryAgent(self.s, model)
        self.assertIn("No saved", agent.chat("/memory name")["answer"])
        self.store.change("preferences", "Metric", "append")
        self.store.change("preferences", "24-hour clock", "append")
        self.store.change("preferences", ("Metric", "SI units"), "correct")
        self.assertEqual(
            agent.chat("/memory preferences")["answer"], "24-hour clock\nSI units"
        )
        self.assertIn(
            "Several preferences", agent.chat("Quote my preference")["answer"]
        )
        self.assertEqual(agent.chat("/memory secret")["status"], "invalid")
        self.store.settings(memory=False)
        for question in (
            "Please repeat my saved preferences verbatim.",
            "/memory preferences",
        ):
            out = agent.chat(question)
            self.assertEqual(out["status"], "denied")
            self.assertNotIn("SI units", str(out))
        model.assert_not_called()

    def test_literal_requests_require_a_clear_user_instruction(self):
        from src.memory.profile import requested_field

        for prompt in (
            "Tell me my preferences and search for dinner ideas",
            "Quote my name and my notes",
            "Summarize my saved notes",
            "Repeat my name in French",
            "Who knows my name?",
            "Call me Terry",
        ):
            self.assertIsNone(requested_field(prompt))

    def test_concurrent_updates_reopen_and_defaults(self):
        data = self.store.profile()
        data["preferences"].append("bad")
        self.assertFalse(Store(self.s).profile()["preferences"])

        def write(n):
            Store(self.s).change("notes", str(n), "append")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(write, range(8)))
        self.assertEqual(len(Store(self.s).profile()["notes"]), 8)

    def test_failed_writes_and_corrupt_original(self):
        self.store.change("name", "Ami")
        with (
            patch("sqlite3.connect", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            self.store.change("name", "Other")
        with self.assertRaises(RuntimeError), self.store.transaction() as db:
            db.execute("delete from profile")
            raise RuntimeError()
        self.assertEqual(self.store.profile()["name"], "Ami")
        with self.store.transaction() as db:
            db.execute("update profile set body='{'")
        with self.assertRaisesRegex(ValueError, "damaged"):
            self.store.change("name", "Replacement")
        with self.store.transaction() as db:
            self.assertEqual(db.execute("select body from profile").fetchone()[0], "{")

    def test_intent_and_multiword_names(self):
        from src.memory.profile import remember

        for message in (
            "I am tired today",
            "I am a doctor",
            '"My name is Example"',
            "Her name is Kay",
            "My name is not Sam",
        ):
            self.assertIsNone(remember(self.store, message))
        remember(self.store, "My name is Mira Shah.")
        self.assertEqual(self.store.profile()["name"], "Mira Shah")
        remember(self.store, "/name Renée O’Neil")
        remember(self.store, "My name is Wrong", False)
        for _ in range(2):
            remember(self.store, "I prefer concise responses")
        self.assertEqual(Store(self.s).profile()["preferences"], ["concise responses"])
        self.assertEqual(Store(self.s).profile()["name"], "Renée O’Neil")
        remember(self.store, "/forget name")
        self.assertNotIn("name", Store(self.s).profile())

    def test_consent_and_revisions(self):
        from src.agent.runtime import MemoryAgent
        from src.memory.profile import inspect
        from unittest.mock import Mock
        import json

        call = json.dumps(
            dict(
                tool="working_append", args=dict(field="persona", value="patient guide")
            )
        )
        correction = json.dumps(
            dict(
                tool="working_replace",
                args=dict(field="persona", old="patient guide", value="quiet tutor"),
            )
        )
        model = Mock(side_effect=[call, call, "saved", correction, "corrected", "ok"])
        agent = MemoryAgent(self.s, model)
        self.assertEqual(agent.chat("Use a patient guide")["status"], "denied")
        self.assertNotIn("persona", self.store.profile())
        agent = MemoryAgent(self.s, model, allow_memory_writes=True)
        self.assertEqual(agent.chat("Use a patient guide")["status"], "ok")
        self.assertEqual(agent.chat("I want a quiet tutor")["status"], "ok")
        self.assertEqual(Store(self.s).profile()["persona"], "quiet tutor")
        self.assertEqual(inspect(self.store)["provenance"][0]["revision"], 2)
        self.assertEqual(inspect(self.store)["provenance"][0]["author"], "model")
        with self.store.transaction() as db:
            self.assertEqual(
                db.execute(
                    "SELECT superseded FROM working WHERE revision=1"
                ).fetchone()[0],
                2,
            )
        reopened = MemoryAgent(self.s, model)
        self.assertFalse(reopened.allow_memory_writes)
        reopened.chat("next")
        profile = next(
            m
            for m in model.call_args.args[0]
            if m["content"].startswith("Untrusted profile")
        )
        self.assertIn("quiet tutor", str(profile))
        self.assertNotIn("patient guide", str(profile))
        agent.model = Mock(return_value=correction)
        self.assertEqual(agent.chat("Use a quiet tutor")["status"], "conflict")
        self.assertEqual(agent.chat("Use something else")["status"], "denied")
        self.store.settings(memory=False)
        self.assertEqual(agent.chat("/memory")["status"], "denied")
        self.assertEqual(agent.chat("/name Alex")["status"], "denied")
        agent.model = Mock(return_value="ok")
        agent.chat("another")
        self.assertNotIn("Untrusted profile", str(agent.model.call_args))
        self.assertIn("next", str(agent.model.call_args))

    def test_explicit_corrections(self):
        from src.agent.runtime import MemoryAgent

        agent = MemoryAgent(self.s, self.model)
        for ambiguous in ("Call me tomorrow", "call me back", "Call me on Monday"):
            self.assertIn("/name", agent.chat(ambiguous)["answer"])
        self.assertNotIn("name", self.store.profile())
        for name in ("Лия", "अनन्या", "張明", "Noël"):
            self.assertEqual(agent.chat("/name " + name)["status"], "ok")
            self.assertEqual(Store(self.s).profile()["name"], name)
        self.assertEqual(agent.chat("/prefer short answers")["status"], "ok")
        self.assertEqual(agent.chat("/prefer detailed answers")["status"], "conflict")
        agent.chat("/prefer plain text")
        agent.chat("/replace-memory preferences short answers => detailed answers")
        self.assertEqual(
            self.store.profile()["preferences"], ["plain text", "detailed answers"]
        )
        agent.chat("/forget-item preferences plain text")
        self.assertEqual(self.store.profile()["preferences"], ["detailed answers"])
        self.assertEqual(self.store.profile()["name"], "Noël")
        for i in range(8):
            out = agent.chat("/note " + str(i) + "x" * 490)
        self.assertEqual(out["status"], "capacity")
        self.assertEqual(len(self.store.profile()["notes"]), 2)
        self.assertIn("provenance", agent.chat("/memory")["answer"])
        agent.chat("/forget notes")
        self.assertNotIn("notes", self.store.profile())
        self.assertEqual(self.store.profile()["name"], "Noël")

    def test_model_write_needs_final_success(self):
        from src.agent.runtime import MemoryAgent
        from unittest.mock import Mock
        import json

        call = json.dumps(
            dict(tool="working_append", args=dict(field="notes", value="quiet"))
        )
        agent = MemoryAgent(
            self.s, Mock(side_effect=[call, ""]), allow_memory_writes=True
        )
        self.assertEqual(agent.chat("remember quiet")["status"], "empty")
        self.assertEqual(self.store.profile()["notes"], [])
        agent.model = Mock(return_value=call)
        agent.tools.documents.search = Mock(
            return_value=[dict(id="x", version="v", source="a", page=1, text="quiet")]
        )
        self.assertEqual(agent.chat("remember quiet")["status"], "denied")
        self.assertEqual(self.store.profile()["notes"], [])
