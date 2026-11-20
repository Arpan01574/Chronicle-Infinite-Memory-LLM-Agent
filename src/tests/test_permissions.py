"""Scripted model requests against real policy, local persistence and synthetic files."""

from unittest.mock import Mock
import json

from src.tests.support import Sandbox
from src.tests.test_evidence import AURORA, claim
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import local_session
from src.files.pdf import render


def request(name, **args):
    return json.dumps({"tool": name, "args": args})


def schema(messages):
    prompt = messages[0]["content"]
    return json.JSONDecoder().raw_decode(
        prompt.split("Tools and parameter names: ", 1)[1]
    )[0]


class Permissions(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        session = local_session(Settings(online=True), "permissions")
        self.docs = Documents(
            session, lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
        )
        from src.retrieval.vectors import owned

        self.enterContext(owned(self.docs.store))
        self.agent = MemoryAgent(
            session,
            self.model,
            self.docs,
            allow_archive_writes=True,
            allow_memory_writes=True,
        )
        self.agent.tools.provider = self.search

    def document(self):
        src = self.root / "budget.pdf"
        src.write_bytes(render("Budget", AURORA)["content"])
        return self.docs.add(src, src.name)["version"]

    def test_greeting_uses_only_enabled_profile_context(self):
        self.agent.chat("/prefer astronomy examples")
        self.agent.store.clear()
        self.model.return_value = "Welcome back."
        self.agent.chat("Please welcome me")
        messages = self.model.call_args.args[0]
        self.assertIn("Personalize greetings", messages[0]["content"])
        self.assertIn("astronomy examples", str(messages))
        self.agent.store.settings(memory=False)
        self.agent.chat("Please welcome me again")
        self.assertNotIn("astronomy examples", str(self.model.call_args))

    def test_zero_and_last_action(self):
        self.model.return_value = "hello"
        self.assertEqual(self.agent.chat("greet", budget=0)["status"], "ok")
        self.assertEqual(schema(self.model.call_args.args[0]), {})
        self.model.side_effect = [
            request("evaluate_math_expression", expression="9"),
            "nine",
        ]
        self.assertEqual(self.agent.chat("calculate", budget=1)["answer"], "nine")
        self.assertIn(
            "evaluate_math_expression", schema(self.model.call_args_list[-2].args[0])
        )
        self.assertEqual(schema(self.model.call_args.args[0]), {})
        self.model.side_effect = [request("recall_search", query="hello")]
        self.assertEqual(self.agent.chat("test", budget=0)["status"], "limit")

    def test_synthetic_document_only_permits_reads(self):
        version = self.document()
        before = self.agent.store.profile()
        for call in (
            request("perform_web_search", query="budget"),
            request("working_append", field="persona", value="guide"),
            request("archive_insert", text="guide"),
            request("save_summary_to_pdf", filename="budget.pdf", content="guide"),
        ):
            with self.subTest(call=call):
                self.model.return_value = call
                out = self.agent.chat("/ask guide to the project budget?")
                self.assertEqual(out["status"], "denied")
                self.assertIn("Untrusted document", str(self.model.call_args))
                self.assertNotIn("pdf", out)
                self.assertFalse(out["actions"])
        self.search.assert_not_called()
        self.assertEqual(before, self.agent.store.profile())
        with self.agent.store.transaction(read_only=True) as db:
            for table in ("archive_notes", "artifacts", "turns"):
                self.assertEqual(
                    db.execute("SELECT count(*) FROM " + table).fetchone()[0], 0
                )
        self.model.return_value = claim(version + ".0", "INR 250,000")
        out = self.agent.chat("/ask What is the project budget?")
        self.assertEqual(out["support"], "supported")
        self.assertEqual(out["citations"], [version + ".0"])
        self.model.reset_mock()
        self.assertEqual(self.agent.chat("/calc sqrt(81)")["answer"], "9.0")
        self.model.assert_not_called()

    def test_file_answers_cannot_substitute_unrelated_tools_for_evidence(self):
        self.document()
        for call in (
            request("get_current_datetime"),
            request("evaluate_math_expression", expression="9"),
            request("fetch_coding_guidelines", language="python"),
        ):
            with self.subTest(call=call):
                self.model.return_value = call
                out = self.agent.chat("From my files, what is the project budget?")
                self.assertEqual(out["status"], "denied")
                self.assertFalse(out["actions"])
                allowed = schema(self.model.call_args.args[0])
                self.assertEqual(set(allowed), {"search_knowledge_base"})
        self.model.return_value = request("search_knowledge_base", query="other")
        out = self.agent.chat("What is the project budget?", selected=["budget.pdf"])
        self.assertEqual(out["status"], "denied")
        self.assertEqual(schema(self.model.call_args.args[0]), {})

    def test_selected_files_never_approve_commands(self):
        self.document()
        for prompt in (
            "/search budget",
            "/pdf budget",
            "/purge CONFIRM budget.pdf",
            "/name Guide",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    self.agent.chat(prompt, selected=["budget.pdf"])["status"], "denied"
                )
        self.search.assert_not_called()
        self.model.assert_not_called()
        self.assertEqual(len(self.docs.inventory()), 1)

    def test_writes_expire_after_read_or_staged_change(self):
        call = request("working_append", field="persona", value="guide")
        self.model.side_effect = [request("recall_search", query="guide"), call]
        self.assertEqual(self.agent.chat("Use a guide")["status"], "denied")
        after_read = schema(self.model.call_args.args[0])
        self.assertNotIn("working_append", after_read)
        self.assertNotIn("archive_insert", after_read)
        self.assertIn("recall_search", after_read)
        self.model.side_effect = [call, "saved"]
        self.assertEqual(self.agent.chat("Use a guide")["status"], "ok")
        self.assertEqual(schema(self.model.call_args.args[0]), {})
        self.assertEqual(self.agent.store.profile()["persona"], "guide")

    def test_controls_cannot_supply_direct_user_text(self):
        self.agent.timers = True
        for event in ("memory_warning", "timer", "upload_complete"):
            with self.subTest(event=event):
                self.model.return_value = request("archive_insert", text="marker")
                self.assertEqual(
                    self.agent.chat("marker", event=event)["status"], "denied"
                )
                self.assertNotIn("archive_insert", schema(self.model.call_args.args[0]))

    def test_grant_withdrawn_before_final_answer(self):
        call = request("archive_insert", text="blue note")

        def reply(messages):
            if len(self.agent.model.call_args_list) == 1:
                return call
            self.assertEqual(schema(messages), {})
            self.agent.allow_archive_writes = False
            return "saved"

        self.agent.model = Mock(side_effect=reply)
        out = self.agent.chat("Remember blue note")
        self.assertEqual(out["status"], "denied")
        self.assertFalse(out["actions"][0]["completed"])
        with self.agent.store.transaction(read_only=True) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM archive_notes").fetchone()[0], 0
            )
        self.assertFalse(self.agent.store.tail())

    def test_grant_withdrawn_while_inference_runs(self):
        def revoke(messages):
            self.assertIn("working_append", schema(messages))
            self.agent.allow_memory_writes = False
            return request("working_append", field="persona", value="guide")

        self.agent.model = Mock(side_effect=revoke)
        self.assertEqual(self.agent.chat("Use a guide")["status"], "denied")
        self.assertNotIn("persona", self.agent.store.profile())
