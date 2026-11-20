import dataclasses
import json
from types import SimpleNamespace
from src.tests.support import Sandbox
from src.core.config import Settings
from src.core.session import Session
from src.agent.tools import Tools


class Scope(Sandbox):
    def setUp(self):
        super().setUp()
        self.cfg = Settings()
        (self.root / "owner.json").write_text(json.dumps({"owner": "sam"}))
        self.s = Session(self.cfg, "sam", "first")

    def test_knowledge_tool_stays_in_workspace(self):
        library = SimpleNamespace(session=self.s, search=lambda q: ["marker"])
        self.assertEqual(Tools(self.s, library).search_knowledge_base("q"), ["marker"])
        with self.assertRaises(PermissionError):
            Session(self.cfg, "other", "first")
        with self.assertRaises(PermissionError):
            Tools(self.s).search_knowledge_base("q")
        with self.assertRaises(PermissionError):
            Tools(
                dataclasses.replace(self.s, thread="second"), library
            ).search_knowledge_base("q")
        with self.assertRaises(TypeError):
            Tools(self.s, library).search_knowledge_base("q", owner="other")
        with self.assertRaises(ValueError):
            Session(self.cfg, "sam", "..")
        other = self.root / "empty"
        other.mkdir()
        (other / "owner.json").write_text('{"owner":"sam"}')
        custom = Session(Settings(root=other), "sam", "first")
        with self.assertRaises(PermissionError):
            Tools(custom, library).search_knowledge_base("q")

    def test_search(self):
        from src.agent import control
        from src.agent.tools import Approval

        tools = Tools(self.s, provider=self.search)
        work = control.Work.new()
        with control.active(work):

            def permit():
                return Approval(tools.session, "/search approved", work.check)

            with self.assertRaises(PermissionError):
                tools.perform_web_search("approved", approval=permit())
            tools.session = dataclasses.replace(self.s, cfg=Settings(online=True))
            approval = permit()
            with self.assertRaises(PermissionError):
                tools.perform_web_search("leak", approval=approval)
            with self.assertRaises(PermissionError):
                tools.perform_web_search("approved", approval=approval)
            other = Tools(
                dataclasses.replace(tools.session, thread="second"),
                provider=self.search,
            )
            with self.assertRaises(PermissionError):
                other.perform_web_search("approved", approval=permit())
            stale = permit()
            with control.active(control.Work.new()), self.assertRaises(PermissionError):
                tools.perform_web_search("approved", approval=stale)
            with self.assertRaises(PermissionError):
                tools.run_tool(
                    "save_summary_to_pdf",
                    dict(filename="report.pdf", content="other"),
                    approval=Approval(tools.session, "/pdf approved", work.check),
                )
            approval = permit()
            self.assertTrue(tools.perform_web_search("approved", approval=approval))
            with self.assertRaises(PermissionError):
                tools.perform_web_search("approved", approval=approval)
            work.stop.set()
            with self.assertRaises(InterruptedError):
                tools.perform_web_search("approved", approval=permit())
        self.search.assert_called_once_with("approved")

    def test_all_agent_paths(self):
        from src.agent.runtime import MemoryAgent
        from src.retrieval.documents import Documents
        from src.files.uploads import receive_files
        import threading
        from unittest.mock import Mock

        root = self.root / "other"
        root.mkdir()
        (root / "owner.json").write_text('{"owner":"other"}')
        agent = MemoryAgent(self.s, self.model)
        for session in (
            Session(Settings(root=root), "other", "first"),
            dataclasses.replace(self.s, thread="another"),
        ):
            foreign = Documents(session)
            foreign.rows = Mock(return_value=[{"name": "other-file", "chunks": "[]"}])
            foreign.preview = Mock()
            foreign.add = Mock()
            with self.assertRaises(PermissionError):
                MemoryAgent(self.s, self.model, foreign)
            with self.assertRaises(PermissionError):
                receive_files(self.s, foreign, [object()], "", threading.Event())
            agent.tools.documents = foreign
            for text in (
                "/status",
                "/ask anything",
                "Summarize these attached documents individually.",
                "/clear",
                "/calc 1",
                "Hello",
            ):
                out = agent.chat(text, selected=["other-file"])
                self.assertEqual(out["status"], "denied")
                self.assertNotIn("other-file", str(out))
            for call in (self.model, foreign.rows, foreign.preview, foreign.add):
                call.assert_not_called()
            foreign.store = agent.store
            with self.assertRaises(PermissionError):
                foreign.search("text")
        (self.root / "owner.json").write_text('{"owner":"sam","secret":"changed"}')
        with self.assertRaises(PermissionError):
            agent.store.tail()
