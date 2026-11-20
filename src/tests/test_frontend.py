from pathlib import Path
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import Mock
from urllib.parse import parse_qs

import httpx

from src.agent.runtime import MemoryAgent
from src.core.config import PROJECT, Settings
from src.ui.frontend import local_shell, prepare_ui
from src.retrieval.search import ENDPOINT, search
from src.core.session import Session


class Frontend(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "owner.json").write_text('{"owner":"sam"}')

    def test_custom_build(self):
        cfg = Settings(root=self.root, port=18077)
        original = self.root / "ui/.chainlit/config.toml"
        original.parent.mkdir(parents=True)
        value = '[UI]\nname="Test app"\ncustom_css="https://example.invalid"\n'
        original.write_text(value)
        for _ in range(2):
            ui = prepare_ui(cfg)
            self.assertEqual(original.read_text(), value)
            conf = tomllib.loads((ui / ".chainlit/config.toml").read_text())
            self.assertEqual(conf["UI"]["name"], "Test app")
            self.assertEqual(conf["UI"]["custom_css"], "/public/custom.css")
            html = (ui / conf["UI"]["custom_build"] / "index.html").read_text(
                encoding="utf8"
            )
            self.assertNotIn("https://", html)
            self.assertIn("/assets/", html)
            self.assertIn('src="/public/chronicle.js" data-web="disabled"', html)
            for asset in (PROJECT / "src/ui/assets").iterdir():
                if asset.is_file():
                    self.assertEqual(
                        (ui / "public" / asset.name).read_bytes(), asset.read_bytes()
                    )
            for theme in ("light", "dark"):
                self.assertEqual(
                    (ui / "public" / f"logo_{theme}.svg").read_bytes(),
                    (PROJECT / "src/ui/assets/favicon.svg").read_bytes(),
                )
        online = prepare_ui(Settings(root=self.root, port=18077, online=True))
        self.assertIn(
            'data-web="enabled"',
            (online / "frontend/index.html").read_text(encoding="utf8"),
        )
        with self.assertRaises(RuntimeError):
            local_shell('<script src="//example.org"></script>')

    def test_exact_endpoint(self):
        seen = []

        def respond(req):
            seen.append(str(req.url))
            self.assertEqual(req.method, "POST")
            self.assertEqual(parse_qs(req.content.decode()), {"q": ["one & two"]})
            html = (
                '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org">Example</a>'
                '<a class="result__snippet">About <b>two</b>.</a>'
            )
            return httpx.Response(200, text=html, headers={"Content-Type": "text/html"})

        result = search("one & two", transport=httpx.MockTransport(respond))
        self.assertEqual(
            result,
            [dict(title="Example", href="https://example.org", body="About two.")],
        )
        self.assertEqual(seen, [ENDPOINT])

        def redirect(req):
            seen.append(str(req.url))
            return httpx.Response(302, headers={"Location": "https://example.invalid"})

        with self.assertRaises(ValueError):
            search("query", transport=httpx.MockTransport(redirect))
        self.assertEqual(seen, [ENDPOINT, ENDPOINT])

    def test_revocation(self):
        agent = MemoryAgent(
            Session(Settings(root=self.root, online=True), "sam", "test"),
            Mock(return_value="done"),
        )
        provider = Mock(side_effect=ValueError())
        agent.tools.provider = provider
        stop = threading.Event()
        stop.set()
        self.assertEqual(agent.chat("/search hidden", stop=stop)["status"], "cancelled")
        agent.chat("/search " + "a" * 501)
        agent.chat("/search  ")
        self.assertFalse(hasattr(agent.tools, "approved_query"))
        provider.assert_not_called()
        self.assertEqual(agent.chat("/search safe")["status"], "tool")
        self.assertFalse(hasattr(agent.tools, "approved_query"))
        with self.assertRaises(PermissionError):
            agent.tools.perform_web_search("safe")
        provider.assert_called_once_with("safe")
