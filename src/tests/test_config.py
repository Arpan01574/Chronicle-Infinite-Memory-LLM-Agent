from src.tests.support import Sandbox
from src.core.config import Settings
from app import check_port, doctor
from unittest.mock import patch
import socket
import httpx


class Configuration(Sandbox):
    def test_editor_started_before_workspace_move(self):
        import os
        from src.core import config

        moved = self.root / "new workspace"
        with patch.dict(os.environ):
            os.environ.pop("CHRONICLE_HOME", None)
            with patch.object(config, "windows_user_home", return_value=str(moved)):
                self.assertEqual(Settings().root, moved)
            with (
                patch.object(config, "windows_user_home", return_value=None),
                patch.object(config.Path, "home", return_value=self.root),
            ):
                self.assertEqual(Settings().root, self.root / ".chronicle")

    def test_explicit_workspace_takes_priority(self):
        with patch("src.core.config.windows_user_home") as lookup:
            self.assertEqual(Settings().root, self.root)
            lookup.assert_not_called()

    def test_desktop_first_run_and_restart(self):
        from app import setup_desktop
        from src.core.health import owner
        from src.core.identity import authenticate, initialize

        cfg = Settings(root=self.root / "new")
        with patch("builtins.input", side_effect=AssertionError("Prompted for input")):
            setup_desktop(cfg)
            record = owner(cfg)
            self.assertTrue(record["desktop"])
            self.assertNotIn("hash", record)
            self.assertFalse(authenticate(cfg, "local", "local"))
            setup_desktop(cfg)
            self.assertEqual(owner(cfg), record)
        existing = Settings(root=self.root / "existing")
        initialize(existing, "reader", "synthetic-test-credentials")
        record = owner(existing)
        setup_desktop(existing)
        self.assertEqual(owner(existing), record)

    def test_desktop_missing_owner(self):
        from app import launch

        cfg = Settings(root=self.root / "incomplete")
        cfg.root.mkdir()
        (cfg.root / "chronicle.sqlite3").touch()
        with (
            patch("app.check_port"),
            patch("src.core.service.managed") as server,
        ):
            with self.assertRaisesRegex(RuntimeError, "Restore the original"):
                launch(cfg, desktop=True)
            self.assertFalse((cfg.root / "owner.json").exists())
            server.assert_not_called()

    def test_run_file_is_desktop_and_serve_is_headless(self):
        from app import main

        with patch("app.launch", return_value=0) as start:
            main([])
            self.assertTrue(start.call_args.kwargs["desktop"])
            main(["serve"])
            self.assertFalse(start.call_args.kwargs["desktop"])

    def test_uses_project_interpreter_from_another_environment(self):
        from app import project_python
        import os

        folder = self.root / ".venv-local"
        python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        python.parent.mkdir(parents=True)
        python.touch()
        with patch("app.PROJECT", self.root):
            self.assertEqual(project_python(), python)
            with patch("sys.prefix", str(folder)):
                self.assertIsNone(project_python())

    def test_video_launcher_without_owner(self):
        from app import main
        from src.core.config import PROJECT

        with (
            patch("app.PROJECT", self.root),
            patch("webbrowser.open", return_value=True) as show,
        ):
            with self.assertRaisesRegex(RuntimeError, "demo player"):
                main(["videos"])
            gallery = self.root / "docs/assets/demo/index.html"
            gallery.parent.mkdir(parents=True)
            gallery.touch()
            self.assertEqual(main(["videos"]), 0)
            show.assert_called_once_with(gallery.as_uri())
        self.assertTrue((PROJECT / "app.py").is_file())

    def test_config(self):
        c = Settings()
        self.assertEqual(c.root, self.root)
        self.assertFalse(c.online)
        with self.assertRaises(RuntimeError):
            c.require()
        with self.assertRaises(ValueError):
            Settings(port=-1)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                check_port(sock.getsockname()[1])

    def test_unavailable(self):
        with (
            patch("httpx.Client.get", side_effect=httpx.ConnectError("down")),
            patch("src.core.health.embeddings"),
        ):
            self.assertEqual(doctor(Settings()), 1)
