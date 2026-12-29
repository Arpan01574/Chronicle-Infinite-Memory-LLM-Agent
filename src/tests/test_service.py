"""Launch and attach without using a personal workspace or live inference."""

from pathlib import Path
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import httpx
import unittest

from src.core.config import HOST, PROJECT, Settings
from src.core.identity import initialize


class Services(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Settings(root=self.root / "workspace")
        self.password = secrets.token_urlsafe(22)
        initialize(self.cfg, "owner", self.password)
        self.env = dict(
            os.environ, CHRONICLE_HOME=str(self.cfg.root), CHRONICLE_ONLINE="0"
        )

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=45,
        )

    def test_single_owner(self):
        from src.core.service import managed, Busy

        with managed(self.cfg) as address:
            self.assertNotEqual(address.port, self.cfg.port)
            with self.assertRaises(Busy), managed(self.cfg):
                self.fail("Duplicate workspace owner")
            failed = self.cli("app", "backend", "--backend-port", str(address.port))
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn(address.secret, failed.stderr)
            self.assertNotEqual(
                self.cli(
                    "src.storage.recovery",
                    "backup",
                    str(self.cfg.root),
                    "--owner",
                    "owner",
                    "--destination",
                    str(self.root / "snapshot"),
                ).returncode,
                0,
            )
            self.assertFalse((self.root / "snapshot").exists())
            reply = self.cli("src.engine", "--thread", "cli", "--ask", "/calc 2+5")
            self.assertEqual(reply.returncode, 0, reply.stderr[-300:])
            self.assertEqual(reply.stdout.strip(), "7")
            self.assertNotIn(address.secret, reply.stdout + reply.stderr)
            written = self.cli(
                "src.engine", "--thread", "cli", "--ask", "/pdf Synthetic summary"
            )
            self.assertEqual(written.returncode, 0, written.stderr[-300:])
            path = Path(written.stdout.splitlines()[-1])
            self.assertEqual(path.parent, self.cfg.root / "exports" / "cli")
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
            from src.core.session import Session
            from src.storage.store import Store

            self.assertEqual(
                Store(Session(self.cfg, "owner", "cli")).tail()[-3]["content"], "7"
            )
        self.assertFalse((self.cfg.root / "runtime" / "backend.json").exists())
        with socket.socket() as sock:
            sock.settimeout(1)
            self.assertNotEqual(sock.connect_ex((HOST, address.port)), 0)
        for _ in range(2):
            reply = self.cli("src.engine", "--thread", "cli", "--ask", "/calc sqrt(16)")
            self.assertEqual(reply.returncode, 0, reply.stderr[-300:])
            self.assertEqual(reply.stdout.strip(), "4.0")
            self.assertFalse((self.cfg.root / "runtime" / "backend.json").exists())

    def test_busy_port(self):
        from src.core.service import managed

        with socket.socket() as sock:
            sock.bind((HOST, 0))
            sock.listen()
            with (
                self.assertRaises(OSError),
                managed(self.cfg, port=sock.getsockname()[1]),
            ):
                self.fail("Busy port accepted")
            self.assertFalse((self.cfg.root / "runtime" / "backend.json").exists())
        with managed(self.cfg):
            pass

    def test_attach_during_publication(self):
        from concurrent.futures import ThreadPoolExecutor
        from src.core.service import Endpoint, exclusive, published, workspace_owner

        address = Endpoint(12345, secrets.token_hex(32), secrets.token_hex(32))

        def attach():
            with workspace_owner(self.cfg, True) as joined:
                return joined

        with exclusive(self.cfg.root), ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(attach)
            time.sleep(0.12)
            with published(self.cfg, address):
                self.assertEqual(waiting.result(2), address)

    def test_invalid_backend(self):
        from src.core.service import exclusive, published, Endpoint
        from src.tests.test_backend import serve

        with exclusive(self.cfg.root), serve(self.cfg) as (api, server):
            wrong = Endpoint(
                api.base_url.port, secrets.token_hex(32), server.backend.operator
            )
            with published(self.cfg, wrong):
                result = self.cli("src.engine", "--ask", "/calc 1+1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("backend unavailable", result.stderr)
                self.assertNotIn(wrong.operator, result.stdout + result.stderr)
                self.assertFalse(server.backend.sessions)
            token = api.post(
                "sessions", json={"username": "owner", "password": self.password}
            ).json()["token"]
            api.headers["Authorization"] = "Bearer " + token
            api.post("threads", json={"id": "first"}).raise_for_status()
            for route in ("rebuild", "files/unknown/export"):
                self.assertEqual(
                    api.post(f"threads/first/{route}", json={}).status_code, 403
                )
            self.assertEqual(
                api.post("sessions", json={"operator": "wrong"}).status_code, 401
            )

    def test_launcher(self):
        from src.core.service import read_endpoint, descriptor

        with socket.socket() as listener:
            listener.bind((HOST, 0))
            port = listener.getsockname()[1]
            listener.listen()
            self.assertNotEqual(
                self.cli("app", "serve", "--port", str(port)).returncode, 0
            )
            self.assertNotEqual(
                self.cli("app", "backend", "--backend-port", str(port)).returncode,
                0,
            )
            self.assertFalse(descriptor(self.cfg).exists())
        # The owner process is intentionally stopped to check the child lifetime
        # pipe, automatic lock release and recovery from the stale descriptor.
        with (
            tempfile.TemporaryFile() as logs,
            subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    PROJECT / "app.py",
                    "serve",
                    "--port",
                    str(port),
                ],
                env=self.env,
                stdout=logs,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            try:
                with httpx.Client(trust_env=False, timeout=2) as http:
                    deadline = time.monotonic() + 50
                    while time.monotonic() < deadline and proc.poll() is None:
                        try:
                            ui = http.get(f"http://{HOST}:{port}/")
                            if ui.status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(0.15)
                    else:
                        self.fail("The managed UI did not start")
                    address = read_endpoint(self.cfg)
                    self.assertNotEqual(address.port, port)
                    self.assertNotIn(address.secret, ui.text)
                    self.assertNotIn(address.operator, ui.text)
                    result = self.cli("src.engine", "--ask", "/calc 9*8")
                    self.assertEqual(result.stdout.strip(), "72")
                    self.assertEqual(address, read_endpoint(self.cfg))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(10)
        for target in (port, address.port):
            for _ in range(60):
                with socket.socket() as sock:
                    sock.settimeout(0.25)
                    if sock.connect_ex((HOST, target)) != 0:
                        break
                time.sleep(0.15)
            else:
                self.fail("An owned listener survived its launcher")
        self.assertEqual(
            self.cli("src.engine", "--ask", "/calc 9*9").stdout.strip(), "81"
        )
        self.assertFalse(descriptor(self.cfg).exists())
