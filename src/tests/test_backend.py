"""Real loopback requests with a disposable owner and no Chat UI or generator."""

from contextlib import contextmanager
from pathlib import Path
import secrets
import socket
import tempfile
import threading
import time
import unittest

import httpx
import uvicorn

from src.api.backend import application
from src.core.config import HOST, Settings
from src.core.identity import initialize
from src.tests.support import vector_workspace


@contextmanager
def serve(cfg, **options):
    from contextlib import ExitStack
    from src.retrieval import vectors

    with socket.socket() as sock, ExitStack() as resources:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        backend = application(cfg, port, **options)
        resources.enter_context(vectors.owned(backend.backend.store))
        server = uvicorn.Server(
            uvicorn.Config(
                backend,
                host=HOST,
                port=port,
                lifespan="off",
                access_log=False,
                log_config=None,
                proxy_headers=False,
                ws="none",
                timeout_keep_alive=1,
            )
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            start = time.monotonic()
            while not server.started:
                if not thread.is_alive() or time.monotonic() - start > 10:
                    raise RuntimeError("Backend startup failed")
                time.sleep(0.01)
            with httpx.Client(
                base_url=f"http://{HOST}:{port}/api/v1/", trust_env=False, timeout=8
            ) as client:
                yield client, backend
        finally:
            server.should_exit = True
            thread.join(8)
            if thread.is_alive():
                raise RuntimeError("Test server still running")


class Backend(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(root=self.enterContext(vector_workspace()))
        self.credentials = dict(username="owner", password=secrets.token_urlsafe(24))
        initialize(self.cfg, "owner", self.credentials["password"])

    def login(self, client):
        response = client.post("sessions", json=self.credentials)
        self.assertEqual(response.status_code, 201)
        self.assertNotIn("set-cookie", response.headers)
        self.assertIn("no-store", response.headers["cache-control"])
        token = response.json()["token"]
        client.headers["Authorization"] = "Bearer " + token
        return token

    def test_desktop_handoff_is_temporary_and_issues_a_regular_session(self):
        from unittest.mock import patch

        ticket = secrets.token_urlsafe(32)
        with serve(self.cfg) as (client, server):
            backend = server.backend

            def exchange(value):
                return client.post("sessions", json={"desktop": value})

            self.assertEqual(exchange(ticket).status_code, 401)
            with patch("src.api.backend.time") as clock:
                clock.monotonic.return_value = time.monotonic() - 121
                backend.enable_desktop(ticket)
            self.assertEqual(exchange(ticket).status_code, 401)
            backend.enable_desktop(ticket)
            self.assertEqual(exchange(secrets.token_urlsafe(32)).status_code, 401)
            session = exchange(ticket)
            self.assertEqual(session.status_code, 201)
            self.assertEqual(session.json()["owner"], "owner")
            self.assertFalse(
                backend.authorize("Bearer " + session.json()["token"]).operator
            )
            self.assertEqual(exchange(ticket).status_code, 401)

    def test_independent_backend(self):
        with serve(self.cfg) as (client, _):
            self.assertEqual(client.get("ready").json(), {"status": "ready"})
            self.assertEqual(client.get("threads").status_code, 401)
            self.assertEqual(client.get("diagnostics").status_code, 401)
            self.assertEqual(
                client.post(
                    "sessions", json={**self.credentials, "username": "other"}
                ).status_code,
                401,
            )
            token = self.login(client)
            self.assertEqual(
                client.post("threads", json={"owner": "other"}).status_code, 400
            )
            thread = client.post("threads", json={}).json()["id"]
            base = "threads/" + thread
            payload = {"operation": "check-1", "prompt": "/calc sqrt(81)"}
            for _ in range(2):
                reply = client.post(base + "/turns", json=payload)
                self.assertEqual(reply.status_code, 200)
                self.assertEqual(reply.json()["answer"], "9.0")
                self.assertNotIn(token, reply.text)
            self.assertEqual(
                client.post(
                    base + "/turns", json=dict(payload, prompt="/calc 0")
                ).status_code,
                409,
            )
            self.assertEqual(client.delete("sessions/current").status_code, 200)
            self.assertEqual(client.get(base + "/history").status_code, 401)
            token = self.login(client)
        with serve(self.cfg) as (client, _):
            client.headers["Authorization"] = "Bearer " + token
            self.assertEqual(client.get(base + "/history").status_code, 401)
            self.login(client)
            rows = client.get(base + "/history").json()["turns"]
            self.assertEqual(
                [(r["question"], r["answer"]) for r in rows],
                [("/calc sqrt(81)", "9.0")],
            )

    def test_history_and_active_context_counts(self):
        with serve(self.cfg) as (client, _):
            self.login(client)

            def submit(thread, key, text):
                response = client.post(
                    f"threads/{thread}/turns", json=dict(operation=key, prompt=text)
                )
                response.raise_for_status()
                return response.json()["answer"]

            first, second = [
                client.post("threads", json={}).json()["id"] for _ in range(2)
            ]
            submit(first, "calc-one", "/calc 4+5")
            submit(second, "calc-two", "/calc 4+6")
            before = submit(first, "before", "/status")
            self.assertIn("1 stored turn", before)
            self.assertIn("1 archived turn", before)
            self.assertIn("0 archival notes", before)
            submit(first, "clear", "/clear")
            after = submit(first, "after", "/status")
            self.assertIn("0 stored turns", after)
            self.assertIn("1 archived turn", after)
            self.assertIn("1 stored turn", submit(second, "other", "/status"))

    def test_document_lifecycle(self):
        from src.agent.runtime import MemoryAgent
        from src.retrieval.documents import Documents
        from src.tests.test_evidence import AURORA, claim
        from unittest.mock import Mock

        model = Mock()

        def agent(session):
            return MemoryAgent(
                session,
                model,
                Documents(session, lambda texts: [[1.0] + [0.0] * 383 for _ in texts]),
            )

        with serve(self.cfg) as (client, backend):
            backend.backend.agent = agent
            self.login(client)
            one, two = [client.post("threads", json={}).json()["id"] for _ in range(2)]
            base = "threads/" + one
            url = base + "/documents"
            headers = {
                "Content-Type": "application/octet-stream",
                "X-Document-Name": "Aurora.txt",
            }
            added = client.post(url, content=iter([AURORA.encode()]), headers=headers)
            self.assertEqual(added.status_code, 201, added.text[:100])
            record = added.json()
            self.assertEqual(record["status"], "indexed")
            active = record["version"]
            key = record["source_id"]
            self.assertFalse(list((self.cfg.root / "staging").glob("*")))
            self.assertEqual(
                client.get("threads/" + two + "/documents").json()["documents"], []
            )
            self.assertEqual(
                client.post(
                    url,
                    content=b"x",
                    headers={**headers, "X-Document-Name": "../outside.txt"},
                ).status_code,
                400,
            )
            self.assertEqual(client.get(url).json()["documents"][0]["version"], active)
            model.return_value = claim(active + ".0", "INR 250,000")
            ask = {
                "prompt": "/ask What is the budget for Project Aurora?",
                "operation": "aurora",
                "versions": [active],
            }
            answer = client.post(base + "/turns", json=ask)
            self.assertEqual(answer.status_code, 200, answer.text[:100])
            self.assertIn("250,000", answer.json()["answer"])
            self.assertEqual(answer.json()["citations"], [active + ".0"])
            view = base + f"/passages/{active}/0"
            result = client.get(view)
            self.assertIn("250,000", result.json()["text"])
            self.assertIn("no-store", result.headers["Cache-Control"])
            self.assertEqual(client.get(view.replace(one, two)).status_code, 404)
            self.assertEqual(client.get(view + "500").status_code, 404)
            for enabled, expected in ((False, 403), (True, 200)):
                setting = base + "/settings"
                client.patch(
                    setting,
                    json=dict(
                        revision=client.get(setting).json()["revision"],
                        retrieval=enabled,
                    ),
                ).raise_for_status()
                self.assertEqual(client.get(view).status_code, expected)
            self.assertEqual(
                answer.json()["previews"], [dict(page=1, position=0, version=active)]
            )
            reply = client.post(base + "/turns", json=ask)
            self.assertTrue(reply.json()["cached"])
            self.assertEqual(reply.json()["work_id"], answer.json()["work_id"])
            history = client.get(base + "/history").json()
            self.assertEqual(len(history["steps"]), 2)
            self.assertEqual(history["steps"][1]["id"], reply.json()["reply_id"])
            step = base + "/steps/" + reply.json()["reply_id"]
            self.assertEqual(
                client.patch(step, json={"output": "invented"}).status_code, 400
            )
            self.assertEqual(
                client.patch(step, json={"favorite": True}).status_code, 200
            )
            self.assertEqual(
                client.put(step + "/feedback", json={"value": 1}).status_code, 200
            )
            current = client.get(base + "/history").json()["steps"][1]
            self.assertTrue(current["metadata"]["favorite"])
            self.assertEqual(current["feedback"]["value"], 1)
            self.assertEqual(client.delete(step + "/feedback").status_code, 200)
            attached = base + "/files/" + history["files"][0]["id"]
            self.assertEqual(client.get(attached).content, AURORA.encode())
            self.assertEqual(client.get(attached.replace(one, two)).status_code, 404)
            model.assert_called_once()
            result = client.get("operations/aurora")
            self.assertEqual(result.json()["status"], "ok")
            pdf = client.post(
                base + "/turns", json=dict(prompt="/pdf last", operation="export")
            ).json()["pdf"]
            self.assertNotIn("content", pdf)
            file_url = base + "/files/" + pdf["id"]
            self.assertTrue(client.get(file_url).content.startswith(b"%PDF"))
            self.assertEqual(client.get(file_url.replace(one, two)).status_code, 404)
            replace_url = url + "/" + key
            new = client.put(
                replace_url,
                content=b"The new approved budget is INR 501.",
                headers={**headers, "If-Match": active},
            )
            self.assertEqual(new.status_code, 200, new.text[:100])
            version = new.json()["version"]
            self.assertNotEqual(version, active)
            self.assertEqual(client.get(view).status_code, 404)
            self.assertEqual(client.get(attached).status_code, 404)
            self.assertEqual(client.get(file_url).status_code, 404)
            self.assertEqual(client.get("operations/aurora").status_code, 409)
            self.assertEqual(client.post(base + "/turns", json=ask).status_code, 409)
            self.assertEqual(
                client.put(
                    replace_url,
                    content=b"stale",
                    headers={**headers, "If-Match": active},
                ).status_code,
                409,
            )
            self.assertEqual(
                client.delete(replace_url, headers={"If-Match": version}).status_code,
                403,
            )
            self.assertEqual(
                client.delete(
                    replace_url, headers={"If-Match": version, "X-Confirm-Purge": key}
                ).status_code,
                200,
            )
            self.assertFalse(client.get(url).json()["documents"])
            self.assertFalse(list((self.cfg.root / "staging").glob("*")))
            with backend.backend.store.transaction() as db:
                for name in (
                    "turns",
                    "artifacts",
                    "documents",
                    "sources",
                    "api_attachments",
                    "steps",
                    "feedbacks",
                ):
                    self.assertEqual(
                        db.execute(
                            f"SELECT COUNT(*) FROM {name} WHERE thread=?", (one,)
                        ).fetchone()[0],
                        0,
                    )

    def test_cancellation_and_revisions(self):
        from concurrent.futures import ThreadPoolExecutor
        from src.agent.runtime import MemoryAgent

        entered, release = threading.Event(), threading.Event()

        def slow(messages):
            entered.set()
            release.wait(5)
            return "late"

        with serve(self.cfg) as (client, backend), ThreadPoolExecutor(1) as pool:
            backend.backend.agent = lambda session: MemoryAgent(session, slow)
            self.login(client)
            info = client.post("threads", json={}).json()
            base = "threads/" + info["id"]
            pending = dict(operation="slow", prompt="wait", revision=info["revision"])
            try:
                first = pool.submit(client.post, base + "/turns", json=pending)
                self.assertTrue(entered.wait(3))
                self.assertEqual(
                    client.get("operations/slow").json()["status"], "running"
                )
                self.assertEqual(
                    client.post(
                        base + "/turns", json=dict(pending, prompt="/calc 3")
                    ).status_code,
                    409,
                )
                self.assertEqual(
                    client.post("operations/slow/cancel", json={}).status_code, 200
                )
                self.assertEqual(first.result(timeout=2).json()["status"], "cancelled")
            finally:
                release.set()
            self.assertFalse(client.get(base + "/history").json()["turns"])
            self.assertEqual(
                client.post(base + "/turns", json=pending).json()["status"], "cancelled"
            )
            rev = client.get(base + "/history").json()["revision"]
            self.assertEqual(
                client.patch(
                    base + "/settings", json={"mode": "Teacher Mode", "revision": rev}
                ).status_code,
                200,
            )
            stale = {"operation": "stale", "prompt": "/calc 5", "revision": rev}
            self.assertEqual(client.post(base + "/turns", json=stale).status_code, 409)
            self.assertFalse(client.get(base + "/history").json()["turns"])
            self.assertEqual(
                client.get(base + "/settings").json()["mode"], "Teacher Mode"
            )

    def test_memory_and_scope(self):
        with serve(self.cfg) as (client, _):
            token = self.login(client)
            thread = client.post("threads", json={}).json()["id"]
            base = "threads/" + thread
            url = base + "/memory"
            initial = client.get(url).json()
            edit = dict(revision=initial["revision"], command="/note seaside")
            changed = client.patch(url, json=edit)
            self.assertEqual(changed.status_code, 200)
            self.assertEqual(changed.json()["blocks"]["notes"], ["seaside"])
            self.assertEqual(client.patch(url, json=edit).status_code, 409)
            self.assertFalse(client.get(base + "/archives").json()["notes"])
            revoke = {
                "id": "notes",
                "kind": "memory",
                "confirm": "other",
                "revision": changed.json()["revision"],
            }
            self.assertEqual(
                client.post(base + "/revocations", json=revoke).status_code, 403
            )
            revoke["confirm"] = "notes"
            self.assertEqual(
                client.post(base + "/revocations", json=revoke).status_code, 200
            )
            self.assertNotIn("seaside", client.get(url).text)
            payload = {"operation": "common", "prompt": "/calc 5"}
            self.assertEqual(
                client.post(base + "/turns", json=payload).json()["answer"], "5"
            )
            with tempfile.TemporaryDirectory() as other:
                cfg = Settings(root=Path(other))
                initialize(cfg, "owner", self.credentials["password"])
                with serve(cfg) as (peer, _):
                    peer.headers["Authorization"] = "Bearer " + token
                    self.assertEqual(peer.get("threads").status_code, 401)
                    self.login(peer)
                    self.assertEqual(peer.get(base + "/history").status_code, 404)
                    self.assertEqual(peer.get("operations/common").status_code, 404)
                    second = peer.post("threads", json={}).json()["id"]
                    response = peer.post(
                        f"threads/{second}/turns", json=dict(payload, prompt="/calc 6")
                    )
                    self.assertEqual(response.json()["answer"], "6")
                    self.assertEqual(
                        client.get("operations/common").json()["answer"], "5"
                    )
            self.login(client)
            self.assertEqual(client.get("operations/common").status_code, 404)
            self.assertEqual(
                client.post(base + "/turns", json=payload).status_code, 404
            )
            self.assertEqual(
                client.delete(base, headers={"X-Confirm-Purge": thread}).status_code,
                200,
            )
            self.assertEqual(client.get(base + "/history").status_code, 404)

    def test_disconnect(self):
        import json
        from src.agent.runtime import MemoryAgent
        from unittest.mock import Mock

        entered, release = threading.Event(), threading.Event()

        def slow(messages):
            entered.set()
            release.wait(4)
            return "late"

        model = Mock(side_effect=slow)
        with serve(self.cfg) as (client, backend):
            backend.backend.agent = lambda session: MemoryAgent(session, model)
            token = self.login(client)
            tid = client.post("threads", json={}).json()["id"]
            payload = {"prompt": "slow question", "operation": "disconnect"}
            raw = json.dumps(payload).encode()
            path = f"threads/{tid}/turns"
            port = client.base_url.port
            headers = (
                f"POST /api/v1/{path} HTTP/1.1\r\nHost: {HOST}:{port}\r\nAuthorization: Bearer {token}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
            )
            try:
                with socket.create_connection((HOST, port), timeout=2) as sock:
                    sock.sendall(headers.encode() + raw)
                    self.assertTrue(entered.wait(3))
                for _ in range(50):
                    status = client.get("operations/disconnect").json()["status"]
                    if status != "running":
                        break
                    time.sleep(0.03)
                self.assertEqual(status, "cancelled")
                self.assertEqual(
                    client.post(path, json=payload).json()["status"], "cancelled"
                )
            finally:
                release.set()
            model.assert_called_once()
            self.assertFalse(client.get(f"threads/{tid}/history").json()["turns"])

    def test_api_schema_and_reopen(self):
        from src.storage import upgrades
        from src.storage.store import Store
        from src.core.session import Session
        from unittest.mock import patch
        from src.storage.recovery import check

        with (
            patch.object(upgrades, "VERSION", 9),
            patch.object(upgrades, "STEPS", upgrades.STEPS[:9]),
        ):
            original = Store(Session(self.cfg, "owner", "earlier"))
            original.save("initial", "test", "verified")
        with serve(self.cfg) as (client, server):
            self.login(client)
            self.assertEqual(
                client.get("threads/earlier/history").json()["turns"][0]["answer"],
                "verified",
            )
            self.assertEqual(
                check(next((self.cfg.root / "backups").iterdir()), "owner")["version"],
                9,
            )
            base = "threads/earlier"
            out = client.post(
                base + "/turns", json={"operation": "math", "prompt": "/calc 3+4"}
            ).json()
            self.assertEqual(out["answer"], "7")
            reply = out["reply_id"]
            failed = client.post(
                base + "/turns", json={"operation": "bad", "prompt": "/calc 1/0"}
            )
            self.assertEqual(failed.status_code, 400)
            self.assertEqual(client.get("operations/bad").json()["status"], "invalid")
            with server.backend.store.transaction() as db:
                self.assertFalse(
                    db.execute("SELECT 1 FROM turns WHERE mid='bad'").fetchone()
                )
                self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
        with serve(self.cfg) as (client, _):
            self.login(client)
            self.assertEqual(
                client.get(base + "/history").json()["steps"][-1]["id"], reply
            )
            self.assertEqual(
                client.delete(
                    base + "/steps/" + reply, headers={"X-Confirm-Purge": reply}
                ).status_code,
                200,
            )
            snapshot = client.get(base + "/history").json()
            self.assertFalse(snapshot["steps"])
            self.assertEqual(len(snapshot["turns"]), 1)

    def test_upload_limits_and_failure_cleanup(self):
        from dataclasses import replace

        with serve(replace(self.cfg, max_bytes=64)) as (client, _):
            self.login(client)
            tid = client.post("threads", json={}).json()["id"]
            url = f"threads/{tid}/documents"
            headers = {
                "Content-Type": "application/octet-stream",
                "X-Document-Name": "check.txt",
            }
            for content in (b"z" * 65, iter([b"z" * 33, b"y" * 33])):
                self.assertEqual(
                    client.post(url, headers=headers, content=content).status_code, 413
                )
                self.assertFalse(list((self.cfg.root / "staging").glob("*")))
            self.assertEqual(
                client.post(url, headers=headers, content=b"").status_code, 400
            )
            self.assertFalse(list((self.cfg.root / "staging").glob("*")))
            self.assertFalse(client.get(url).json()["documents"])

    def test_limits(self):
        with serve(self.cfg, ttl=0.2) as (client, _):
            self.assertEqual(client.get("sessions").status_code, 405)
            self.assertEqual(
                client.get("ready", headers={"Host": "other.invalid"}).status_code, 403
            )
            self.assertEqual(
                client.post(
                    "sessions",
                    json=self.credentials,
                    headers={"Origin": "http://localhost"},
                ).status_code,
                403,
            )
            self.assertEqual(client.post("sessions", content=b"{}").status_code, 415)
            response = client.post(
                "sessions",
                content=b'{"username":"owner","username":"other","password":"private"}',
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 400)
            self.assertNotIn("private", response.text)
            self.assertEqual(
                client.post("sessions", json={"input": "a" * 70000}).status_code, 413
            )
            self.assertEqual(
                client.post(
                    "sessions",
                    content=iter([b"z" * 40000] * 2),
                    headers={"Content-Type": "application/json"},
                ).status_code,
                413,
            )
            self.login(client)
            time.sleep(0.3)
            self.assertEqual(client.get("threads").status_code, 401)
            for _ in range(5):
                self.assertEqual(
                    client.post(
                        "sessions", json=dict(self.credentials, password="wrong")
                    ).status_code,
                    401,
                )
            self.assertEqual(
                client.post("sessions", json=self.credentials).status_code, 429
            )
