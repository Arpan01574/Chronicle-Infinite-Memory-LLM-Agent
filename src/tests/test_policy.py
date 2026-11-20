"""Exercise the Django boundary with synthetic values and no external I/O."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import tempfile
import threading
import unittest
from unittest.mock import Mock
from urllib.parse import parse_qs

import httpx

from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import initialize
from src.retrieval.search import ENDPOINT, search
from src.tests.test_backend import serve


def call(tool, **args):
    return json.dumps(dict(tool=tool, args=args))


class Policy(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = Settings(root=self.root, online=True, max_bytes=256)
        self.credentials = dict(username="owner", password=secrets.token_urlsafe(18))
        initialize(cfg, "owner", self.credentials["password"])
        self.client, application = self.enterContext(serve(cfg))
        self.backend = application.backend
        self.model = Mock(return_value="ok")
        self.outbound = []
        self.search_reply = None

        def capture(request):
            self.outbound.append((str(request.url), parse_qs(request.content.decode())))
            if self.search_reply is not None:
                return self.search_reply
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text='<div class="no-results"></div>',
            )

        def agent(session):
            docs = Documents(
                session, lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
            )
            instance = MemoryAgent(session, self.model, docs)
            instance.tools.provider = lambda query: search(
                query, transport=httpx.MockTransport(capture)
            )
            return instance

        self.backend.agent = agent
        self.login()
        self.thread = self.client.post("threads", json={}).json()["id"]
        self.base = "threads/" + self.thread + "/"

    def login(self):
        token = self.client.post("sessions", json=self.credentials).json()["token"]
        self.client.headers["Authorization"] = "Bearer " + token

    def turn(self, mid, prompt):
        return self.client.post(
            self.base + "turns", json=dict(operation=mid, prompt=prompt)
        )

    def consent(self, *allow):
        return self.client.post(self.base + "consents", json={"allow": list(allow)})

    def settings(self):
        return self.client.get(self.base + "settings").json()

    def upload(self, name, content=b"One public test passage."):
        return self.client.post(
            self.base + "documents",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Document-Name": name,
            },
            content=content,
        )

    def test_permission_does_not_return_on_enable(self):
        self.assertEqual(self.consent("archive").status_code, 200)
        self.login()
        self.assertEqual(self.consent("working").status_code, 200)
        for flag in (False, True):
            response = self.client.patch(
                self.base + "settings",
                json=dict(memory=flag, revision=self.settings()["revision"]),
            )
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.settings()["consents"], [])
        self.assertFalse(
            any(g.consents.get(self.thread) for g in self.backend.sessions.values())
        )
        self.assertEqual(self.consent("working", "working").status_code, 400)
        self.model.return_value = call("archive_insert", text="peach")
        self.assertEqual(self.turn("blocked", "Save peach").status_code, 403)

    def test_revoke_note_and_all_pages(self):
        marker = "SYNTHETIC_MARIGOLD"
        self.assertEqual(self.consent("archive").status_code, 200)
        self.model.side_effect = [
            call("archive_insert", text=marker),
            "saved",
            call("archive_search", query="MARIGOLD"),
            call("archive_search", query="other"),
            marker,
        ]
        key = self.turn("write", "Remember " + marker).json()["archive_id"]
        self.assertEqual(self.turn("reset", "/clear").status_code, 200)
        self.assertEqual(
            self.turn("read", "check the archive").json()["answer"], marker
        )
        artifact = self.turn("print", "/pdf last").json()["pdf"]["id"]
        url = self.base + "files/" + artifact
        self.assertEqual(self.client.get(url).status_code, 200)
        with self.backend.store.transaction(read_only=True) as db:
            linked = {
                r[0]
                for r in db.execute(
                    "SELECT mid FROM dependencies WHERE version=(SELECT version FROM archive_notes WHERE id=?)",
                    (key,),
                )
            }
        self.assertEqual(linked, {"write", "read", "print"})
        self.model.side_effect = None
        self.model.return_value = marker
        self.assertEqual(self.turn("derived", "Repeat the answer").status_code, 200)
        self.assertEqual(self.turn("independent", "/calc 18+33").status_code, 200)
        response = self.client.post(
            self.base + "revocations",
            json=dict(
                kind="archive",
                id=key,
                confirm=key,
                revision=self.settings()["revision"],
            ),
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(marker, self.client.get(self.base + "history").text)
        self.assertIn("18+33", self.client.get(self.base + "history").text)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get("operations/read").status_code, 409)
        self.assertEqual(self.client.get(self.base + "archives").json()["notes"], [])

    def test_stop_between_claim_and_dispatch(self):
        from src.api import jobs
        from unittest.mock import patch

        entered, release = threading.Event(), threading.Event()
        claim = jobs.claim

        def pause(*args):
            value = claim(*args)
            entered.set()
            release.wait(6)
            return value

        with patch.object(jobs, "claim", pause), ThreadPoolExecutor(1) as pool:
            turn = pool.submit(self.turn, "claimed", "Never run this turn")
            try:
                self.assertTrue(entered.wait(4))
                reply = self.client.post("operations/claimed/cancel", json={})
                self.assertEqual(reply.json()["status"], "stopping")
            finally:
                release.set()
            response = turn.result().json()
        self.assertEqual(
            self.client.get("operations/claimed").json()["status"], "cancelled"
        )
        self.assertEqual(response["status"], "cancelled")
        self.model.assert_not_called()
        self.assertFalse(self.client.get(self.base + "history").json()["turns"])

    def test_withdraw_during_generation(self):
        self.consent("archive")
        entered = threading.Event()
        release = threading.Event()

        def model(messages):
            if self.model.call_count == 1:
                return call("archive_insert", text="peach")
            entered.set()
            release.wait(5)
            return "confirmed"

        self.model.side_effect = model
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.turn, "withdraw", "Remember peach")
            try:
                self.assertTrue(entered.wait(4))
                self.assertEqual(self.consent().status_code, 200)
            finally:
                release.set()
            self.assertEqual(future.result().status_code, 409)
        self.assertEqual(self.client.get(self.base + "archives").json()["notes"], [])
        self.assertEqual(self.client.get(self.base + "history").json()["turns"], [])

    def test_search_verification_is_not_a_bad_query(self):
        self.search_reply = httpx.Response(
            202,
            text='<form id="challenge-form">PROVIDER_BODY</form>',
            headers={"Content-Type": "text/html"},
        )
        for _ in range(2):
            response = self.turn("challenge", "/search public question")
            self.assertEqual(response.status_code, 502)
            out = response.json()
            self.assertEqual(out["status"], "web_verification")
            self.assertIn("DuckDuckGo", out["message"])
            self.assertNotIn("PROVIDER_BODY", response.text)
            self.assertNotIn("public question", response.text)
            self.assertFalse(out["retryable"])
        self.assertEqual(self.outbound, [(ENDPOINT, {"q": ["public question"]})])
        self.model.assert_not_called()
        self.assertEqual(self.client.get(self.base + "history").json()["turns"], [])

    def test_bad_search_input_never_leaves_the_app(self):
        for i, query in enumerate(("/search", "/search  ", "/search " + "x" * 501)):
            response = self.turn("empty" + str(i), query)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["status"], "invalid")
        self.assertFalse(self.outbound)
        self.model.assert_not_called()

    def test_unavailable_search_does_not_trigger_generation(self):
        for i, status in enumerate((200, 302, 429, 503)):
            self.search_reply = httpx.Response(
                status, text="unrecognized page", headers={"Content-Type": "text/html"}
            )
            response = self.turn("unavailable" + str(i), "/search weather")
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["status"], "web_unavailable")
            self.assertFalse(response.json()["retryable"])
        self.assertEqual(len(self.outbound), 4)
        self.model.assert_not_called()

    def test_exact_query_and_redacted_decisions(self):
        marker = "SYNTHETIC_SAGE"
        token = self.client.headers["Authorization"].split()[1]
        with self.assertLogs("chronicle.audit", level="INFO") as log:
            with self.assertNoLogs("django.request", level="WARNING"):
                self.assertEqual(self.client.get("missing-" + marker).status_code, 404)
                self.assertEqual(self.upload("../" + marker + ".txt").status_code, 400)
                self.assertEqual(
                    self.upload(marker + ".txt", b"a" * 257).status_code, 413
                )
                self.assertEqual(
                    self.upload(marker + ".pdf", b"%PDF-bad").status_code, 422
                )
                self.assertFalse(list((self.root / "staging").glob("*")))
                self.assertEqual(
                    self.turn("ok", "/calc sqrt(81)").json()["answer"], "9.0"
                )
                self.assertEqual(self.turn("bad", "/calc missing(81)").status_code, 400)
                self.model.return_value = call("perform_web_search", query=marker)
                self.assertEqual(self.turn("deny", "quote " + marker).status_code, 403)
                for _ in range(2):
                    self.assertEqual(
                        self.turn("send", "/search spring & summer").status_code, 200
                    )
                self.assertEqual(
                    self.turn("send", "/search " + marker).status_code, 409
                )
        self.assertEqual(self.outbound, [(ENDPOINT, {"q": ["spring & summer"]})])
        with self.backend.store.transaction(read_only=True) as db:
            receipts = [tuple(r) for r in db.execute("SELECT * FROM receipts")]
        for value in (marker, token, self.credentials["password"], "spring & summer"):
            self.assertNotIn(value, str(log.output) + str(receipts))
        rows = [json.loads(item.getMessage()) for item in log.records]
        self.assertTrue(any(r["decision"] == "denied" for r in rows))
        self.assertTrue(
            all(
                len(r["id"]) == 32 and r["elapsed_ms"] >= 0 and r["status"]
                for r in rows
            )
        )

    def test_window_recovery_and_cancellation(self):
        gate = self.backend.gate
        clock = Mock(return_value=gate.clock())
        gate.clock = clock
        gate.limits.update(login=1, tool=1, generation=1, upload=1)
        self.assertEqual(
            self.client.post("sessions", json=self.credentials).status_code, 429
        )
        self.assertEqual(self.upload("bad.exe").status_code, 400)
        self.assertEqual(self.upload("ok.txt").status_code, 429)
        self.assertFalse(list((self.root / "staging").glob("*")))
        self.assertEqual(self.turn("first", "/calc 4").status_code, 200)
        self.assertEqual(self.turn("second", "/search berries").status_code, 429)
        self.assertEqual(self.outbound, [])
        entered, release = threading.Event(), threading.Event()

        def model(messages):
            entered.set()
            release.wait(5)
            return "late"

        self.model.side_effect = model
        with ThreadPoolExecutor(1) as pool:
            turn = pool.submit(self.turn, "running", "test")
            try:
                self.assertTrue(entered.wait(4))
                response = self.client.post("operations/running/cancel", json={})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(turn.result(3).json()["status"], "cancelled")
            finally:
                release.set()
        self.assertEqual(self.turn("again", "test").status_code, 429)
        self.assertEqual(self.model.call_count, 1)
        clock.return_value += 61
        self.login()
        self.model.side_effect = None
        self.assertEqual(self.upload("ok.txt").status_code, 201)
        self.assertEqual(self.turn("next", "test").status_code, 200)
        self.assertEqual(self.turn("fresh", "/calc 4").status_code, 200)
