"""A single local Django ASGI application. No chat UI imports or cookie auth."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
import logging
import secrets
import threading
import time
from uuid import uuid4

from src.core import health, identity, policy
from src.core.config import HOST
from src.core.session import Session
from src.storage.store import Store

MAX_BODY = 65536
SESSION_SECONDS = 900


class Refused(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


@dataclass
class Grant:
    owner: str
    expires: float
    operator: bool = False
    identifier: str = field(default_factory=lambda: uuid4().hex)
    active: dict = field(default_factory=dict)
    consents: dict = field(default_factory=dict)
    revoked: threading.Event = field(default_factory=threading.Event)

    def stop(self):
        self.revoked.set()
        self.consents.clear()
        for work in self.active.values():
            work.stop.set()


class Backend:
    """Session state belongs to the single ASGI event loop and expires on restart."""

    def __init__(self, cfg, ttl):
        from src.agent.runtime import MemoryAgent

        self.agent = MemoryAgent
        self.proof = secrets.token_hex(32)
        self.operator = secrets.token_hex(32)
        self.cfg = cfg
        self.owner = health.owner(cfg)["owner"]
        health.database(cfg)
        self.store = Store(Session(cfg, self.owner, "system"))
        with self.store.transaction(read_only=True) as db:
            self.created = db.execute(
                "SELECT created FROM users WHERE id=?", (self.owner,)
            ).fetchone()[0]
        self.ttl = min(ttl, SESSION_SECONDS)
        self.sessions = {}
        self.gate = policy.Gate()
        self.permissions = asyncio.Lock()
        self.failures = deque()
        self.verifying = 0
        self._desktop = None

    def enable_desktop(self, ticket):
        """Called by the local launcher before accepting requests."""
        self._desktop = (sha256(ticket.encode()).digest(), time.monotonic() + 120)

    def redeem_desktop(self, ticket):
        """Consume the handoff on the ASGI loop and issue an ordinary UI session."""
        if (
            not self._desktop
            or not isinstance(ticket, str)
            or len(ticket) != 43
            or not ticket.isascii()
        ):
            raise Refused(401, "unauthorized")
        digest, deadline = self._desktop
        if time.monotonic() >= deadline or not secrets.compare_digest(
            digest, sha256(ticket.encode()).digest()
        ):
            raise Refused(401, "unauthorized")
        self._desktop = None
        return self.issue()

    def expire(self):
        now = time.monotonic()
        for key, grant in list(self.sessions.items()):
            if grant.expires <= now:
                self.sessions.pop(key).stop()

    async def login(self, username, password):
        now = time.monotonic()
        while self.failures and self.failures[0] <= now - 60:
            self.failures.popleft()
        if len(self.failures) + self.verifying >= 5 or self.verifying >= 2:
            raise Refused(429, "throttled")
        self.verifying += 1
        try:
            valid = await asyncio.to_thread(
                identity.authenticate, self.cfg, username, password
            )
        finally:
            self.verifying -= 1
        if not valid or username != self.owner:
            self.failures.append(time.monotonic())
            raise Refused(401, "unauthorized")
        return self.issue()

    def issue(self, *, operator=False):
        self.expire()
        if len(self.sessions) >= 32:
            raise Refused(429, "throttled")
        token = secrets.token_urlsafe(32)
        grant = Grant(self.owner, time.monotonic() + self.ttl, operator=operator)
        self.sessions[sha256(token.encode()).digest()] = grant
        return dict(
            token=token, expires_in=self.ttl, owner=grant.owner, created=self.created
        )

    def authenticate(self, request, *, logout=False):
        return self.authorize(request.headers.get("Authorization", ""), logout=logout)

    def authorize(self, header, *, logout=False):
        self.expire()
        scheme, _, value = header.partition(" ")
        key = sha256(value.encode()).digest()
        if scheme != "Bearer" or key not in self.sessions:
            raise Refused(401, "unauthorized")
        if logout:
            self.sessions.pop(key).stop()
            return
        return self.sessions[key]


async def reject(send, status, reason, drain=None, *, next_action=None):
    # A close with unread TCP payload can hide the HTTP status behind a
    # Windows connection reset. Bound both bytes discarded and time spent.
    if drain is not None:
        remaining = 2 * MAX_BODY
        try:
            async with asyncio.timeout(0.25):
                while remaining > 0:
                    packet = await drain()
                    if packet["type"] == "http.disconnect":
                        return
                    remaining -= len(packet.get("body", b""))
                    if not packet.get("more_body"):
                        break
        except TimeoutError:
            pass
    payload = {"status": reason}
    if next_action:
        payload["next_action"] = next_action
    raw = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"cache-control", b"no-store"),
                (b"content-length", str(len(raw)).encode()),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": raw})


class LocalASGI:
    """Apply host and transport limits before Django spools the HTTP body."""

    def __init__(self, backend, port, django_app):
        self.backend = backend
        self.host = f"{HOST}:{port}".encode()
        self.django = django_app

    async def __call__(self, scope, receive, send):
        with self.backend.gate.audit() as record:

            async def report(packet):
                if packet["type"] == "http.response.start":
                    record["status"] = packet["status"]
                await send(packet)

            await self.dispatch(scope, receive, report)

    async def dispatch(self, scope, receive, send):
        if scope["type"] != "http":
            raise RuntimeError("HTTP only")
        headers = {}
        for name, value in scope["headers"]:
            name = name.lower()
            if (
                b"_" in name
                or name in headers
                and name
                in (
                    b"host",
                    b"content-length",
                    b"content-type",
                    b"authorization",
                    b"transfer-encoding",
                    b"x-document-name",
                    b"x-upload-step",
                    b"if-match",
                    b"x-confirm-purge",
                    b"x-confirm-remove",
                )
            ):
                return await reject(send, 400, "invalid", receive)
            headers[name] = value
        if (
            headers.get(b"host") != self.host
            or (scope.get("client") or ("",))[0] != HOST
            or any(
                key in headers
                for key in (
                    b"origin",
                    b"cookie",
                    b"forwarded",
                    b"x-forwarded-host",
                    b"content-encoding",
                )
            )
            or scope.get("query_string")
        ):
            return await reject(send, 403, "denied", receive)
        from src.api.api_files import accepting, stream_upload

        if accepting(scope):
            return await stream_upload(self, scope, headers, receive, send)
        size = headers.get(b"content-length")
        if size is not None and (
            not size.isdigit() or len(size) > 10 or int(size) > MAX_BODY
        ):
            return await reject(send, 413, "size", receive)
        # Enforce actual bytes and elapsed time for chunked requests too.
        body = bytearray()
        try:
            async with asyncio.timeout(10):
                while True:
                    packet = await receive()
                    if packet["type"] == "http.disconnect":
                        return
                    chunk = packet.get("body", b"")
                    if len(body) + len(chunk) > MAX_BODY:
                        return await reject(
                            send,
                            413,
                            "size",
                            receive if packet.get("more_body") else None,
                        )
                    body.extend(chunk)
                    if not packet.get("more_body"):
                        break
        except TimeoutError:
            return await reject(send, 408, "timeout")

        if size is not None and int(size) != len(body):
            return await reject(send, 400, "invalid")
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.django(dict(scope, chronicle=self.backend), replay, send)


def application(cfg, port, *, ttl=SESSION_SECONDS):
    from django.conf import settings
    from django.core.asgi import get_asgi_application

    if not settings.configured:
        settings.configure(
            DEBUG=False,
            SECRET_KEY=secrets.token_urlsafe(64),
            ROOT_URLCONF="src.api.routes",
            ALLOWED_HOSTS=[HOST],
            INSTALLED_APPS=[],
            MIDDLEWARE=[],
            LOGGING_CONFIG=None,
            DATA_UPLOAD_MAX_MEMORY_SIZE=MAX_BODY,
            USE_TZ=True,
            USE_I18N=False,
        )
    if settings.ROOT_URLCONF != "src.api.routes" or settings.DEBUG:
        raise RuntimeError("Start Chronicle in a dedicated backend process")
    logging.getLogger("django.request").addFilter(policy.suppress_request_details)
    return LocalASGI(Backend(cfg, ttl), port, get_asgi_application())
