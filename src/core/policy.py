"""Single-workspace rate limits and content-free backend decision records."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import threading
import time
from uuid import uuid4


class Throttled(Exception):
    pass


class Gate:
    def __init__(self):
        self.clock = time.monotonic
        self.lock = threading.Lock()
        self.limits = dict(login=30, upload=20, tool=120, generation=60)
        self.windows = {key: deque() for key in self.limits}
        self.recent = deque(maxlen=512)

    def charge(self, kind):
        with self.lock:
            now = self.clock()
            window = self.windows[kind]
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= self.limits[kind]:
                raise Throttled
            window.append(now)

    @contextmanager
    def audit(self):
        record = dict(id=uuid4().hex, action="ingress", status=499)
        token = CURRENT.set(record)
        before = time.monotonic()
        try:
            yield record
        except Exception:
            record["status"] = 500
            raise
        finally:
            CURRENT.reset(token)
            status = record["status"]
            record.update(
                decision={
                    401: "unauthorized",
                    403: "denied",
                    409: "conflict",
                    429: "throttled",
                    499: "disconnected",
                }.get(
                    status,
                    "allowed"
                    if status < 400
                    else "failed"
                    if status >= 500
                    else "rejected",
                ),
                elapsed_ms=round(1000 * (time.monotonic() - before), 2),
            )
            self.recent.append(record.copy())
            logging.getLogger("chronicle.audit").info(json.dumps(record))


CURRENT = ContextVar("chronicle_decision", default=None)


def action(name):
    # Call only with internal route names. Never record request paths or values.
    if record := CURRENT.get():
        record["action"] = name


def suppress_request_details(record):
    # Django includes raw URLs and exceptions in its default error records.
    request = getattr(record, "request", None)
    return "chronicle" not in getattr(request, "scope", {})
