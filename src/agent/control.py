"""Per-request deadlines shared by scheduling, database, tools and inference."""

import asyncio
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
import threading
import time
from uuid import uuid4

CONTROLS = {"request_heartbeat": (), "yield_control": ()}
RESEARCH_LIMIT = 24
SUMMARY_LIMIT = 12
PAGE_TOOLS = {"recall_search", "archive_search", "search_knowledge_base"}
EDIT_TOOLS = {"working_append", "working_replace", "archive_insert"}
DIRECT_EFFECTS = {
    "/clear",
    "/cleanup",
    "/forget",
    "/remove",
    "/purge",
    "/forget-archive",
    "/mode",
    "/teach",
    "/search",
    "/pdf",
}


class Limit(Exception):
    """The current request has exhausted a non-renewable allowance."""


@dataclass
class Usage:
    commands: int = 0
    effects: int = 0
    pages: int = 0
    model_calls: int = 0
    maintenance_calls: int = 0
    lookups: int = 0
    actions: int = 0

    def charge(self, field, maximum):
        value = getattr(self, field)
        if value >= maximum:
            raise Limit
        setattr(self, field, value + 1)


def call_key(name, args):
    # Normalize defaults so spelling out the default first page cannot
    # consume the rest of a research turn with identical lookups.
    if name in {"recall_search", "archive_search"}:
        args = {"cursor": "start", "limit": "2", **args}
    elif name == "search_knowledge_base":
        args = {"offset": "0", **args}
    return name, tuple(sorted(args.items()))


CURRENT = ContextVar("chronicle_work", default=None)
CALLS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="chronicle-call")


@dataclass(frozen=True)
class Work:
    id: str
    stop: object
    deadline: float
    gate: object = None

    @classmethod
    def new(cls, stop=None, timeout=150, *, gate=None):
        return cls(
            uuid4().hex,
            stop or threading.Event(),
            time.monotonic() + min(timeout, 150),
            gate,
        )

    def check(self):
        if self.stop.is_set():
            raise InterruptedError
        if self.deadline <= time.monotonic():
            raise TimeoutError

    def seconds_left(self):
        self.check()
        return max(0.001, self.deadline - time.monotonic())


def check():
    if work := CURRENT.get():
        work.check()


def spend(kind):
    if work := CURRENT.get():
        work.check()
        if work.gate is not None:
            work.gate.charge(kind)


def remaining(default):
    work = CURRENT.get()
    if work is None:
        return default
    return min(default, work.seconds_left())


@contextmanager
def active(work):
    token = CURRENT.set(work)
    try:
        yield
    finally:
        CURRENT.reset(token)


@contextmanager
def acquire(lock):
    while not lock.acquire(timeout=remaining(0.025)):
        check()
    try:
        check()
        yield
    finally:
        lock.release()


def bounded(fn, *args, **kwargs):
    if CURRENT.get() is None:
        return fn(*args, **kwargs)
    check()

    def perform():
        check()
        return fn(*args, **kwargs)

    task = CALLS.submit(copy_context().run, perform)
    try:
        while not wait([task], timeout=0.025).done:
            check()
        check()
        return task.result()
    finally:
        task.cancel()


async def interruptible(awaitable):
    task = asyncio.create_task(awaitable)
    try:
        while not task.done():
            check()
            await asyncio.wait([task], timeout=0.025)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def submitted(work, fn, *args):
    with active(work):
        check()
        return fn(*args)


def native(message):
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        return message.get("content")
    if (
        not isinstance(calls, list)
        or len(calls) != 1
        or message.get("content", "").strip()
    ):
        raise ValueError("Expected one tool request")
    import json

    try:
        function = calls[0]["function"]
        if not isinstance(function, dict) or not isinstance(
            function.get("arguments"), dict
        ):
            raise ValueError("Invalid tool response")
        return json.dumps(
            {"tool": function["name"], "args": function["arguments"]}, allow_nan=False
        )
    except (KeyError, TypeError):
        raise ValueError("Invalid tool response") from None
