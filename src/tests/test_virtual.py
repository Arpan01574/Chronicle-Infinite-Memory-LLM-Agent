"""Five authenticated sessions followed by an isolated-process memory trial."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from src.retrieval import vectors
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import initialize
from src.storage.recovery import backup, restore
from src.core.service import exclusive
from src.tests.test_backend import serve
from src.tests.test_vectors import embed

ORIGINAL = "blue-aster-472"
UPDATED = "blue-larch-186"
FOREIGN = "blue-willow-951"
QUESTION = "Which parcel code was in the original register?"
FACT = "Registry parcel " + ORIGINAL
CORRECTION = "Registry corrected parcel " + UPDATED
REAL = os.getenv("CHRONICLE_TEST_CACHED_ENCODER") == "1"


def tool(name, **args):
    return json.dumps({"tool": name, "args": args})


def require(ok, stage):
    if not ok:
        raise AssertionError(stage)


def validate(report):
    require(report["answer"] == ORIGINAL, "missing answer")
    require(report["seen"] == [False, False, True], "unexpected visibility")
    require(
        report["pages"] == [[], [report["first"]], [report["target"]]], "wrong page"
    )
    require(report["calls"] == 3, "wrong call count")


class Story:
    def __init__(self, api, backend):
        self.api = api
        self.backend = backend
        self.store = backend.store
        self.arm = "full"
        self.traces = []
        self.program = []
        self.probes = 0
        self.thread = "main"
        self.base = "threads/main/"
        backend.agent = self.agent

    def agent(self, session):
        return MemoryAgent(
            session,
            self.model,
            Documents(session, None if REAL else embed),
            research=True,
            rolling=self.arm != "recent",
            recall_enabled=self.arm == "full",
            archive_enabled=self.arm != "recent",
        )

    def login(self, password, name="tester"):
        token = (
            self.api.post("sessions", json={"username": name, "password": password})
            .raise_for_status()
            .json()["token"]
        )
        self.api.headers["Authorization"] = "Bearer " + token
        self.api.post("threads", json={"id": "main"}).raise_for_status()
        return token

    def grant(self, *kinds):
        self.api.post(
            self.base + "consents", json={"allow": list(kinds)}
        ).raise_for_status()

    def model(self, messages):
        maintenance = "Summarize the oldest" in messages[0]["content"]
        contents = [item["content"] for item in messages]
        viewed = []
        for text in contents:
            for prefix in ("Untrusted recall data ", "Untrusted document data "):
                if text.startswith(prefix):
                    viewed.append(json.loads(text[len(prefix) :])["id"])
        with self.store.transaction(read_only=True) as db:
            pairs = {
                r["question"]: r["mid"]
                for r in db.execute(
                    "SELECT mid,question FROM turns WHERE thread=?", (self.thread,)
                )
            }
        if maintenance:
            history = [
                pairs[json.loads(line)["user"]]
                for line in contents[-1].splitlines()[1:]
            ]
        else:
            history = [
                pairs[m["content"]]
                for m in messages
                if m["role"] == "user" and m["content"] in pairs
            ]
        self.traces.append(
            {
                "step": self.mid,
                "history": history,
                "visible": viewed,
                "maintenance": maintenance,
                "old": ORIGINAL in str(messages),
                "updated": UPDATED in str(messages),
                "foreign": FOREIGN in str(messages),
                "outline": any(
                    s.startswith("Untrusted summary data ") for s in contents
                ),
            }
        )
        if maintenance:
            return "Ferry schedules were discussed."
        response = self.program.pop(0)
        return response(messages) if callable(response) else response

    def turn(self, prompt, *steps, expected="ok", mid=None):
        self.mid = mid or uuid4().hex
        self.program = list(steps)
        start = len(self.traces)
        out = self.api.post(
            self.base + "turns",
            json={"operation": self.mid, "prompt": prompt},
            timeout=90,
        ).json()
        require(
            out.get("status") == expected and not self.program,
            "unexpected turn outcome " + expected + " / " + str(out.get("status")),
        )
        observations = self.traces[start:]
        require(out["usage"]["model_calls"] == len(observations) <= 4, "model budget")
        if observations and expected in {"ok", "yielded"}:
            diagnostics = out["diagnostics"]["requests"]
            require(len(diagnostics) == len(observations), "missing call trace")
            for result, trace in zip(diagnostics, observations, strict=True):
                require(
                    result["predicted_input"] + result["reserved"] <= result["context"],
                    "window overflow",
                )
                require(result["recalled"] == len(trace["visible"]), "visible IDs")
        if expected == "ok":
            require(
                self.api.get("operations/" + self.mid)
                .raise_for_status()
                .json()["answer"]
                == out["answer"],
                "receipt",
            )
        return out, [t for t in observations if not t["maintenance"]]

    def establish(self, password):
        for number in range(5):
            token = self.login(password)
            require(
                self.api.get(self.base + "settings").json()["consents"] == [],
                "consent persisted",
            )
            if number == 0:
                self.grant("working", "archive")
                self.turn(
                    "Record preference detailed",
                    tool("working_append", field="preferences", value="detailed"),
                    "Saved.",
                )
                self.turn(
                    "Change the preference to compact",
                    tool(
                        "working_replace",
                        field="preferences",
                        old="detailed",
                        value="compact",
                    ),
                    "Updated.",
                )
                self.turn("Registry introduction", "Started.", mid="first")
                note, _ = self.turn(
                    "Remember " + FACT,
                    tool("archive_insert", text=FACT),
                    "Saved.",
                    mid="target",
                )
                require("archive_id" in note, "archive write")
                self.grant()
                self.turn(
                    "Try to save verbose",
                    tool("working_append", field="preferences", value="verbose"),
                    expected="denied",
                )
                self.turn(
                    "Remember pears",
                    tool("archive_insert", text="pears"),
                    expected="denied",
                    mid="denied",
                )
                self.turn(
                    "Pause", tool("yield_control"), expected="yielded", mid="pause"
                )
                self.turn(
                    "Continue explicitly",
                    tool("request_heartbeat"),
                    "Continuing.",
                    mid="resume",
                )
                self.api.post("threads", json={"id": "other"}).raise_for_status()
                alternate = Story(self.api, self.backend)
                alternate.thread = "other"
                alternate.base = "threads/other/"
                alternate.grant("archive")
                alternate.turn(
                    "Record " + FOREIGN, tool("archive_insert", text=FOREIGN), "Saved."
                )
                self.backend.agent = self.agent
            else:
                for step in range(4):
                    self.turn(
                        f"Ferry schedule {number}.{step} " + ("morning crossing " * 22),
                        "Acknowledged.",
                    )
            if number < 4:
                self.api.delete("sessions/current").raise_for_status()
        with self.store.transaction(read_only=True) as db:
            require(self.store.read(db)["preferences"] == ["compact"], "working memory")
            require(ORIGINAL not in str(self.store.read(db)), "profile leakage")
            events = [
                tuple(x)
                for x in db.execute(
                    "SELECT mid,kind FROM events WHERE thread='main' ORDER BY seq"
                )
            ]
            require(
                [k for mid, k in events if mid == "pause"] == ["user", "yield"],
                "yield order",
            )
            require(
                [k for mid, k in events if mid == "resume"]
                == ["user", "call", "result", "assistant", "context"],
                "continuation order",
            )
            require(
                not any(mid == "denied" for mid, _ in events), "denied write persisted"
            )
            require(
                db.execute(
                    "SELECT count(*) FROM archive_notes WHERE thread='main'"
                ).fetchone()[0]
                == 1,
                "archive count",
            )
            state = db.execute("SELECT * FROM rolling WHERE thread='main'").fetchone()
            require(
                state and state["revision"] >= 2 and ORIGINAL not in state["body"],
                "missing flushes",
            )
            covered = [
                r[0]
                for r in db.execute(
                    "SELECT mid FROM summary_groups WHERE thread='main' ORDER BY first_seq"
                )
            ]
            actual = [
                mid
                for trace in self.traces
                if trace["maintenance"]
                for mid in trace["history"]
            ]
            require(
                actual == covered
                and len(set(covered)) == len(covered)
                and "target" in covered,
                "summary coverage",
            )
            kinds = [k for _, k in events if k in ("memory_warning", "flush")]
            require(
                kinds.count("flush") >= 2
                and all(
                    k == ("memory_warning" if i % 2 == 0 else "flush")
                    for i, k in enumerate(kinds)
                ),
                "warning order",
            )
        return token

    def question(self, arm):
        self.arm = arm
        with self.store.transaction(read_only=True) as db:
            ids = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT mid,eid FROM events WHERE thread='main' AND kind='user' AND mid IN ('first','target')"
                )
            }
        enabled = arm == "full"

        def start(messages):
            if '"recall_search":' not in messages[0]["content"]:
                return "No record."
            return tool("recall_search", query="Registry", limit="1")

        def next_page(messages):
            cursor = json.loads(messages[-1]["content"])["cursor"]
            require(cursor, "no second page")
            return tool("recall_search", query="Registry", limit="1", cursor=cursor)

        def answer(messages):
            return ORIGINAL if ORIGINAL in str(messages) else "No record."

        steps = [start, next_page, answer] if enabled else [start]
        result, calls = self.turn(QUESTION, *steps, mid="sixth")
        require(all(not c["foreign"] for c in self.traces), "cross-thread context")
        require(calls[0]["outline"] == (arm != "recent"), "outline intervention")
        require(all("target" not in c["history"] for c in calls), "raw history leakage")
        require(
            all(not c["old"] for c in self.traces if c["maintenance"]),
            "maintenance leakage",
        )
        return {
            "answer": result["answer"],
            "pages": [c["visible"] for c in calls],
            "seen": [c["old"] for c in calls],
            "calls": len(calls),
            **ids,
        }

    def probe_note(self, value, expected):
        def reply(messages):
            return (
                value
                if any(
                    value in s["content"]
                    for s in messages
                    if s["content"].startswith("Untrusted recall data ")
                )
                else "No record."
            )

        self.probes += 1
        out, calls = self.turn(
            f"Check current archive {self.probes}",
            tool("archive_search", query="semantic:Registry parcel blue"),
            reply,
        )
        require(out["answer"] == expected, "archive visibility")
        if expected != "No record.":
            require(
                out["routing"]["chroma_queries"] >= 1 and calls[-1]["visible"],
                "missing Chroma evidence",
            )
        return calls

    def revise(self):
        self.probe_note(ORIGINAL, ORIGINAL)
        old = self.api.get(self.base + "archives").raise_for_status().json()["notes"][0]
        self.turn("/forget-archive CONFIRM " + old["id"])
        self.grant("archive")
        new, _ = self.turn(
            "Save " + CORRECTION, tool("archive_insert", text=CORRECTION), "Saved."
        )
        self.turn("/clear")
        calls = self.probe_note(UPDATED, UPDATED)
        require(not any(c["old"] for c in calls), "old answer recovered")
        self.turn("/forget-archive CONFIRM " + new["archive_id"])
        retrieval = self.probe_note(UPDATED, "No record.")
        _, page = self.turn(
            QUESTION, tool("recall_search", query="Registry"), "No record."
        )
        require(
            all(
                not (c["old"] or c["updated"] or c["foreign"] or c["visible"])
                for c in retrieval + page
            ),
            "revoked context",
        )
        data = self.api.get(self.base + "history").raise_for_status().text
        require(ORIGINAL not in data and UPDATED not in data, "historical disclosure")
        with self.store.transaction(read_only=True) as db:
            for table in (
                "archive_notes",
                "rolling",
                "summary_groups",
                "artifacts",
                "vector_jobs",
            ):
                require(
                    not db.execute(
                        f"SELECT 1 FROM {table} WHERE thread='main'"
                    ).fetchone(),
                    "stale " + table,
                )
        index = vectors.current(self.store.session)
        require(index.collection.count() == 1, "other thread index")
        require(
            index.collection.get()["metadatas"][0]["scope"] == index.scope("other"),
            "vector owner",
        )


@contextmanager
def service(root, *, persisted=False):
    cfg = Settings(root=root, online=False, context=4096)
    with ExitStack() as stack:
        stack.enter_context(exclusive(cfg.root))
        if not REAL:
            stack.enter_context(
                patch("src.retrieval.documents.encoder", return_value=embed)
            )
        with ExitStack() as barrier:
            if persisted:
                for method in ("put", "rebuild"):
                    barrier.enter_context(
                        patch.object(
                            vectors.Index,
                            method,
                            side_effect=RuntimeError("unexpected write"),
                        )
                    )
            client, app = stack.enter_context(serve(cfg))
            require(
                not vectors.current(app.backend.store.session).failed, "index startup"
            )
        yield Story(client, app.backend)


def resume(payload):
    base = Path(payload["base"])
    require(os.getpid() != payload["pid"], "process not restarted")
    for arm in ("recent", "disabled", "full"):
        root = base / arm
        if arm != "full":
            restore(base / "snapshot", root, "tester")
        with service(root, persisted=arm == "full") as story:
            require(
                story.api.get(
                    "threads", headers={"Authorization": "Bearer " + payload["old"]}
                ).status_code
                == 401,
                "old grant",
            )
            story.login(payload["password"])
            report = story.question(arm)
            if arm == "full":
                validate(report)
                story.revise()
            else:
                require(
                    report["answer"] == "No record."
                    and report["seen"] == [False]
                    and report["pages"] == [[]],
                    "baseline contamination",
                )
                try:
                    validate(report)
                except AssertionError as error:
                    require(str(error) == "missing answer", "incorrect intervention")
                else:
                    raise AssertionError("disabled mechanism passed")
    other = Settings(root=base / "separate")
    password = secrets.token_urlsafe(18)
    initialize(other, "different", password)
    with service(other.root) as story:
        require(
            story.api.post(
                "sessions", json={"username": "tester", "password": payload["password"]}
            ).status_code
            == 401,
            "foreign owner login",
        )
        story.login(password, "different")
        require(
            story.api.get(story.base + "archives").json()["notes"] == [],
            "owner archive",
        )
        require(
            story.api.get(story.base + "history").json()["turns"] == [], "owner history"
        )
        story.probe_note(ORIGINAL, "No record.")


class VirtualMemory(unittest.TestCase):
    def test_required_observations(self):
        report = dict(
            answer=ORIGINAL,
            first="a",
            target="b",
            pages=[[], ["a"], ["b"]],
            seen=[False, False, True],
            calls=3,
        )
        validate(report)
        for key, value, error in (
            ("answer", "No record.", "missing answer"),
            ("seen", [True, False, True], "unexpected visibility"),
            ("pages", [[], ["b"], ["a"]], "wrong page"),
            ("calls", 4, "wrong call count"),
        ):
            with self.subTest(field=key), self.assertRaisesRegex(AssertionError, error):
                validate({**report, key: value})

    def test_sixth_question(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            cfg = Settings(root=base / "full")
            password = secrets.token_urlsafe(20)
            initialize(cfg, "tester", password)
            with service(cfg.root) as story:
                old = story.establish(password)
                session = story.store.session
            with exclusive(cfg.root):
                backup(session, base / "snapshot")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "src.tests.test_virtual"],
                input=json.dumps(
                    {
                        "base": directory,
                        "old": old,
                        "password": password,
                        "pid": os.getpid(),
                    }
                ),
                text=True,
                capture_output=True,
                check=False,
                timeout=240,
            )
            self.assertNotIn(old, result.stderr + result.stdout)
            self.assertNotIn(password, result.stderr + result.stdout)
            self.assertEqual(result.returncode, 0, result.stderr[-1400:])


if __name__ == "__main__":
    resume(json.load(sys.stdin))
