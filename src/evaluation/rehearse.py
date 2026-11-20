"""Record a synthetic, offline Chainlit and Django rehearsal. No live inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from multiprocessing import get_context
import os
from pathlib import Path
from queue import Queue
import secrets
import socket
import tempfile
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

from src.evaluation import capture as c
from src.evaluation.dataset import digest
from src.evaluation.doc_study import call, items
from src.evaluation.runner import private_folder, write
from src.evaluation.scripted_provider import transport
from src.agent import control
from src.storage import display
from src.core import policy
from src.agent.runtime import MemoryAgent
from src.core.config import HOST, PROJECT, Settings
from src.retrieval.evidence import normalize
from src.core.identity import initialize
from src.core.service import exclusive


class Script:
    current = ""
    calls = 0

    def __call__(self, messages):
        self.calls += 1
        if "Summarize the oldest" in messages[0]["content"]:
            return "Discussed the fictional project and its costs."
        key = self.current
        if key == "code":
            return '```python\ndef monthly_share(total: int) -> float:\n    """Divide a budget into thirds."""\n    return total / 3\n```'
        if key == "explain":
            return "Like sharing coins, three equal rounded amounts leave one paisa. Which month should get it?"
        if key == "allocation":
            if messages[-1]["role"] == "tool":
                return (
                    "INR 83,333.33 per month."
                    if "83333.33" in str(messages[-1])
                    else "Unknown."
                )
            return call("evaluate_math_expression", expression=c.CALC)
        rows = items(messages, "document")
        if key == "choice" and not rows:
            return call("search_knowledge_base", query=c.BUDGET)
        quotes = ["The total budget for Project Aurora is INR"]
        if key == "brief":
            quotes = [
                "Project Aurora processes documents locally.",
                "It uses Python, FastAPI, PostgreSQL",
                *quotes,
            ]
        if key == "technical":
            quotes = [
                "Accept selectable PDF and Markdown files.",
                "Extract the text, retain page references",
                "The FastAPI service runs the Python parser.",
                "PostgreSQL stores document versions",
            ]
        claims = []
        for quote in quotes:
            for row in rows:
                if normalize(quote) in normalize(row["text"]):
                    claims.append(dict(id=row["id"], quote=quote))
                    break
        return json.dumps(dict(claims=claims))


class Observer:
    def __init__(self, run, backend):
        self.run = run
        self.backend = backend
        self.turns = Queue()
        self.uploads = Queue()
        self.original = display.original
        self.reader = Script()
        self.backend.agent = self.agent

    def attachment(self, db, thread, mid, version):
        key = self.original(db, thread, mid, version)
        self.uploads.put(
            (thread, mid, version, control.CURRENT.get().id, policy.CURRENT.get())
        )
        return key

    def agent(self, session):
        turns = self.turns

        class Observed(MemoryAgent):
            async def achat(self, prompt, **kwargs):
                decision = policy.CURRENT.get()
                args = []
                tool = self.tools.run_tool
                change = self.store.change

                def record_tool(name, params, **options):
                    args.append({k: v for k, v in params.items() if k != "content"})
                    return tool(name, params, **options)

                def record_state(field, value, operation, **options):
                    if operation != "forget":
                        args.append(
                            dict(
                                field=field,
                                value=list(value)
                                if isinstance(value, tuple)
                                else value,
                                operation=operation,
                            )
                        )
                    return change(field, value, operation, **options)

                self.tools.run_tool = record_tool
                self.store.change = record_state
                out = await super().achat(prompt, **kwargs)
                turns.put(
                    (
                        self,
                        prompt,
                        kwargs["mid"],
                        kwargs["work"].id,
                        decision,
                        out.copy(),
                        args,
                    )
                )
                return out

        return Observed(session)

    def perform(self, page, index, origin):
        step = c.STEPS[index]
        self.reader.current = step.key
        self.reader.calls = 0
        print("Rehearsing", step.key, flush=True)
        page.locator("#stop-button").wait_for(state="hidden")
        if step.upload:
            with page.expect_response(
                lambda r: r.request.method == "POST" and "/project/file" in r.url
            ) as sent:
                page.locator('input[type="file"]').first.set_input_files(
                    str(PROJECT / "samples" / step.upload)
                )
            if not sent.value.ok:
                raise ValueError("Upload failed")
            page.get_by_text(step.upload, exact=True).last.wait_for()
        page.locator("#chat-input").fill(step.prompt)
        # Count occurrences after typing. A previous response or the user's
        # own mode command must not satisfy the terminal marker.
        before = page.evaluate(
            r"s => document.body.innerText.replace(/\s+/g,' ').split(s).length",
            step.marker,
        )
        page.locator("#chat-submit").click()
        upload = self.uploads.get(timeout=150) if step.upload else None
        if step.key == "replace":
            thread, mid, _, work, decision = upload
            out = dict(status="indexed", answer="indexed", actions=[])
            args = []
            agent = self.last
        else:
            agent, prompt, mid, work, decision, out, args = self.turns.get(timeout=150)
            thread = agent.session.thread
            self.last = agent
            if prompt != step.prompt or work != out["work_id"]:
                raise ValueError("Operation mismatch")
        if normalize(step.marker) not in normalize(
            out.get("answer", "") or out.get("message", "")
        ):
            raise ValueError(
                f"Missing marker in {step.key} ({out['status']}, {out.get('support', '')})"
            )
        page.wait_for_function(
            r"([s,n]) => document.body.innerText.replace(/\s+/g,' ').split(s).length>n",
            arg=[step.marker, before],
        )
        page.locator("#stop-button").wait_for(state="hidden")
        if decision not in self.backend.gate.recent or decision["action"] != (
            "documents" if step.key == "replace" else "turns"
        ):
            raise ValueError("Missing policy decision")
        with agent.store.transaction(read_only=True) as db:
            row = db.execute(
                "SELECT version,source_id,original FROM documents WHERE thread=?",
                (thread,),
            ).fetchone()
            if step.key != "replace":
                receipt = db.execute(
                    "SELECT status FROM api_operations WHERE thread=? AND client=? AND work=?",
                    (thread, mid, work),
                ).fetchone()
                if not receipt or receipt[0] != out["status"]:
                    raise ValueError("Missing terminal receipt")
        attachment = None
        if upload:
            t, m, v, w, d = upload
            if (
                (t, m, v) != (thread, mid, row["version"])
                or d not in self.backend.gate.recent
                or d["decision"] != "allowed"
                or d["action"] != "documents"
            ):
                raise ValueError("Unverified upload")
            if (
                sha256(row["original"]).hexdigest()
                != c.samples()[step.upload]["sha256"]
            ):
                raise ValueError("Wrong attachment bytes")
            attachment = dict(
                policy=c.opaque(self.run, d["id"]), work=c.opaque(self.run, w)
            )
            attachment["id"] = c.opaque(
                self.run,
                step.key,
                c.opaque(self.run, mid),
                attachment["policy"],
                attachment["work"],
                v,
            )
        if pdf := out.get("pdf"):
            from pypdf import PdfReader

            response = page.request.get(
                f"{origin}/chronicle/download/{thread}/{pdf['id']}", max_redirects=0
            )
            if not response.ok or "pdf and markdown files" not in normalize(
                PdfReader(BytesIO(response.body())).pages[0].extract_text()
            ):
                raise ValueError("Invalid PDF download")
        if any(not a["completed"] for a in out["actions"]):
            raise ValueError("Uncommitted action")
        profile = agent.store.profile().get("preferences", [])
        pref = {
            (): "none",
            ("concise answers",): "concise",
            ("short bullet points",): "short",
        }[tuple(profile)]
        route = out.get("routing", {})
        if route.get("generation_calls", 0) != self.reader.calls:
            raise ValueError("Missing HTTP calls")
        opened, closed = c.offsets(index)
        mid, work, policy_id = [
            c.opaque(self.run, x) for x in (mid, work, decision["id"])
        ]
        event = c.bind(self.run, step.key, mid, work, policy_id, opened, closed)

        def calls(kind, count):
            return [c.opaque(event, kind, i) for i in range(count)]

        return dict(
            run=self.run,
            id=event,
            key=step.key,
            shot=step.shot,
            role=step.role,
            thread=c.opaque(self.run, thread),
            process=c.opaque(self.run, os.getpid()),
            mid=mid,
            work=work,
            policy=policy_id,
            decision=decision["decision"],
            opened=opened,
            closed=closed,
            mode=agent.store.settings()["mode"],
            visible=True,
            profile=pref,
            source=row["source_id"] if row else None,
            version=row["version"] if row else None,
            outcome=digest(out["answer"] or out.get("message", "")),
            status=out["status"],
            reply=c.opaque(self.run, out["reply_id"]) if out.get("reply_id") else None,
            upload=bool(upload),
            attachment=attachment,
            download=bool(pdf),
            actions=[a["tool"] for a in out["actions"]],
            arguments=args,
            citations=out.get("citations", []),
            chroma=route.get("chroma_queries", 0),
            retrieval=calls("retrieval", route.get("retriever_calls", 0)),
            generation=calls("generation", self.reader.calls),
        )


def session(root, password, run, indices):
    from playwright.sync_api import sync_playwright
    from src.tests.browser import server
    from src.tests.test_backend import serve

    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cfg = Settings(root=root, port=port, context=8192, online=False)
    origin = f"http://{HOST}:{port}"
    if 0 in indices:
        initialize(cfg, "operator", password)
    with (
        exclusive(root),
        serve(cfg) as (api, app),
        server(cfg, api.base_url.port, app.backend.proof),
        sync_playwright() as play,
    ):
        observer = Observer(run, app.backend)
        browser = play.chromium.launch(
            channel=os.getenv("CHRONICLE_BROWSER", "chrome"),
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-sync",
                "--disable-component-update",
            ],
        )
        context = browser.new_context(
            service_workers="block", viewport=dict(width=1440, height=900)
        )
        context.route(
            "**/*",
            lambda r: (
                r.continue_() if r.request.url.startswith(origin + "/") else r.abort()
            ),
        )
        page = context.new_page()
        page.set_default_timeout(30000)
        page.goto(origin, wait_until="domcontentloaded")
        secret = page.locator('input[type="password"]')
        secret.wait_for()
        page.locator("input").first.fill("operator")
        secret.fill(password)
        secret.press("Enter")
        page.locator("#chat-input").wait_for()
        page.locator("#chat-settings-open-modal").wait_for()
        with (
            transport(observer.reader),
            patch.object(display, "original", observer.attachment),
        ):
            result = [observer.perform(page, i, origin) for i in indices]
        browser.close()
        return result


def browser(root, run):
    password = secrets.token_urlsafe(24)
    events = []
    for indices in (range(1), range(1, len(c.STEPS))):
        # Each process owns a fresh Django, Chainlit, Chrome and Chroma lifecycle.
        with ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn")
        ) as executor:
            events.extend(
                executor.submit(session, root, password, run, indices).result()
            )
    c.check_steps(run, events)
    return events


def probe(run, key, terminal, observation, count):
    return dict(
        run=run,
        role="research",
        key=key,
        terminal=terminal,
        id=c.opaque(run, key, terminal, observation, count),
        observation=observation,
        calls=count,
    )


def research(root, run, model):
    from src.evaluation import dialogue, doc_study
    import sqlite3
    from contextlib import closing

    story = dialogue.STORIES[0]
    base = root / "dialogue"
    base.mkdir()
    reader = dialogue.Reader()
    with transport(reader):
        history = dialogue.prepare(base, story, model)
        with closing(sqlite3.connect(base / "start" / "chronicle.sqlite3")) as db:
            flushes = db.execute(
                "SELECT eid FROM events WHERE kind='flush' ORDER BY seq"
            ).fetchall()
        rows = [probe(run, "flush", "committed", digest(flushes), len(flushes))]
        for key, field in (("delayed", "project"), ("opener", "hobby")):
            source = history["evidence"][field]["eid"]
            out = dialogue.trial(base, story, model, "full", key, reader, source)
            if not out["score"]["passed"] or out["visible"] != [source]:
                raise ValueError("Unverified recall")
            rows.append(probe(run, key, "source-verified", digest(out), out["calls"]))
    docs = doc_study.indexed(root / "documents")
    later = docs["later"]
    nested = docs["nested"]
    if later["pages"] != 2 or not nested["terminal_checked"] or nested["lookups"] != 4:
        raise ValueError("Missing retrieval evidence")
    rows.extend(
        [
            probe(
                run,
                "later",
                "cited-page-2",
                digest(later),
                later["route"]["generation_calls"],
            ),
            probe(
                run,
                "nested",
                "terminal-checked",
                digest(nested),
                nested["route"]["generation_calls"],
            ),
        ]
    )
    c.check_probes(run, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    parent = private_folder(args.output_dir)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix="capture-"))
    run = uuid4().hex
    plan = c.design()
    write(folder / "plan.json", dict(run=run, plan=plan, checksum=digest([run, plan])))
    start = monotonic()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        events = browser(Path(temp) / "app", run)
        print("Browser verified", len(events), int(monotonic() - start), flush=True)
        probes = research(Path(temp), run, plan["model"])
    if digest(c.design()) != digest(plan):
        raise ValueError("Source changed during rehearsal")
    data = dict(
        run=run,
        plan=digest([run, plan]),
        steps=events,
        research=probes,
        elapsed_ms=round(1000 * (monotonic() - start)),
    )
    write(folder / "events.json", dict(data=data, checksum=digest(data)))
    print("Ready for offline import", folder.name, flush=True)


if __name__ == "__main__":
    main()
