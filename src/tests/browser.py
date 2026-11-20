"""Optional local browser smoke. Requires a cached encoder and installed Chrome."""

from contextlib import contextmanager, closing, ExitStack
from pathlib import Path
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import httpx
from playwright.sync_api import sync_playwright

from app import launch_options
from src.core.config import HOST, Settings
from src.core.identity import initialize
from src.core.service import Endpoint, exclusive, published
from src.tests.test_backend import serve


@contextmanager
def server(cfg, backend_port, proof):
    args, options = launch_options(cfg)
    options["env"]["CHRONICLE_BACKEND_PORT"] = str(backend_port)
    options["env"]["CHRONICLE_BACKEND_PROOF"] = proof
    with tempfile.TemporaryFile() as logs:
        process = subprocess.Popen(
            args,
            **options,
            stdout=logs,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            with httpx.Client(
                base_url=f"http://{HOST}:{cfg.port}", trust_env=False, timeout=3
            ) as client:
                for _ in range(150):
                    if process.poll() is not None:
                        logs.seek(0)
                        raise RuntimeError(
                            "Local server exited: "
                            + logs.read().decode(errors="replace")[-750:]
                        )
                    try:
                        shell = client.get("/")
                        if shell.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.3)
                else:
                    raise TimeoutError("No local server")
                assert (
                    "https://" not in shell.text
                    and "connect-src" in shell.headers["Content-Security-Policy"]
                )
                assert client.get("/public/custom.css").status_code == 200
                try:
                    yield client
                except BaseException:
                    logs.seek(0)
                    errors = [
                        line
                        for line in logs.read().decode(errors="replace").splitlines()
                        if any(
                            s in line
                            for s in (
                                "Error:",
                                "Exception:",
                                "Traceback",
                                "src/ui/chat.py",
                                "src/ui/history.py",
                            )
                        )
                    ]
                    import re

                    print(
                        "Server error categories",
                        [
                            re.sub(r"[a-zA-Z0-9_.-]{20,}", "[redacted]", line)[:130]
                            for line in errors[-12:]
                        ],
                    )
                    raise
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)


def send(page, text, expected):
    box = page.locator("#chat-input")
    page.locator("#stop-button").wait_for(state="hidden")
    box.fill(text)
    page.locator("#chat-submit").click()
    try:
        page.wait_for_function(
            "s => document.body?.innerText.includes(s)", arg=expected, timeout=30000
        )
    except Exception:
        print(
            "Synthetic browser state",
            page.locator("body").inner_text()[-420:],
            flush=True,
        )
        raise
    print("Observed", expected, flush=True)
    page.locator("#stop-button").wait_for(state="hidden")


def check_routes(page, backend):
    from queue import Queue
    from src.tests.test_routing import CASES, scripted
    from src.agent.runtime import MemoryAgent

    completed = Queue()

    class Observed(MemoryAgent):
        async def achat(self, prompt, **kwargs):
            out = await super().achat(prompt, **kwargs)
            completed.put((prompt, out))
            return out

    backend.agent = lambda session: Observed(session, scripted)
    for prompt, expected, searches, calls in CASES:
        send(page, prompt, expected)
        received, out = completed.get(timeout=25)
        assert (
            received == prompt and out["status"] == "ok" and expected in out["answer"]
        )
        route = out["routing"]
        assert (
            route["retriever_calls"],
            route["chroma_queries"],
            route["generation_calls"],
        ) == (searches, searches, calls)
        if searches:
            page.get_by_text(f"Model calls · {calls}", exact=False).last.wait_for()
        print("Verified UI route", route["route"], searches, calls, flush=True)


def check(root):
    from src.tests.browser_layout import check_layout, check_print

    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cfg = Settings(root=root, port=port, online=False)
    origin = f"http://{HOST}:{port}"
    password = secrets.token_urlsafe(18)
    initialize(cfg, "operator", password)
    config = root / "ui/.chainlit/config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[UI]\nname = "Chronicle test"\n')
    original = config.read_bytes()
    with sync_playwright() as play:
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
            service_workers="block", viewport=dict(width=1280, height=800)
        )
        outside = []

        def route(r):
            if r.request.url.startswith(origin + "/"):
                r.continue_()
            else:
                outside.append(r.request.resource_type)
                r.abort()

        context.route("**/*", route)
        page = context.new_page()
        page.set_default_timeout(20000)
        errors = []
        failures = []
        page.on("pageerror", lambda error: errors.append(error.name))
        page.on(
            "response",
            lambda r: (
                failures.append(r.status)
                if r.status >= 400 and "/project/file/" in r.url
                else None
            ),
        )
        page.on("pageerror", lambda e: print("Page error", str(e)[:80], flush=True))
        page.on(
            "console",
            lambda msg: (
                print("Resource policy", msg.text[:120], flush=True)
                if "Content Security Policy" in msg.text
                else None
            ),
        )
        with (
            exclusive(cfg.root),
            serve(cfg) as (api, backend),
            published(
                cfg,
                Endpoint(
                    api.base_url.port, backend.backend.proof, backend.backend.operator
                ),
            ),
            server(cfg, api.base_url.port, backend.backend.proof) as client,
        ):
            grant = api.post(
                "sessions", json={"username": "operator", "password": password}
            ).json()["token"]
            api.headers["Authorization"] = "Bearer " + grant
            thread = api.post("threads", json={}).json()["id"]
            seed = api.post(
                f"threads/{thread}/turns",
                json={"operation": "seed", "prompt": "/calc 300+17"},
            )
            assert seed.json()["answer"] == "317"
            page.goto(origin, wait_until="domcontentloaded")
            page.locator('input[type="password"]').wait_for()
            page.locator("input").first.fill("operator")
            page.locator('input[type="password"]').fill(password)
            page.locator('input[type="password"]').press("Enter")
            page.locator("#chat-input").wait_for()
            page.locator("#chat-settings-open-modal").wait_for()
            check_layout(page)
            reply = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "src.engine",
                    "--thread",
                    thread,
                    "--ask",
                    "/calc 8*13",
                ],
                env=dict(
                    os.environ, CHRONICLE_HOME=str(cfg.root), CHRONICLE_ONLINE="0"
                ),
                timeout=30,
                capture_output=True,
                text=True,
            )
            assert reply.returncode == 0 and reply.stdout.strip() == "104"
            data = api.get(f"threads/{thread}/history").json()
            assert [turn["answer"] for turn in data["turns"]] == ["317", "104"]
            assert [
                step["output"]
                for step in data["steps"]
                if step["type"] == "assistant_message"
            ] == ["317", "104"]
            page.get_by_text(data["title"], exact=True).first.click()
            try:
                page.get_by_text("317", exact=True).last.wait_for()
                page.get_by_text("104", exact=True).last.wait_for()
            except Exception:
                print("Resume UI", page.locator("body").inner_text()[:320], flush=True)
                raise
            assert grant not in page.content() and password not in page.content()
            assert (
                backend.backend.proof not in page.content()
                and backend.backend.operator not in page.content()
            )
            print("Authenticated API and CLI turns resumed in Chainlit", flush=True)
            from src.agent.runtime import MemoryAgent

            from src.agent import control
            from queue import Queue

            calls = Queue()

            def slow(messages):
                release = threading.Event()
                calls.put((control.CURRENT.get().id, release))
                release.wait(15)
                return "late controlled reply"

            def cancelled(work):
                for _ in range(100):
                    with backend.backend.store.transaction(read_only=True) as db:
                        status = db.execute(
                            "SELECT status FROM api_operations WHERE thread=? AND work=?",
                            (thread, work),
                        ).fetchone()[0]
                    if status != "running":
                        break
                    time.sleep(0.05)
                assert status == "cancelled", status

            def check_stopped():
                data = api.get(f"threads/{thread}/history").raise_for_status().json()
                with backend.backend.store.transaction(read_only=True) as db:
                    outcomes = [
                        row[0]
                        for row in db.execute(
                            "SELECT status FROM api_operations WHERE thread=? ORDER BY rowid",
                            (thread,),
                        )
                    ]
                assert len(data["turns"]) == 2 and calls.empty(), (
                    outcomes,
                    calls.qsize(),
                )
                assert not page.get_by_text("late controlled reply").count(), outcomes

            backend.backend.agent = lambda session: MemoryAgent(session, slow)
            box = page.locator("#chat-input")
            box.fill("Controlled stop")
            box.press("Enter")
            work, release = calls.get(timeout=10)
            try:
                page.locator("#stop-button").click()
                page.get_by_text("Task manually stopped.", exact=True).last.wait_for()
                cancelled(work)
            finally:
                release.set()
            check_stopped()
            print("Controlled stop did not commit", flush=True)
            page.locator("#stop-button").wait_for(state="hidden")
            page.locator("#chat-input").fill("Controlled disconnect")
            page.locator("#chat-input").press("Enter")
            work, release = calls.get(timeout=10)
            try:
                page.goto("about:blank")
                cancelled(work)
            finally:
                release.set()
            check_stopped()
            page.goto(origin + "/thread/" + thread, wait_until="domcontentloaded")
            page.get_by_text("317", exact=True).last.wait_for()
            page.locator("#chat-settings-open-modal").wait_for()
            check_stopped()
            backend.backend.agent = lambda session: MemoryAgent(
                session, lambda messages: "Retry succeeded"
            )
            send(page, "Controlled disconnect", "Retry succeeded")
            with page.expect_response(
                lambda r: r.request.method == "POST" and "/project/file" in r.url
            ) as uploaded:
                page.locator('input[type="file"]').first.set_input_files(
                    {"name": "blank.txt", "mimeType": "text/plain", "buffer": b"  "}
                )
            assert uploaded.value.ok
            page.get_by_text("blank.txt", exact=True).last.wait_for()
            send(page, "/status", "blank. Provide a text-bearing file.")
            assert not api.get(f"threads/{thread}/documents").json()["documents"]
            assert page.evaluate(
                "getComputedStyle(document.documentElement).getPropertyValue('--chronicle-accent')"
            ).strip()
            page.locator("#chat-settings-open-modal").wait_for()
            with page.expect_response(
                lambda r: r.request.method == "POST" and "/project/file" in r.url
            ) as uploaded:
                page.locator('input[type="file"]').first.set_input_files(
                    {
                        "name": "harbor.txt",
                        "mimeType": "text/plain",
                        "buffer": b"Harbor has eight boats.",
                    }
                )
            assert uploaded.value.ok
            page.get_by_text("harbor.txt", exact=True).last.wait_for()
            send(page, "/status", "0 index updates pending")
            page.wait_for_function("document.body.innerText.includes('1 passage')")
            before = api.get(f"threads/{thread}/documents").json()["documents"][0]
            with page.expect_response(
                lambda r: r.request.method == "POST" and "/project/file" in r.url
            ) as uploaded:
                page.locator('input[type="file"]').first.set_input_files(
                    {
                        "name": "revised.txt",
                        "mimeType": "text/plain",
                        "buffer": b"Harbor has nine boats.",
                    }
                )
            assert uploaded.value.ok
            page.get_by_text("revised.txt", exact=True).last.wait_for()
            send(page, "/replace harbor.txt", "/replace harbor.txt")
            for _ in range(100):
                current = api.get(f"threads/{thread}/documents").json()["documents"][0]
                if current["version"] != before["version"]:
                    break
                page.wait_for_timeout(100)
            assert (
                current["source_id"] == before["source_id"]
                and current["version"] != before["version"]
            )
            assert not any(
                path.is_file() for path in (cfg.ui_root / ".files").rglob("*")
            )
            check_routes(page, backend.backend)
            page.locator(".message-content a.element-link").last.click()
            page.locator("code.language-text").filter(
                has_text="Harbor has nine boats."
            ).last.wait_for()
            page.get_by_role("button", name="Back", exact=True).last.click()
            send(page, "/calc 23*31", "713")
            check_print(page)
            send(page, "/pdf offline test", "Report prepared.")
            page.get_by_text("report.pdf", exact=True).last.wait_for()
            resume = page.url
            page.goto("about:blank")
        # A recently closed Windows listener may still own its port in TIME_WAIT.
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            next_port = sock.getsockname()[1]
        cfg = Settings(root=root, port=next_port, online=False)
        old_origin = origin
        origin = f"http://{HOST}:{next_port}"
        resume = resume.replace(old_origin, origin, 1)
        with ExitStack() as api_service:
            api, backend = api_service.enter_context(serve(cfg))
            with server(cfg, api.base_url.port, backend.backend.proof) as client:
                resume_check(page, origin, resume, password, root, client, api_service)
            assert config.read_bytes() == original
            assert not outside, outside
            assert not errors and not failures, (errors, failures)
            print(
                "Offline UI login, API thread, stop, upload, PDF, restart, resume, download, revoke, logout and outage passed. External requests: 0."
            )
            browser.close()


def resume_check(page, origin, resume, password, root, client, api_service):
    page.goto(origin, wait_until="domcontentloaded")
    page.locator('input[type="password"]').wait_for()
    page.locator("input").first.fill("operator")
    page.locator('input[type="password"]').fill(password)
    page.locator('input[type="password"]').press("Enter")
    page.locator("#chat-input").wait_for()
    page.locator("#chat-settings-open-modal").wait_for()
    page.goto(resume, wait_until="domcontentloaded")
    page.get_by_text("report.pdf", exact=True).last.wait_for()
    with closing(sqlite3.connect(root / "chronicle.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM turns").fetchone()[0] >= 2
        paths = [
            f"/chronicle/download/{t}/{e}"
            for t, e in db.execute(
                "SELECT thread,id FROM elements UNION SELECT thread,id FROM artifacts"
            )
        ]
    assert paths and all(client.get(p).status_code == 401 for p in paths)
    assert any(page.request.get(origin + p).body().startswith(b"%PDF") for p in paths)
    notes = [
        p
        for p in paths
        if page.request.get(origin + p).body()
        in (b"Harbor has eight boats.", b"Harbor has nine boats.")
    ]
    assert (
        len(notes) == 1
        and page.request.get(origin + notes[0]).body() == b"Harbor has nine boats."
    ), "Only the replacement can still be downloaded"
    send(page, "/remove CONFIRM harbor.txt", "Source removed from search")
    assert all(page.request.get(origin + p).status == 200 for p in notes)
    send(page, "/purge CONFIRM harbor.txt", "Purged the tracked source")
    assert all(page.request.get(origin + p).status == 404 for p in notes)
    with closing(sqlite3.connect(root / "chronicle.sqlite3")) as db:
        assert not db.execute("SELECT 1 FROM documents").fetchone()
        assert not db.execute(
            "SELECT 1 FROM managed_files WHERE state='pending'"
        ).fetchone()
    assert page.request.post(origin + "/logout").ok
    assert all(page.request.get(origin + p).status == 401 for p in paths)
    page.goto(origin, wait_until="domcontentloaded")
    page.locator('input[type="password"]').wait_for()
    page.locator("input").first.fill("operator")
    page.locator('input[type="password"]').fill(password)
    page.locator('input[type="password"]').press("Enter")
    page.locator("#chat-input").wait_for()
    page.locator("#chat-settings-open-modal").wait_for()
    page.goto(resume, wait_until="domcontentloaded")
    page.locator("#chat-settings-open-modal").wait_for()
    # Chainlit can try to resume the active thread while deletion is underway.
    # Check that both the transcript and its storage actually disappear.
    from src.tests.browser_layout import delete_active

    delete_active(page)
    # A bookmark (or a late reconnect) can still point at the deleted thread.
    page.goto(resume, wait_until="domcontentloaded")
    page.wait_for_url(origin + "/")
    page.locator("#chronicle-intro").wait_for()
    page.locator("#chat-settings-open-modal").click()
    assert page.locator("#memory").get_attribute("aria-checked") == "true"
    page.keyboard.press("Escape")
    assert not page.locator(".message-content").count()
    print("Deleted thread link opened a new chat with fresh settings", flush=True)
    with closing(sqlite3.connect(root / "chronicle.sqlite3")) as db:
        assert not db.execute(
            "SELECT 1 FROM threads WHERE id=?", (resume.rsplit("/", 1)[-1],)
        ).fetchone()
    send(page, "/archives", "No archival notes in this conversation.")
    send(page, "/calc 73*7", "511")
    page.wait_for_url(origin + "/thread/*")
    assert page.url != resume
    with closing(sqlite3.connect(root / "chronicle.sqlite3")) as db:
        assert db.execute(
            "SELECT thread FROM turns WHERE question='/calc 73*7'"
        ).fetchall() == [(page.url.rsplit("/", 1)[-1],)]
    api_service.close()
    send(page, "/calc 13*99", "Chronicle backend unavailable")
    with closing(sqlite3.connect(root / "chronicle.sqlite3")) as db:
        assert not db.execute(
            "SELECT 1 FROM turns WHERE question='/calc 13*99'"
        ).fetchone()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
