"""Chainlit transport only. All application state and decisions live behind Django."""

import asyncio
from contextvars import ContextVar
from hashlib import sha256
from http.cookies import SimpleCookie
import os
from pathlib import Path
from uuid import uuid4
import chainlit as cl
from chainlit.auth import get_token_from_cookies
from chainlit.auth.cookie import clear_auth_cookie
from chainlit.server import app, UserParam
from fastapi import HTTPException, Response
from starlette.requests import HTTPConnection
from src.ui.client import Client, ClientError, part
from src.core.config import Settings
from src.ui.history import History, source_panels

cfg = Settings()
desktop = os.getenv("CHRONICLE_DESKTOP") == "1"
bindings = {}
connection = ContextVar("chronicle_connection", default=None)
pending = {}


def cookie_key(value):
    return sha256(value.encode()).digest() if value else None


def current() -> Client:
    state = connection.get()
    client = state.get("client") if state else None
    if not client:
        try:
            client = bindings.get(cookie_key(cl.context.session.token))
        except Exception:
            client = None
    if not client or not client.valid:
        raise ClientError(401, "unauthorized")
    return client


class SessionBinding:
    """Bind the signed UI cookie to a server-only client for HTTP and sockets."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        request = HTTPConnection(scope)
        key = cookie_key(get_token_from_cookies(request.cookies))
        for stale, client in list(bindings.items()):
            if not client.valid:
                client.token = ""
                bindings.pop(stale, None)
        state = {"client": bindings.get(key)}
        # Sign-out can race requests already loading the chat. Reject those
        # before Chainlit tries to load a user for a revoked browser cookie.
        if desktop and not state["client"]:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            if key and scope["path"].startswith(("/user", "/project/", "/ws/")):
                return await Response(status_code=401)(scope, receive, send)
        context = connection.set(state)

        async def capture(message):
            if (
                message["type"] == "http.response.start"
                and scope["path"] == "/login"
                and message["status"] == 200
            ):
                cookies = SimpleCookie()
                for name, raw in message["headers"]:
                    if name.lower() == b"set-cookie":
                        cookies.load(raw.decode("latin1"))
                fresh = cookie_key(
                    get_token_from_cookies(
                        {name: c.value for name, c in cookies.items()}
                    )
                )
                if fresh and state.get("client"):
                    bindings[fresh] = state["client"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            connection.reset(context)


app.add_middleware(SessionBinding)
history = History(current)


@app.middleware("http")
async def local_resources(request, call_next):
    origin = request.headers.get("origin")
    if (
        request.method not in ("GET", "HEAD", "OPTIONS")
        and origin
        and origin
        not in {f"http://127.0.0.1:{cfg.port}", f"http://localhost:{cfg.port}"}
    ):
        return Response(status_code=403)
    if request.url.path.startswith("/project/file/"):
        # Only Django-issued file handles remain downloadable after submit.
        return Response(status_code=404)
    token = get_token_from_cookies(request.cookies)
    client = bindings.get(cookie_key(token))
    stale = token and (not client or not client.valid)
    if (
        desktop
        and request.method == "GET"
        and (
            request.url.path == "/chronicle/open"
            or (request.url.path in {"/", "/login"} and (not client or stale))
        )
    ):
        response = Response(
            """<!doctype html><html lang="en"><head><meta charset="utf-8">
            <title>Chronicle</title><meta name="color-scheme" content="light dark">
            <style>body{display:grid;place-content:center;min-height:90vh;margin:0;
            font:16px system-ui;text-align:center}h1{margin:0}</style>
            </head><body><h1>Chronicle</h1><p id="status" role="status">
            Run app.py to open your private workspace.</p>
            <script src="/public/desktop.js"></script></body></html>""",
            media_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": (
                    "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
                ),
            },
        )
        if stale:
            clear_auth_cookie(request, response)
        return response
    if (
        token
        and request.url.path not in {"/login", "/logout"}
        and (
            request.url.path.startswith(
                ("/user", "/project/file", "/project/thread", "/chronicle/")
            )
        )
    ):
        if stale:
            response = Response(status_code=401)
            clear_auth_cookie(request, response)
            return response
        try:
            await client.request("GET", "sessions/current")
            if not client.valid or bindings.get(cookie_key(token)) is not client:
                return Response(status_code=401)
        except ClientError as exc:
            # Keep the already signed-in shell visible during an outage
            # so that the chat callback can explain the failure.
            if request.url.path != "/user" or exc.status != 503:
                response = Response(status_code=exc.status)
                if exc.status == 401:
                    clear_auth_cookie(request, response)
                return response
    try:
        response = await call_next(request)
    except ClientError as exc:
        return Response(str(exc), status_code=exc.status)
    if response.headers.get("content-type", "").startswith("text/html"):
        if stale:
            clear_auth_cookie(request, response)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'self'; object-src 'none'; "
            "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; worker-src 'self' blob:; "
            f"connect-src 'self' ws://127.0.0.1:{cfg.port} ws://localhost:{cfg.port}; "
            "form-action 'self'; frame-ancestors 'self'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
    return response


@cl.data_layer
def data_layer():
    return history


@cl.password_auth_callback
async def login(username: str, password: str):
    try:
        if desktop:
            if username != "@desktop":
                return None
            client = await Client.local().login_desktop(password)
        else:
            client = await Client.local().login(username, password)
    except ClientError as exc:
        if exc.status == 401:
            return None
        raise HTTPException(exc.status, str(exc)) from None
    connection.get()["client"] = client
    # Independent entropy keeps two simultaneous UI sign-ins distinct.
    return cl.User(identifier=client.owner, metadata={"login_nonce": uuid4().hex})


@cl.on_logout
async def logout(request, response):
    client = bindings.pop(cookie_key(get_token_from_cookies(request.cookies)), None)
    if client:
        try:
            await client.logout()
        except ClientError:
            pass
    return {"success": True}


@app.get("/chronicle/download/{thread}/{element}")
async def download(thread: str, element: str, current_user: UserParam):
    try:
        client = current()
        if not current_user or client.owner != current_user.identifier:
            raise HTTPException(403)
        data = await client.file(thread, element)
        return Response(
            data.content,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": data.headers["content-disposition"],
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
    except ClientError as exc:
        raise HTTPException(exc.status, str(exc)) from None


app.router.routes.insert(0, app.router.routes.pop())


@app.get("/chronicle/passage/{thread}/{version}/{position}")
async def passage(thread: str, version: str, position: int, current_user: UserParam):
    try:
        client = current()
        if not current_user or current_user.identifier != client.owner:
            raise HTTPException(403)
        data = await client.request(
            "GET", f"threads/{part(thread)}/passages/{part(version)}/{position}"
        )
        content = f"{data['source']} · page {data['page']} · version {data['version'][:12]}\n\n{data['text']}"
    except ClientError as error:
        if error.status not in (403, 404):
            raise HTTPException(error.status, str(error)) from None
        content = "This source is unavailable. Check retrieval settings and the current document version."
    return Response(
        content,
        media_type="text/plain",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


app.router.routes.insert(0, app.router.routes.pop())


def bind_attachments(session):
    """Chainlit 2.12 emits a temporary PDF preview before on_message.

    Keep that local file handle off the wire. After Django accepts the upload,
    files() emits its authenticated attachment instead. Scope to this socket.
    """
    emit = session.emit
    if getattr(emit, "chronicle_files", False):
        return

    async def approved(event, data):
        if event == "element" and data.get("chainlitKey") and not data.get("url"):
            return
        return await emit(event, data)

    approved.chronicle_files = True
    session.emit = approved


async def controls(client, thread):
    from chainlit.input_widget import Select, Switch

    bind_attachments(cl.context.session)
    data = await client.settings(thread)
    await cl.ChatSettings(
        [
            Select(
                id="mode",
                label="Assistant mode",
                values=data["modes"],
                initial_value=data["mode"],
            ),
            Switch(
                id="memory",
                label="Use and save profile facts",
                initial=bool(data["memory"]),
            ),
            Switch(
                id="model_edits",
                label="Allow model edits from my messages this session",
                initial="working" in data["consents"],
            ),
            Switch(
                id="archive_edits",
                label="Allow model archival notes this session",
                initial="archive" in data["consents"],
            ),
            Switch(
                id="retrieval",
                label="Search this conversation's documents",
                initial=bool(data["retrieval"]),
            ),
        ]
    ).send()


@cl.on_chat_start
async def welcome():
    try:
        client = current()
        session = cl.context.session
        if session.thread_id_to_resume:
            # Chainlit enters on_chat_start after a missing resume, but leaves
            # the old ID on the socket. A deleted ID must never be reused.
            session.thread_id_to_resume = None
            session.thread_id = str(uuid4())
        thread = session.thread_id
        await client.ensure(thread)
        await controls(client, thread)
        if cfg.online:
            await cl.Message(
                content="Online search enabled. /search sends your exact query to DuckDuckGo."
            ).send()
    except ClientError as error:
        await cl.Message(content=str(error)).send()


@cl.on_chat_resume
async def resume(thread):
    client = current()
    if thread["userIdentifier"] != client.owner:
        raise ClientError(403, "denied")
    try:
        await controls(client, thread["id"])
    except ClientError as error:
        # The sidebar can finish deleting a conversation after Chainlit read
        # its transcript but before the settings request. Never republish it.
        thread["steps"] = []
        thread["elements"] = []
        if error.status == 404:
            await cl.send_window_message(
                {"type": "chronicle-thread-gone", "id": thread["id"]}
            )
        else:
            await cl.Message(content=str(error)).send()


@cl.on_settings_update
async def settings_changed(settings):
    try:
        client = current()
        thread = part(cl.context.session.thread_id)
        keep = ("mode", "memory", "retrieval")
        await client.settings(thread, {k: settings[k] for k in keep})
        allow = [
            name
            for key, name in (("model_edits", "working"), ("archive_edits", "archive"))
            if settings.get(key) is True and settings["memory"]
        ]
        await client.request(
            "POST", f"threads/{thread}/consents", json={"allow": allow}
        )
        await controls(client, thread)
        await cl.Message(content=f"Settings saved · {settings['mode']}").send()
    except ClientError as exc:
        await cl.Message(content=str(exc)).send()


def consume(file, folder):
    # Read only a temporary file assigned to this Chainlit socket.
    path = Path(file.path)
    root = (cfg.ui_root / ".files").resolve()
    if (
        not folder.resolve().is_relative_to(root)
        or path.is_symlink()
        or path.resolve().parent != folder.resolve()
        or not path.is_file()
    ):
        raise ClientError(403, "denied")
    with path.open("rb") as stream:
        raw = stream.read(cfg.max_bytes + 1)
    path.unlink(missing_ok=True)
    if len(raw) > cfg.max_bytes:
        raise ClientError(413, "size")
    return raw


def file_label(name):
    # The progress report is Markdown. Keep user-supplied names literal.
    literal = " ".join(name.splitlines()).replace("`", "ˋ")
    return f"`{literal}`"


async def files(client, message, thread):
    replace = (
        message.content[9:].strip() if message.content.startswith("/replace ") else None
    )
    if len(message.elements) > cfg.max_files or replace and len(message.elements) != 1:
        raise ClientError(400, "invalid")
    reports = []
    versions = []
    progress = await cl.Message(content="Indexing attachments…").send()
    for item in message.elements:
        try:
            raw = await asyncio.to_thread(consume, item, cl.context.session.files_dir)
            report = await client.upload(
                thread, item.name, raw, replace, step=message.id
            )
            attachment = part(report["attachment"])
            uploaded = cl.File(
                id=attachment,
                name=item.name,
                display="inline",
                url=f"/chronicle/download/{part(thread)}/{attachment}",
            )
            await uploaded.send(for_id=message.id, persist=False)
            versions.append(report["version"])
            count = report["chunks"]
            source = report["source"]
            label = file_label(item.name)
            if source != item.name:
                label += f" → {file_label(source)}"
            reports.append(
                f"{label} — {report['status']} ({count} passage{'s' if count != 1 else ''}). "
                f"{report['next_action']}"
            )
        except ClientError as error:
            reports.append(f"{file_label(item.name)} — {error.code}. {error}")
        except OSError:
            reports.append(
                f"{file_label(item.name)} — read_failed. Attach the file again."
            )
    progress.content = "  \n".join(reports)
    await progress.update()
    return [] if replace else list(dict.fromkeys(versions))


@cl.on_message
async def receive(message: cl.Message):
    session = cl.context.session
    mid = message.id
    if mid in pending.get(session.id, set()):
        return
    pending.setdefault(session.id, set()).add(mid)
    try:
        client = current()
        thread = part(session.thread_id)
        text = message.content.strip()
        versions = []
        summary = False
        async with asyncio.timeout(150):
            if text == "/archives" and not message.elements:
                response = await client.request("GET", f"threads/{thread}/archives")
                notes = response["notes"]
                content = "No archival notes in this conversation."
                if notes:
                    content = "**Archival notes**\n\n" + "\n\n".join(
                        "    "
                        + n["id"]
                        + "\n"
                        + "\n".join("    " + line for line in n["body"].splitlines())
                        for n in notes
                    )
                await cl.Message(content=content).send()
                return
            if message.elements:
                versions = await files(client, message, thread)
                if not versions:
                    return
                summary = not text
                if summary:
                    text = "Summarize these attached documents individually."
                if text == "/status":
                    versions = []
            out = await client.turn(thread, mid, text, versions, summary)
            if text.startswith(("/mode ", "/teach ")):
                await controls(client, thread)
            if mid not in pending.get(session.id, set()):
                return
            if out["status"] != "ok":
                await cl.Message(
                    content=out.get("message") or "Request unavailable."
                ).send()
                return
            elements = []
            if item := out.get("pdf"):
                element = cl.File(
                    id=item["id"],
                    name=item["name"],
                    mime="application/pdf",
                    url=f"/chronicle/download/{thread}/{part(item['id'])}",
                    display="inline",
                )
                element.persisted = True
                elements.append(element)
            answer = out["answer"]
            if out.get("profile_field"):
                # Render stored text literally, including Markdown and link syntax.
                answer = "\n".join("    " + line for line in answer.splitlines())
            elif text == "/memory":
                answer = "**Workspace profile**\n\n" + "\n".join(
                    "    " + line for line in answer.splitlines()
                )
            if out.get("archive_id"):
                answer += "\n\nArchived note · " + out["archive_id"]
            hits = out.get("evidence", [])
            if out.get("previews"):
                answer += "\n\n**Inspect cited passages**"
                for panel in source_panels(thread, out["previews"]):
                    element = cl.Text(**panel)
                    element.persisted = True
                    elements.append(element)
                    answer += "  \n" + panel["name"]
            elif hits and out.get("support") != "passages":
                answer += "\n\n**Retrieved sources**  \n" + "  \n".join(
                    f"{row['source']} · page {row['page']} · passage {row['position'] + 1}"
                    for row in hits
                )
            names = [a["tool"] for a in out.get("actions", []) if a["completed"]]
            if names:
                labels = {
                    "evaluate_math_expression": "Calculator",
                    "search_knowledge_base": "Document search",
                    "update_core_memory": "Profile",
                    "recall_search": "Chat history",
                }
                answer += "\n\nTools · " + ", ".join(
                    labels.get(n, n.replace("_", " ")) for n in names
                )
            route = out.get("routing", {})
            if route.get("retriever_calls"):
                answer += f"\n\nLocal searches · {route['retriever_calls']}  \nModel calls · {route['generation_calls']}"
            await cl.Message(
                id=out.get("reply_id"), content=answer, elements=elements
            ).send()
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        await cl.Message(content="Request timed out.").send()
    except ClientError as error:
        await cl.Message(content=str(error)).send()
    except Exception:
        await cl.Message(
            content="Could not complete this request. Check local services."
        ).send()
    finally:
        active = pending.get(session.id, set())
        active.discard(mid)
        if not active:
            pending.pop(session.id, None)


@cl.on_chat_end
async def stop_work():
    requests = pending.pop(cl.context.session.id, set())
    if requests:
        try:
            client = current()
            await asyncio.gather(
                *(client.cancel(mid) for mid in requests), return_exceptions=True
            )
        except ClientError:
            pass


@cl.on_stop
async def stop_requested():
    # Chainlit supplies the single visible stop message.
    await stop_work()


@cl.set_starters
async def starters():
    return [
        cl.Starter(
            label="Learn a concept",
            message="Why does Saturn have rings? Explain it in two sentences.",
            icon="/public/teacher.svg",
        ),
        cl.Starter(
            label="Inspect memory", message="/status", icon="/public/search.svg"
        ),
        cl.Starter(
            label="Explore this library",
            message="From my files, what are the main requirements?",
            icon="/public/document.svg",
        ),
        cl.Starter(
            label="Review Python",
            message="Review this function and explain its edge cases: def first(items): return items[0]",
            icon="/public/code.svg",
        ),
    ]
