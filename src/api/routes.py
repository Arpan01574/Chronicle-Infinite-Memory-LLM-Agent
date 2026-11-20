"""Versioned local HTTP endpoints. Every route is private unless marked public."""

import asyncio
from functools import wraps
import json
import re
import sqlite3
import time
from uuid import uuid4

from django.http import JsonResponse
from django.urls import path

from src.agent import control
from src.storage import operations
from src.core import policy
from src.api.backend import Refused
from src.core.session import Session
from src.storage.store import Store
from src.agent.tools import unique


def respond(data, status=200):
    response = JsonResponse(data, status=status)
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


def error(request, exception=None):
    return respond({"status": "missing"}, 404)


handler404 = error


def validate(payload, required=(), optional=()):
    if not isinstance(payload, dict) or not set(required) <= payload.keys() <= set(
        required
    ) | set(optional):
        raise Refused(400, "invalid")


def parse(request):
    if "upload" in request.scope:
        return {}
    if request.method in {"GET", "DELETE"}:
        if request.body:
            raise Refused(400, "invalid")
        return {}
    if request.content_type != "application/json":
        raise Refused(415, "content_type")

    def invalid(_):
        raise ValueError

    try:
        data = json.loads(
            request.body.decode("utf-8"),
            object_pairs_hook=unique,
            parse_constant=invalid,
        )
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise Refused(400, "invalid") from None
    if not isinstance(data, dict):
        raise Refused(400, "invalid")
    return data


def route(*methods, public=False, revoke=False, manages_work=False):
    def wrap(view):
        @wraps(view)
        async def handle(request, **keys):
            backend = request.scope["chronicle"]
            policy.action(view.__name__)
            try:
                if request.method not in methods:
                    reply = respond({"status": "method"}, 405)
                    reply["Allow"] = ", ".join(methods)
                    return reply
                grant = None if public else backend.authenticate(request)
                data = parse(request)
                if grant is None or revoke or manages_work:
                    response = await view(request, backend, grant, data, **keys)
                else:
                    # Bind threadpool transactions to the session through commit.
                    work = control.Work.new(
                        grant.revoked,
                        grant.expires - time.monotonic(),
                        gate=backend.gate,
                    )
                    with control.active(work):
                        work.check()
                        response = await view(request, backend, grant, data, **keys)
                if grant is not None and not revoke:
                    if backend.authenticate(request) is not grant:
                        raise Refused(401, "unauthorized")
                return response
            except policy.Throttled:
                return respond({"status": "throttled"}, 429)
            except (TimeoutError, InterruptedError):
                return respond({"status": "expired"}, 409)
            except Refused as exc:
                return respond({"status": exc.code}, exc.status)
            except operations.Expired:
                return respond({"status": "expired"}, 409)
            except PermissionError:
                return respond({"status": "denied"}, 403)
            except (ValueError, TypeError):
                return respond({"status": "invalid"}, 400)
            except (OSError, sqlite3.Error):
                return respond({"status": "storage"}, 503)
            except Exception:
                return respond({"status": "unavailable"}, 503)

        return handle

    return wrap


@route("GET", public=True)
async def ready(request, backend, grant, data):
    nonce = request.headers.get("X-Chronicle-Challenge")
    if nonce is not None:
        import hmac

        if not re.fullmatch("[a-f0-9]{64}", nonce):
            raise Refused(400, "invalid")
        return respond(
            {
                "status": "ready",
                "proof": hmac.digest(
                    backend.proof.encode(), nonce.encode(), "sha256"
                ).hex(),
            }
        )
    return respond({"status": "ready"})


@route("GET")
async def diagnostics(request, backend, grant, data):
    from src.core import health

    def inspect():
        result = {}
        for name, check in health.checks(backend.cfg).items():
            try:
                check()
                result[name] = "ready"
            except Exception:
                result[name] = "unavailable"
        return result

    return respond({"checks": await asyncio.to_thread(inspect)})


@route("POST", public=True)
async def sessions(request, backend, grant, data):
    backend.gate.charge("login")
    if set(data) == {"desktop"}:
        return respond(backend.redeem_desktop(data["desktop"]), 201)
    if set(data) == {"operator"}:
        import secrets

        if not isinstance(data["operator"], str) or not secrets.compare_digest(
            data["operator"].encode(), backend.operator.encode()
        ):
            raise Refused(401, "unauthorized")
        return respond(backend.issue(operator=True), 201)
    validate(data, ("username", "password"))
    if not all(
        isinstance(v, str) and 1 <= len(v.encode()) <= 72 for v in data.values()
    ):
        raise Refused(401, "unauthorized")
    return respond(await backend.login(**data), 201)


@route("GET", "DELETE", revoke=True)
async def logout(request, backend, grant, data):
    if request.method == "GET":
        return respond({"owner": grant.owner, "online": backend.cfg.online})
    backend.authenticate(request, logout=True)
    return respond({"status": "revoked"})


def bound_session(backend, grant, thread):
    session = Session(backend.cfg, grant.owner, thread)
    with backend.store.transaction(read_only=True) as db:
        if not db.execute(
            "SELECT 1 FROM threads WHERE owner=? AND id=?", (grant.owner, thread)
        ).fetchone():
            raise Refused(404, "missing")
    return session


@route("GET", "POST")
async def threads(request, backend, grant, data):
    validate(data, optional=("id",))

    def query():
        with backend.store.transaction(read_only=request.method == "GET") as db:
            if request.method == "POST":
                thread = data.get("id", uuid4().hex)
                if not isinstance(thread, str):
                    raise Refused(400, "invalid")
                session = Session(backend.cfg, grant.owner, thread)
                Store.ensure_session(db, session)
                return dict(id=thread, revision=operations.revision(db, session))
            rows = db.execute(
                "SELECT id,title,created FROM threads WHERE owner=? ORDER BY created DESC,id",
                (grant.owner,),
            )
            return dict(threads=[dict(row) for row in rows])

    return respond(
        await asyncio.to_thread(query), 201 if request.method == "POST" else 200
    )


@route("GET")
async def history(request, backend, grant, data, thread):
    def query():
        session = bound_session(backend, grant, thread)
        with backend.store.transaction(read_only=True) as db:
            from src.storage import display

            info = db.execute(
                "SELECT title,created FROM threads WHERE id=? AND owner=?",
                (thread, grant.owner),
            ).fetchone()
            if not info:
                raise Refused(404, "missing")

            rows = db.execute(
                "SELECT mid,question,answer FROM turns WHERE thread=? ORDER BY rowid",
                (thread,),
            )
            return dict(
                turns=[dict(row) for row in rows],
                revision=operations.revision(db, session),
                **display.snapshot(db, thread),
                title=info["title"],
                created=info["created"],
            )

    return respond(await asyncio.to_thread(query))


STATUS = {
    "throttled": 429,
    "running": 202,
    "ok": 200,
    "yielded": 200,
    "invalid": 400,
    "denied": 403,
    "expired": 409,
    "cancelled": 409,
    "uncertain": 409,
    "conflict": 409,
    "size": 413,
    "timeout": 504,
    "offline": 503,
    "storage": 503,
    "missing_model": 503,
    "provider": 502,
    "web_verification": 502,
    "web_unavailable": 502,
    "retrieval": 503,
    "index_pending": 503,
    "encoder_unavailable": 503,
    "disabled": 403,
}


def answer(out):
    # Keep raw search text and private evaluator traces on the server.
    out.pop("searches", None)
    if "pdf" in out:
        out["pdf"] = {k: v for k, v in out["pdf"].items() if k != "content"}
    return respond(out, STATUS.get(out["status"], 422))


@route("POST", manages_work=True)
async def turns(request, backend, grant, data, thread):
    from src.api import jobs

    validate(data, ("operation", "prompt"), ("versions", "summary", "revision"))
    mid = data["operation"]
    if not isinstance(mid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", mid):
        raise Refused(400, "invalid")
    if not isinstance(data["prompt"], str) or not data["prompt"].strip():
        raise Refused(400, "invalid")
    if len(grant.active) >= 8:
        raise Refused(429, "throttled")
    work = control.Work.new(timeout=grant.expires - time.monotonic(), gate=backend.gate)
    grant.active[work.id] = work

    def prepare():
        session = bound_session(backend, grant, thread)
        return backend.agent(session)

    async def run():
        agent = await asyncio.to_thread(control.submitted, work, prepare)
        backend.authenticate(request)
        old, revision, selected = await asyncio.to_thread(
            control.submitted, work, jobs.claim, agent.store, grant, work, data
        )
        if old is not None:
            return answer(old)
        try:
            async with backend.permissions:
                work.check()
                allowed = grant.consents.get(thread, set())
            agent.allow_memory_writes = "working" in allowed
            agent.allow_archive_writes = "archive" in allowed
            out = await agent.achat(
                data["prompt"],
                mid=mid,
                work=work,
                expected=revision,
                selected=selected,
                event="upload_complete" if selected.summary else "user",
            )
        except (InterruptedError, TimeoutError) as error:
            from src.agent.runtime import result

            out = result(
                "cancelled" if isinstance(error, InterruptedError) else "timeout",
                work_id=work.id,
            )
        except asyncio.CancelledError:
            work.stop.set()
            await asyncio.to_thread(jobs.finish, agent.store, grant, mid, "cancelled")
            raise
        except Exception:
            work.stop.set()
            await asyncio.to_thread(jobs.finish, agent.store, grant, mid, "failed")
            raise
        await asyncio.to_thread(jobs.finish, agent.store, grant, mid, out["status"])
        return answer(dict(out, operation=mid))

    task = asyncio.create_task(run())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A client disconnect signals stop. Let an in-flight commit settle
        # before recording its outcome, even when the socket is gone.
        work.stop.set()
        try:
            await task
        except Exception:
            pass
        raise
    finally:
        grant.active.pop(work.id, None)


@route("GET")
async def operation(request, backend, grant, data, key):
    from src.api import jobs

    return answer(await asyncio.to_thread(jobs.inspect, backend.store, grant, key))


@route("POST")
async def cancel(request, backend, grant, data, key):
    from src.api import jobs

    validate(data)
    out = await asyncio.to_thread(jobs.inspect, backend.store, grant, key)
    work = grant.active.get(out["work_id"])
    if work and out["status"] == "running":
        work.stop.set()
        return respond({"status": "stopping", "operation": key})
    return respond({"status": out["status"], "operation": key})


async def permission_change(backend, update):
    # A request can disconnect after SQLite commits. Keep its matching
    # in-memory grant update inside the same critical section in that case.
    async with backend.permissions:
        task = asyncio.create_task(update())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise


@route("GET", "PATCH")
async def settings_view(request, backend, grant, data, thread):
    from src.api import jobs
    from src.agent.runtime import MODES

    def execute():
        session = bound_session(backend, grant, thread)
        store = Store(session)
        with store.transaction() as db:
            changes = {}
            if request.method == "PATCH":
                validate(data, ("revision",), ("mode", "retrieval", "memory"))
                operations.require(db, session, jobs.expected(data))
                changes = {k: v for k, v in data.items() if k != "revision"}
                if not changes or any(
                    (v not in MODES if k == "mode" else type(v) is not bool)
                    for k, v in changes.items()
                ):
                    raise Refused(400, "invalid")
            values = store.settings(db=db, **changes)
            return dict(
                values,
                revision=operations.revision(db, session),
                modes=list(MODES),
            )

    async def update():
        values = await asyncio.to_thread(execute)
        if not values["memory"]:
            for current in backend.sessions.values():
                current.consents.pop(thread, None)
        values["consents"] = sorted(grant.consents.get(thread, set()))
        return respond(values)

    return await permission_change(backend, update)


@route("POST")
async def consent(request, backend, grant, data, thread):
    validate(data, ("allow",))
    values = data["allow"]
    if (
        not isinstance(values, list)
        or not all(x in ("working", "archive") for x in values)
        or len(values) != len(set(values))
    ):
        raise Refused(400, "invalid")

    def authorize():
        session = bound_session(backend, grant, thread)
        with backend.store.transaction() as db:
            if (
                values
                and not db.execute(
                    "SELECT memory FROM threads WHERE id=?", (thread,)
                ).fetchone()[0]
            ):
                raise Refused(403, "denied")
            db.execute(
                "UPDATE threads SET generation=generation+1 WHERE id=?",
                (session.thread,),
            )

    async def update():
        await asyncio.to_thread(authorize)
        backend.authenticate(request)
        grant.consents[thread] = set(values)
        return respond({"status": "ok"})

    return await permission_change(backend, update)


@route("GET", "POST", "PUT", "DELETE", manages_work=True)
async def documents(request, backend, grant, data, thread, source=None):
    from src.storage import retention

    if (
        source is None
        and request.method not in {"GET", "POST"}
        or source is not None
        and request.method not in {"PUT", "DELETE"}
    ):
        raise Refused(405, "method")
    match = request.headers.get("If-Match")
    if len(grant.active) >= 8:
        raise Refused(429, "throttled")
    if (
        request.method == "DELETE"
        and "X-Confirm-Purge" in request.headers
        and "X-Confirm-Remove" in request.headers
    ):
        raise Refused(400, "invalid")
    work = control.Work.new(timeout=grant.expires - time.monotonic())
    grant.active[work.id] = work

    def execute():
        session = bound_session(backend, grant, thread)
        library = backend.agent(session).library()
        store = library.store
        if request.method == "GET":
            with store.transaction(read_only=True) as db:
                rows = db.execute(
                    "SELECT name,source_id,version,passages FROM documents WHERE thread=? ORDER BY name",
                    (thread,),
                )
                from src.retrieval.vectors import current

                index = current(session)
                return respond(
                    {
                        "documents": [dict(row) for row in rows],
                        "index_pending": bool(
                            index and index.pending(thread, "document")
                        ),
                    }
                )
        name = None
        if source:
            with store.transaction() as db:
                row = db.execute(
                    "SELECT name,version FROM documents WHERE thread=? AND source_id=?",
                    (thread, source),
                ).fetchone()
                if not row:
                    raise Refused(404, "missing")
                if not match or row["version"] != match:
                    raise Refused(409, "conflict")
                name = row["name"]
                if request.method == "DELETE":
                    if request.headers.get("X-Confirm-Purge") == source:
                        retention.purge(store, db, name)
                        state = "purged"
                    elif request.headers.get("X-Confirm-Remove") == source:
                        store.clear(name, db=db)
                        state = "removed"
                    else:
                        raise Refused(403, "denied")
            if request.method == "DELETE":
                pending = retention.cleanup(store, thread)
                return respond(
                    {
                        "status": "cleanup_pending" if pending else state,
                        "pending": pending,
                        "removed": True,
                    },
                    202 if pending else 200,
                )
        if "upload" not in request.scope:
            raise Refused(415, "content_type")
        path, label = request.scope["upload"]
        step = request.headers.get("X-Upload-Step")
        if step is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", step):
            raise Refused(400, "invalid")
        report = library.add(
            path,
            label,
            replace=name,
            expected=match if source else None,
            stop=work.stop,
        )
        if step and report["status"] in ("indexed", "duplicate"):
            from src.storage import display

            with store.transaction() as db:
                report["attachment"] = display.original(
                    db, thread, step, report["version"]
                )
        status = {
            "indexed": 200 if source else 201,
            "duplicate": 200,
            "missing": 404,
            "conflict": 409,
            "oversize": 413,
            "cancelled": 409,
            "encoder_unavailable": 503,
            "index_failed": 503,
            "index_pending": 503,
        }.get(report["status"], 422)
        return respond(report, status)

    # Keep the staging file alive until the reader releases it on disconnect.
    task = asyncio.create_task(asyncio.to_thread(control.submitted, work, execute))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        work.stop.set()
        await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
        grant.active.pop(work.id, None)


@route("GET")
async def passage(request, backend, grant, data, thread, version, position):
    """Resolve only a current, authorized passage. Never serve stale previews."""

    def read():
        bound_session(backend, grant, thread)
        if not re.fullmatch(r"[0-9a-f]{32}", version) or position > 500:
            raise Refused(404, "missing")
        with backend.store.transaction(read_only=True) as db:
            row = db.execute(
                """SELECT d.name,json_extract(d.chunks,?),t.retrieval
                   FROM documents d JOIN threads t ON t.id=d.thread
                   WHERE d.thread=? AND d.version=? AND t.owner=?""",
                (f"$[{position}]", thread, version, grant.owner),
            ).fetchone()
            if not row or not row[1]:
                raise Refused(404, "missing")
            if not row[2]:
                raise Refused(403, "disabled")
            part = json.loads(row[1])
            return respond(
                dict(
                    source=row[0], version=version, page=part["page"], text=part["text"]
                )
            )

    return await asyncio.to_thread(read)


@route("POST", manages_work=True)
async def rebuild(request, backend, grant, data, thread):
    validate(data)
    if not grant.operator:
        raise Refused(403, "denied")
    work = control.Work.new(timeout=grant.expires - time.monotonic())
    grant.active[work.id] = work

    def execute():
        session = bound_session(backend, grant, thread)
        return backend.agent(session).library().rebuild(stop=work.stop)

    try:
        from src.retrieval.vectors import Pending

        try:
            count = await asyncio.to_thread(control.submitted, work, execute)
        except Pending:
            raise Refused(503, "index_pending") from None
        return respond({"rebuilt": count})
    finally:
        work.stop.set()
        grant.active.pop(work.id, None)


def committed_pdf(db, thread, artifact):
    return db.execute(
        """SELECT a.id,a.name,a.content FROM artifacts a JOIN receipts r ON
        r.mid=a.mid AND r.thread=a.thread WHERE a.thread=? AND a.id=? AND r.state='ok'""",
        (thread, artifact),
    ).fetchone()


@route("POST")
async def export_pdf(request, backend, grant, data, thread, artifact):
    from src.files.pdf import save_cli

    validate(data)
    if not grant.operator:
        raise Refused(403, "denied")

    def execute():
        session = bound_session(backend, grant, thread)
        with backend.store.transaction(read_only=True) as db:
            row = committed_pdf(db, thread, artifact)
            if not row:
                raise Refused(404, "missing")
        return save_cli(session, dict(row)).name

    return respond({"name": await asyncio.to_thread(execute)})


@route("GET", "DELETE")
async def download(request, backend, grant, data, thread, artifact):
    from django.http import HttpResponse
    from django.utils.http import content_disposition_header

    def read():
        bound_session(backend, grant, thread)
        if request.method == "DELETE":
            if request.headers.get("X-Confirm-Purge") != artifact:
                raise Refused(403, "denied")
            with backend.store.transaction() as db:
                for table in ("api_attachments", "elements", "artifacts"):
                    if db.execute(
                        f"DELETE FROM {table} WHERE thread=? AND id=?",
                        (thread, artifact),
                    ).rowcount:
                        return None, None
                raise Refused(404, "missing")
        with backend.store.transaction(read_only=True) as db:
            row = committed_pdf(db, thread, artifact)
            if row:
                return row["name"], row["content"]
            row = db.execute(
                """SELECT a.name,d.original FROM api_attachments a JOIN documents d
                ON d.thread=a.thread AND d.version=a.version JOIN receipts r ON r.thread=a.thread AND r.mid=a.mid
                WHERE a.thread=? AND a.id=? AND r.state='ok'""",
                (thread, artifact),
            ).fetchone()
            if row:
                return tuple(row)
            row = db.execute(
                "SELECT body,content FROM elements WHERE thread=? AND id=? AND coalesce(json_extract(body,'$.superseded'),0)=0",
                (thread, artifact),
            ).fetchone()
            if row:
                from hashlib import sha256

                if not db.execute(
                    "SELECT 1 FROM retired_sources WHERE thread=? AND version=?",
                    (thread, sha256(row[1]).hexdigest()),
                ).fetchone():
                    return json.loads(row[0])["name"], row[1]
            raise Refused(404, "missing")

    name, raw = await asyncio.to_thread(read)
    if name is None:
        return respond({"status": "deleted"})
    response = HttpResponse(raw, content_type="application/octet-stream")
    response["Content-Disposition"] = content_disposition_header(True, name)
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


@route("GET", "PATCH")
async def memory(request, backend, grant, data, thread):
    from src.api import jobs
    from src.memory import profile

    def execute():
        session = bound_session(backend, grant, thread)
        store = Store(session)
        with store.transaction() as db:
            if not store.settings(db=db)["memory"]:
                raise Refused(403, "denied")
            if request.method == "PATCH":
                validate(data, ("revision", "command"))
                operations.require(db, session, jobs.expected(data))
                command = data["command"]
                if not isinstance(command, str) or not command.startswith("/"):
                    raise Refused(400, "invalid")
                edit = profile.intention(command)
                if not edit or edit[2] in ("forget", "remove"):
                    raise Refused(400, "invalid")
                try:
                    store.change(*edit, db=db, author="user", source="explicit edit")
                except profile.Conflict:
                    raise Refused(409, "conflict") from None
                except profile.Full:
                    raise Refused(422, "capacity") from None
            return dict(
                profile.inspect(store, db=db), revision=operations.revision(db, session)
            )

    return respond(await asyncio.to_thread(execute))


@route("GET")
async def archives(request, backend, grant, data, thread):
    def execute():
        session = bound_session(backend, grant, thread)
        with backend.store.transaction(read_only=True) as db:
            if not db.execute(
                "SELECT memory FROM threads WHERE id=?", (thread,)
            ).fetchone()[0]:
                raise Refused(403, "denied")
            notes = db.execute(
                "SELECT id,version,body,author,created FROM archive_notes WHERE thread=? ORDER BY created,id",
                (thread,),
            )
            return dict(
                notes=[dict(row) for row in notes],
                revision=operations.revision(db, session),
            )

    return respond(await asyncio.to_thread(execute))


@route("POST")
async def revocations(request, backend, grant, data, thread):
    from src.api import jobs
    from src.memory import profile, recall

    validate(data, ("kind", "id", "revision", "confirm"))
    key = data["id"]
    if not isinstance(key, str) or not key or key != data["confirm"]:
        raise Refused(403, "denied")

    def execute():
        session = bound_session(backend, grant, thread)
        store = Store(session)
        with store.transaction() as db:
            operations.require(db, session, jobs.expected(data))
            if data["kind"] == "archive":
                if not recall.revoke(db, store, key):
                    raise Refused(404, "missing")
            elif data["kind"] == "memory" and key in profile.FIELDS:
                store.change(key, None, "forget", db=db)
            else:
                raise Refused(400, "invalid")
            result = dict(status="revoked", revision=operations.revision(db, session))
        if data["kind"] == "archive":
            from src.storage.retention import cleanup

            result["pending"] = cleanup(store, thread)
        return result

    return respond(await asyncio.to_thread(execute))


@route("DELETE", "PATCH")
async def thread_view(request, backend, grant, data, thread):
    def execute():
        bound_session(backend, grant, thread)
        with backend.store.transaction() as db:
            if request.method == "DELETE":
                if request.headers.get("X-Confirm-Purge") != thread:
                    raise Refused(403, "denied")
                db.execute(
                    "DELETE FROM threads WHERE id=? AND owner=?", (thread, grant.owner)
                )
            else:
                validate(data, ("title",))
                if (
                    not isinstance(data["title"], str)
                    or not 0 < len(data["title"].strip()) <= 120
                ):
                    raise Refused(400, "invalid")
                db.execute(
                    "UPDATE threads SET title=? WHERE id=? AND owner=?",
                    (data["title"], thread, grant.owner),
                )
                return dict(status="ok")
        from src.storage.retention import cleanup

        return dict(status="deleted", pending=cleanup(backend.store, thread))

    return respond(await asyncio.to_thread(execute))


@route("DELETE", "PATCH")
async def step_view(request, backend, grant, data, thread, step):
    from src.storage import events

    def execute():
        bound_session(backend, grant, thread)
        with backend.store.transaction() as db:
            row = db.execute(
                "SELECT body FROM steps WHERE thread=? AND id=?", (thread, step)
            ).fetchone()
            if not row:
                raise Refused(404, "missing")
            if request.method == "DELETE":
                if request.headers.get("X-Confirm-Purge") != step:
                    raise Refused(403, "denied")
                events.delete_pair(db, thread, step)
                return dict(status="deleted")
            validate(data, ("favorite",))
            if type(data["favorite"]) is not bool:
                raise Refused(400, "invalid")
            item = json.loads(row[0])
            item["metadata"] = {
                **(item.get("metadata") or {}),
                "favorite": data["favorite"],
            }
            db.execute(
                "UPDATE steps SET body=? WHERE thread=? AND id=?",
                (json.dumps(item), thread, step),
            )
            return dict(status="ok")

    return respond(await asyncio.to_thread(execute))


@route("PUT", "DELETE")
async def feedback_view(request, backend, grant, data, thread, step):
    from src.storage import display

    if request.method == "PUT":
        validate(data, ("value",), ("comment",))
        if (
            type(data["value"]) is not int
            or data["value"] not in (0, 1)
            or not isinstance(data.get("comment", ""), str)
            or len(data.get("comment", "")) > 1000
        ):
            raise Refused(400, "invalid")

    def execute():
        bound_session(backend, grant, thread)
        with backend.store.transaction() as db:
            return display.feedback(
                db, thread, step, data if request.method == "PUT" else None
            )

    return respond(await asyncio.to_thread(execute))


@route("GET")
async def favorites(request, backend, grant, data):
    def query():
        with backend.store.transaction(read_only=True) as db:
            rows = db.execute(
                """SELECT body FROM steps s JOIN threads t ON s.thread=t.id
                WHERE t.owner=? AND json_extract(body,'$.metadata.favorite')=1""",
                (grant.owner,),
            )
            return [json.loads(row[0]) for row in rows]

    return respond({"steps": await asyncio.to_thread(query)})


@route("DELETE")
async def delete_feedback(request, backend, grant, data, key):
    def execute():
        with backend.store.transaction() as db:
            if not db.execute(
                "DELETE FROM feedbacks WHERE id=? AND thread IN (SELECT id FROM threads WHERE owner=?)",
                (key, grant.owner),
            ).rowcount:
                raise Refused(404, "missing")

    await asyncio.to_thread(execute)
    return respond({"status": "deleted"})


urlpatterns = [
    path("api/v1/favorites", favorites),
    path("api/v1/feedback/<str:key>", delete_feedback),
    path("api/v1/threads/<str:thread>/consents", consent),
    path("api/v1/threads/<str:thread>/steps/<str:step>", step_view),
    path("api/v1/threads/<str:thread>/steps/<str:step>/feedback", feedback_view),
    path("api/v1/operations/<str:key>", operation),
    path("api/v1/operations/<str:key>/cancel", cancel),
    path("api/v1/threads/<str:thread>", thread_view),
    path("api/v1/threads/<str:thread>/settings", settings_view),
    path("api/v1/threads/<str:thread>/documents", documents),
    path("api/v1/threads/<str:thread>/passages/<str:version>/<int:position>", passage),
    path("api/v1/threads/<str:thread>/documents/<str:source>", documents),
    path("api/v1/threads/<str:thread>/files/<str:artifact>", download),
    path("api/v1/threads/<str:thread>/files/<str:artifact>/export", export_pdf),
    path("api/v1/threads/<str:thread>/rebuild", rebuild),
    path("api/v1/threads/<str:thread>/memory", memory),
    path("api/v1/threads/<str:thread>/archives", archives),
    path("api/v1/threads/<str:thread>/revocations", revocations),
    path("api/v1/ready", ready),
    path("api/v1/diagnostics", diagnostics),
    path("api/v1/sessions", sessions),
    path("api/v1/sessions/current", logout),
    path("api/v1/threads", threads),
    path("api/v1/threads/<str:thread>/history", history),
    path("api/v1/threads/<str:thread>/turns", turns),
]
