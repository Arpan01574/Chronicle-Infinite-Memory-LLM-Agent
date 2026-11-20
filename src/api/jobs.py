"""Durable client operation identities. The existing receipt owns the answer."""

import json
from src.storage import operations
from src.api.backend import Refused
from src.retrieval.evidence import Selection


def install(db, session):
    db.execute("""CREATE TABLE api_operations(
        client TEXT PRIMARY KEY, thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
        subject TEXT NOT NULL, work TEXT UNIQUE NOT NULL, payload TEXT NOT NULL,
        revision TEXT NOT NULL, status TEXT NOT NULL)""")
    db.execute("CREATE INDEX by_api_thread ON api_operations(thread)")
    db.execute("""CREATE TABLE api_attachments(
        id TEXT PRIMARY KEY, thread TEXT NOT NULL, mid TEXT NOT NULL, version TEXT NOT NULL, name TEXT NOT NULL,
        FOREIGN KEY(thread,mid) REFERENCES turns(thread,mid) ON DELETE CASCADE,
        FOREIGN KEY(thread,version) REFERENCES documents(thread,version) ON DELETE CASCADE)""")
    db.execute("""CREATE TRIGGER api_expire AFTER DELETE ON turns BEGIN
        UPDATE api_operations SET status='expired' WHERE thread=old.thread AND client=old.mid;
        END""")


def expected(data):
    revision = data.get("revision")
    if "revision" in data and (
        not isinstance(revision, list)
        or len(revision) != 2
        or not all(type(n) is int and 0 <= n < 2**63 for n in revision)
    ):
        raise Refused(400, "invalid")
    return tuple(revision) if revision is not None else None


def lookup(db, grant, client):
    row = db.execute(
        "SELECT * FROM api_operations WHERE client=?", (client,)
    ).fetchone()
    if not row or row["subject"] != grant.identifier:
        raise Refused(404, "missing")
    if row["status"] == "expired":
        raise operations.Expired
    return row


def outcome(db, row):
    from src.agent.runtime import result

    key = row["client"]
    thread = row["thread"]
    saved = db.execute(
        "SELECT request,state FROM receipts WHERE thread=? AND mid=?", (thread, key)
    ).fetchone()
    if saved and saved["state"] != "reserved":
        out = operations.replay(db, thread, key, saved["request"])
        reply = db.execute(
            "SELECT step FROM display_links WHERE thread=? AND mid=? AND side='assistant'",
            (thread, key),
        ).fetchone()
        if reply:
            out["reply_id"] = reply[0]
    elif row["status"] in ("ok", "yielded"):
        # Read-only reports with no durable answer must not be reconstructed
        # from possibly changed memory.
        raise operations.Expired
    else:
        out = result(row["status"], cached=True)
        out["retryable"] = False
    return {**out, "operation": key, "work_id": row["work"]}


def claim(store, grant, work, data):
    s = store.session
    key = data["operation"]
    payload = operations.digest([s.thread, data])
    revision = expected(data)
    versions = data.get("versions", [])
    if (
        not isinstance(versions, list)
        or len(versions) > s.cfg.max_files
        or not all(isinstance(v, str) and len(v) == 32 for v in versions)
        or len(set(versions)) != len(versions)
        or type(data.get("summary", False)) is not bool
        or data.get("summary")
        and not versions
    ):
        raise Refused(400, "invalid")
    with store.transaction() as db:
        if db.execute("SELECT 1 FROM api_operations WHERE client=?", (key,)).fetchone():
            old = lookup(db, grant, key)
            if old["payload"] != payload or old["thread"] != s.thread:
                raise Refused(409, "conflict")
            return outcome(db, old), None, None
        if db.execute(
            "SELECT 1 FROM receipts WHERE thread=? AND mid=?", (s.thread, key)
        ).fetchone():
            raise Refused(409, "conflict")
        current = operations.revision(db, s)
        if revision is not None and revision != current:
            raise Refused(409, "conflict")
        selected = Selection(summary=data.get("summary", False))
        for version in versions:
            row = db.execute(
                "SELECT name FROM documents WHERE thread=? AND version=?",
                (s.thread, version),
            ).fetchone()
            if not row:
                raise operations.Expired
            selected.include(row[0], version)
        db.execute(
            "INSERT INTO api_operations VALUES (?,?,?,?,?,?,'running')",
            (key, s.thread, grant.identifier, work.id, payload, json.dumps(current)),
        )
        return None, current, selected


def finish(store, grant, key, status):
    with store.transaction() as db:
        row = lookup(db, grant, key)
        receipt = db.execute(
            "SELECT state FROM receipts WHERE thread=? AND mid=?", (row["thread"], key)
        ).fetchone()
        if receipt and receipt[0] in ("ok", "admin", "yielded"):
            status = "yielded" if receipt[0] == "yielded" else "ok"
        db.execute(
            "UPDATE api_operations SET status=? WHERE client=? AND status='running'",
            (status, key),
        )
        return status


def inspect(store, grant, key):
    with store.transaction(read_only=True) as db:
        row = lookup(db, grant, key)
        return outcome(db, row)
