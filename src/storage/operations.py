"""Durable operation identity and optimistic concurrency across processes."""

from dataclasses import dataclass
from hashlib import sha256
import json
from src.storage import events


class Expired(Exception):
    """A deleted or superseded operation can never publish its result."""


def install(db, session):
    db.execute("ALTER TABLE threads ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
    db.execute("ALTER TABLE workspace ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE TABLE tombstones(thread TEXT PRIMARY KEY)")
    db.execute(
        "CREATE TABLE revoked_steps(thread TEXT,step TEXT,PRIMARY KEY(thread,step))"
    )
    db.execute("""CREATE TRIGGER retire_step AFTER DELETE ON steps BEGIN
        INSERT OR IGNORE INTO revoked_steps VALUES(old.thread,old.id);
        UPDATE threads SET generation=generation+1 WHERE id=old.thread;
        END""")
    db.execute("""CREATE TABLE receipts(
        thread TEXT NOT NULL,mid TEXT NOT NULL,request TEXT,state TEXT NOT NULL,
        answer TEXT,PRIMARY KEY(thread,mid))""")
    db.execute("""CREATE TABLE artifacts(
        id TEXT PRIMARY KEY,thread TEXT NOT NULL,mid TEXT NOT NULL,name TEXT NOT NULL,
        content BLOB NOT NULL,delivery TEXT NOT NULL DEFAULT 'prepared',
        UNIQUE(thread,mid),FOREIGN KEY(thread,mid) REFERENCES turns(thread,mid) ON DELETE CASCADE)""")
    db.execute("""CREATE TRIGGER removed_thread AFTER DELETE ON threads BEGIN
        INSERT OR IGNORE INTO tombstones VALUES(old.id);
        UPDATE receipts SET request=NULL,state='expired',answer=NULL WHERE thread=old.id;
        END""")
    db.execute("""CREATE TRIGGER removed_turn AFTER DELETE ON turns BEGIN
        UPDATE receipts SET request=NULL,state='expired',answer=NULL WHERE thread=old.thread AND mid=old.mid;
        END""")
    db.execute("""CREATE TRIGGER setting_change AFTER UPDATE OF mode,memory,retrieval ON threads BEGIN
        UPDATE threads SET generation=generation+1 WHERE id=new.id;
        END""")
    for op in ("INSERT", "UPDATE", "DELETE"):
        db.execute(f"""CREATE TRIGGER profile_{op} AFTER {op} ON profile BEGIN
            UPDATE workspace SET revision=revision+1;
            END""")
        row = "old" if op == "DELETE" else "new"
        for table in ("turns", "documents"):
            db.execute(f"""CREATE TRIGGER {table}_{op} AFTER {op} ON {table} BEGIN
                UPDATE threads SET generation=generation+1 WHERE id={row}.thread;
                END""")
    # Legacy operations lack attachment identity. Refuse a repeat instead of rerunning them.
    db.execute(
        "INSERT INTO receipts(thread,mid,state) SELECT thread,mid,'expired' FROM turns"
    )


def live(db, thread):
    if db.execute("SELECT 1 FROM tombstones WHERE thread=?", (thread,)).fetchone():
        raise Expired()


def revision(db, session):
    row = db.execute(
        """SELECT t.generation,w.revision FROM threads t CROSS JOIN workspace w
           WHERE t.owner=w.owner AND t.id=? AND w.owner=?""",
        (session.thread, session.owner),
    ).fetchone()
    if not row:
        raise Expired()
    return tuple(row)


def require(db, session, token):
    if revision(db, session) != token:
        raise Expired()


def digest(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def replay(db, thread, mid, request):
    from src.agent.runtime import result

    row = db.execute(
        "SELECT request,state,answer FROM receipts WHERE thread=? AND mid=?",
        (thread, mid),
    ).fetchone()
    if row is None:
        return
    if row["state"] == "expired":
        raise Expired()
    if row["request"] != request:
        return result("invalid", conflict=True)
    if row["state"] == "reserved":
        return result("uncertain")
    if row["state"] == "admin":
        return result("ok", row["answer"], cached=True)
    if row["state"] == "yielded":
        return result("yielded", cached=True)
    turn = db.execute(
        "SELECT answer FROM turns WHERE thread=? AND mid=?", (thread, mid)
    ).fetchone()
    if not turn:
        raise Expired()
    out = result("ok", turn[0], cached=True)
    item = db.execute(
        "SELECT id,name,content FROM artifacts WHERE thread=? AND mid=?", (thread, mid)
    ).fetchone()
    if item:
        out["pdf"] = dict(item, size=len(item["content"]))
    return out


@dataclass(frozen=True)
class Operation:
    store: object
    mid: str
    request: str
    token: tuple
    reserved: bool
    versions: tuple

    def verify(self):
        with self.store.transaction() as db:
            require(db, self.store.session, self.token)

    def commit(self, prompt, out, check):
        store = self.store
        s = store.session
        mid = self.mid
        with store.transaction() as db:
            check()
            require(db, s, self.token)
            if self.reserved:
                if not db.execute(
                    "DELETE FROM receipts WHERE thread=? AND mid=? AND request=? AND state='reserved'",
                    (s.thread, mid, self.request),
                ).rowcount:
                    raise Expired()
            else:
                previous = replay(db, s.thread, mid, self.request)
                if previous:
                    return previous
            admin = out.pop("_admin", None)
            event = out.pop("_event", "user")
            if queue := out.pop("_queue", None):
                queue.commit(db)
            if admin == "clear":
                store.clear(db=db)
            elif admin == "forget_archive":
                from src.memory.recall import revoke

                if not revoke(
                    db, store, prompt.removeprefix("/forget-archive CONFIRM ")
                ):
                    out["answer"] = "Unknown archival note."
            elif admin == "remove":
                if not store.clear(prompt[16:], db=db):
                    out["answer"] = "Unknown source."
            elif admin == "purge":
                from src.storage.retention import purge

                if not purge(store, db, prompt.removeprefix("/purge CONFIRM ")):
                    out["answer"] = "Unknown source."
            if change := out.pop("_profile", None):
                author = out.pop("_author", "user")
                store.change(
                    *change, db=db, author=author, source=digest((s.thread, mid))
                )
            if mode := out.pop("_mode", None):
                store.settings(mode=mode, db=db)
            if admin == "yield":
                events.record_turn(
                    db,
                    s.thread,
                    s.episode,
                    mid,
                    out["actions"],
                    self.versions,
                    event=event,
                    yielded=True,
                )
            elif admin:
                events.emit(db, s.thread, s.episode, admin, operation=mid)
            else:
                versions = set(self.versions)
                versions.update(out.pop("_dependencies", []))
                versions.update(
                    hit["version"]
                    for hit in out.get("evidence", [])
                    if "version" in hit
                )
                history = max(
                    (
                        request["active"]
                        for request in out.get("diagnostics", {}).get("requests", [])
                    ),
                    default=0,
                )
                if prompt.startswith("/pdf ") and prompt[5:].strip() == "last":
                    history = 1
                store.save(
                    mid,
                    prompt,
                    out["answer"],
                    out["actions"],
                    versions,
                    db=db,
                    event=event,
                    history=history,
                )
                if out.get("support") == "passages":
                    events.emit(db, s.thread, s.episode, "document_search", mid)
                if archive := out.pop("_archive", None):
                    from src.memory.recall import insert

                    out["archive_id"] = insert(db, s, mid, archive)
                if diagnostic := out.get("diagnostics"):
                    events.emit(
                        db,
                        s.thread,
                        s.episode,
                        "context",
                        mid,
                        detail={
                            **diagnostic["requests"][-1],
                            "calls": diagnostic["calls"],
                        },
                    )
                if pdf := out.get("pdf"):
                    db.execute(
                        "INSERT INTO artifacts(id,thread,mid,name,content) VALUES(?,?,?,?,?)",
                        (pdf["id"], s.thread, mid, pdf["name"], pdf["content"]),
                    )
                if db.execute(
                    "SELECT 1 FROM api_operations WHERE thread=? AND client=? AND status='running'",
                    (s.thread, mid),
                ).fetchone():
                    from src.storage import display

                    display.record(db, s.thread, mid, prompt, out, self.versions)
            db.execute(
                "INSERT INTO receipts VALUES(?,?,?,?,?)",
                (
                    s.thread,
                    mid,
                    self.request,
                    "yielded" if admin == "yield" else "admin" if admin else "ok",
                    out["answer"] if admin else None,
                ),
            )
            check()
        return out


def begin(store, mid, prompt, selected, event="user", expected=None):
    from src.agent.runtime import result

    if (
        not isinstance(mid, str)
        or not 0 < len(mid) <= 160
        or not isinstance(selected, (tuple, list))
        or not all(isinstance(x, str) for x in selected)
    ):
        return None, result("invalid")
    s = store.session
    with store.transaction() as db:
        store.ensure(db)
        token = revision(db, s)
        if expected is not None and token != expected:
            raise Expired()
        versions = dict(
            db.execute("SELECT name,version FROM documents WHERE thread=?", (s.thread,))
        )
        if any(name not in versions for name in selected):
            return None, result("invalid")
        files = [(name, versions[name]) for name in selected]
        if hasattr(selected, "versions") and dict(files) != selected.versions:
            raise Expired()
        request = digest(
            [
                s.owner,
                s.thread,
                prompt.replace("\r\n", "\n"),
                files,
                getattr(selected, "summary", False),
                event,
            ]
        )
        cached = replay(db, s.thread, mid, request)
        if cached:
            return None, cached
        reserve = prompt.startswith("/search ") and s.cfg.online
        if reserve:
            db.execute(
                "INSERT INTO receipts VALUES(?,?,?,'reserved',NULL)",
                (s.thread, mid, request),
            )
        return Operation(
            store, mid, request, token, reserve, tuple(v for _, v in files)
        ), None


def deliverable(db, thread, mid):
    live(db, thread)
    row = db.execute(
        "SELECT state FROM receipts WHERE thread=? AND mid=?", (thread, mid)
    ).fetchone()
    if row and row[0] in {"expired", "reserved"}:
        raise Expired()


def cancel(store, mid):
    with store.transaction() as db:
        thread = store.session.thread
        # A stop that arrives after commit must not erase a completed turn.
        if not db.execute(
            "SELECT 1 FROM receipts WHERE thread=? AND mid=? AND state IN ('ok','admin','yielded')",
            (thread, mid),
        ).fetchone():
            db.execute(
                "INSERT OR REPLACE INTO receipts(thread,mid,state) VALUES(?,?,'expired')",
                (thread, mid),
            )
            db.execute(
                "UPDATE threads SET generation=generation+1 WHERE id=?", (thread,)
            )
