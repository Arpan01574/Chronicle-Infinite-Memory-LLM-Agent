"""Link controlled copies to a conversation. Retry only verified, owned files."""

from hashlib import sha256, file_digest
import json
from pathlib import Path

from src.storage import events


HELP = """Choose what to remove
- /clear clears this thread's model context. The transcript and library remain.
- /forget FIELD removes that profile field and resets active context in this workspace. Transcripts remain.
- /forget-archive CONFIRM ID removes a note, tracked dependent exchanges and exports, then clears active dialogue.
- /remove CONFIRM NAME removes a source from search and resets this thread's context. Historical attachments remain.
- /purge CONFIRM NAME also deletes tracked copies and dependent exchanges and exports, including earlier versions of that name.
- Use Delete in the conversation menu or /delete-thread CONFIRM in the CLI to purge this conversation and its managed files.
- /cleanup retries pending local file removal and vector updates. /status reports outstanding work.
Backups, independent downloads and originals outside Chronicle remain under your control. Reload after a purge to clear previously displayed text."""


def install(db, session):
    db.execute("""CREATE TABLE managed_files(
        path TEXT PRIMARY KEY,thread TEXT NOT NULL,digest TEXT NOT NULL,mid TEXT,
        state TEXT NOT NULL DEFAULT 'retained')""")
    db.execute("""CREATE TABLE sources(
        thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
        name TEXT,version TEXT,PRIMARY KEY(thread,name,version))""")
    db.execute("""CREATE TABLE dependencies(
        thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
        mid TEXT,version TEXT,PRIMARY KEY(thread,mid,version))""")
    db.execute("""CREATE TABLE retired_sources(
        thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
        version TEXT,PRIMARY KEY(thread,version))""")
    db.execute("""CREATE TRIGGER retire_files BEFORE DELETE ON threads BEGIN
        UPDATE managed_files SET state='pending' WHERE thread=old.id;
        END""")
    db.execute("""CREATE TRIGGER track_source AFTER INSERT ON documents BEGIN
        INSERT OR IGNORE INTO sources VALUES(new.thread,new.name,new.version);
        DELETE FROM retired_sources WHERE thread=new.thread AND version=new.version;
        END""")
    db.execute("INSERT INTO sources SELECT thread,name,version FROM documents")
    for thread, mid, detail in db.execute(
        "SELECT thread,mid,detail FROM events WHERE kind='user'"
    ):
        for version in json.loads(detail).get("versions", []):
            db.execute(
                "INSERT OR IGNORE INTO dependencies VALUES(?,?,?)",
                (thread, mid, version),
            )
    for thread, mid, key, name, content in db.execute(
        "SELECT thread,mid,id,name,content FROM artifacts WHERE delivery='published'"
    ):
        register(
            db,
            session.cfg,
            thread,
            session.cfg.root / "exports" / thread / (key + "-" + name),
            content,
            mid,
        )


def register(db, cfg, thread, path, raw, mid=None):
    name = path.relative_to(cfg.root).as_posix()
    fingerprint = sha256(raw).hexdigest()
    row = db.execute(
        "SELECT thread,digest,state FROM managed_files WHERE path=?", (name,)
    ).fetchone()
    if row and tuple(row) != (thread, fingerprint, "retained"):
        raise PermissionError("File ownership changed")
    db.execute(
        "INSERT OR IGNORE INTO managed_files(path,thread,digest,mid) VALUES(?,?,?,?)",
        (name, thread, fingerprint, mid),
    )


def track(db, thread, mid, versions, parents):
    # Only inherit dialogue actually sent to a model or used in /pdf last.
    deps = set(versions)
    for parent in parents:
        deps.update(
            row[0]
            for row in db.execute(
                "SELECT version FROM dependencies WHERE thread=? AND mid=?",
                (thread, parent),
            )
        )
    db.executemany(
        "INSERT OR IGNORE INTO dependencies VALUES(?,?,?)",
        [(thread, mid, v) for v in deps],
    )
    return deps


def invalidate(db, thread, version):
    """Retire tracked transcripts, receipts and managed exports for this source."""
    mids = [
        r[0]
        for r in db.execute(
            "SELECT mid FROM dependencies WHERE thread=? AND version=?",
            (thread, version),
        )
    ]
    for mid in mids:
        db.execute(
            "UPDATE managed_files SET state='pending' WHERE thread=? AND mid=?",
            (thread, mid),
        )
        db.execute("DELETE FROM turns WHERE thread=? AND mid=?", (thread, mid))
        events.delete_pair(db, thread, mid)
        db.execute(
            "UPDATE receipts SET request=NULL,state='expired',answer=NULL WHERE thread=? AND mid=?",
            (thread, mid),
        )
        db.execute("DELETE FROM events WHERE thread=? AND mid=?", (thread, mid))
        db.execute("DELETE FROM dependencies WHERE thread=? AND mid=?", (thread, mid))
    db.execute(
        "DELETE FROM events WHERE thread=? AND json_extract(detail,'$.version')=?",
        (thread, version),
    )


def purge(store, db, name):
    thread = store.session.thread
    versions = [
        tuple(r)
        for r in db.execute(
            "SELECT version,digest FROM sources WHERE thread=? AND name=?",
            (thread, name),
        )
    ]
    if not versions:
        return False
    for version, digest in versions:
        shared = db.execute(
            "SELECT 1 FROM documents WHERE thread=? AND name<>? AND digest=?",
            (thread, name, digest),
        ).fetchone()
        if not shared:
            db.execute(
                "INSERT OR IGNORE INTO retired_sources VALUES(?,?)", (thread, digest)
            )
            db.execute(
                "UPDATE managed_files SET state='pending' WHERE thread=? AND digest=?",
                (thread, digest),
            )
        for key, body, raw in db.execute(
            "SELECT id,body,content FROM elements WHERE thread=?", (thread,)
        ).fetchall():
            if not shared and sha256(raw).hexdigest() == digest:
                db.execute(
                    "DELETE FROM elements WHERE thread=? AND id=?", (thread, key)
                )
                if step := json.loads(body).get("forId"):
                    db.execute(
                        "INSERT OR IGNORE INTO dependencies VALUES(?,?,?)",
                        (thread, step, version),
                    )
        invalidate(db, thread, version)
    db.execute("DELETE FROM sources WHERE thread=? AND name=?", (thread, name))
    db.execute("DELETE FROM documents WHERE thread=? AND name=?", (thread, name))
    store.clear(db=db)
    return True


def pending(db, thread=None):
    return db.execute(
        "SELECT count(*) FROM managed_files WHERE state='pending' AND (? IS NULL OR thread=?)",
        (thread, thread),
    ).fetchone()[0]


def remove(root, thread, name, digest):
    relative = Path(name)
    parts = relative.parts
    if (
        relative.is_absolute()
        or ".." in parts
        or not (
            len(parts) == 3
            and parts[:2] == ("exports", thread)
            or len(parts) >= 4
            and parts[0] == "runtime"
            and parts[1].startswith("ui-")
            and parts[2] == ".files"
        )
    ):
        raise PermissionError("Unrecognized location")
    path = root / relative
    if (
        path.is_symlink()
        or path.resolve() != path
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise PermissionError("Unverified file")
    if not path.exists():
        return
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != digest:
            raise PermissionError("File changed")
    path.unlink()


def cleanup(store, thread=None):
    from src.retrieval.vectors import current

    index = current(store.session)
    with store.transaction(sync=False) as db:
        rows = db.execute(
            "SELECT thread,path,digest FROM managed_files WHERE state='pending' AND (? IS NULL OR thread=?)",
            (thread, thread),
        ).fetchall()
        for owner, name, digest in rows:
            try:
                remove(store.session.cfg.root, owner, name, digest)
            except (ValueError, OSError, RuntimeError):
                continue
            db.execute("DELETE FROM managed_files WHERE path=?", (name,))
        total = pending(db, thread)
        if index:
            total += db.execute(
                "SELECT count(*) FROM vector_jobs WHERE action='drop' AND (? IS NULL OR thread=?)",
                (thread, thread),
            ).fetchone()[0]
            if index.failed and not total:
                total += 1
        return total


def historical(db, thread, step):
    return bool(
        db.execute(
            """SELECT 1 FROM display_links d JOIN receipts r ON d.thread=r.thread AND d.mid=r.mid
        WHERE d.thread=? AND d.step=? AND r.state='expired'""",
            (thread, step),
        ).fetchone()
    )
