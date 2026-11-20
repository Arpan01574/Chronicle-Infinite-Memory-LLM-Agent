"""Scoped event references. Dialogue text lives only in turns and display steps."""

from datetime import datetime, timezone
import json
from uuid import uuid4


def emit(
    db,
    thread,
    episode,
    kind,
    mid=None,
    *,
    origin="application",
    state="completed",
    detail=None,
    operation=None,
):
    eid = uuid4().hex
    db.execute(
        """INSERT INTO events (eid,thread,episode,created,kind,mid,operation,state,origin,detail)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            eid,
            thread,
            episode,
            datetime.now(timezone.utc).isoformat(),
            kind,
            mid,
            operation or mid or eid,
            state,
            origin,
            json.dumps(detail or {}),
        ),
    )
    return eid


def record_turn(
    db,
    thread,
    episode,
    mid,
    actions=(),
    versions=(),
    origin="application",
    *,
    event="user",
    yielded=False,
):
    emit(
        db,
        thread,
        episode,
        event,
        mid,
        origin=origin if event == "user" else "control",
        detail={"versions": sorted(set(versions))},
    )
    for item in actions:
        detail = {"name": item["tool"]}
        if "ids" in item:
            detail["ids"] = item["ids"]
        emit(db, thread, episode, "call", mid, detail=detail)
        emit(
            db,
            thread,
            episode,
            "result",
            mid,
            detail=detail,
            state="completed" if item["completed"] else "failed",
        )
    emit(db, thread, episode, "yield" if yielded else "assistant", mid, origin=origin)


def install(db, session):
    db.execute("""CREATE TABLE events(
        seq INTEGER PRIMARY KEY AUTOINCREMENT, eid TEXT UNIQUE NOT NULL,
        thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
        episode TEXT NOT NULL, created TEXT NOT NULL, kind TEXT NOT NULL, mid TEXT,
        operation TEXT NOT NULL, state TEXT NOT NULL, origin TEXT NOT NULL,
        detail TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0
    )""")
    db.execute("CREATE INDEX by_event_thread ON events(thread,mid,seq)")
    db.execute("""CREATE TRIGGER revoke_pair AFTER DELETE ON turns BEGIN
        UPDATE events SET revoked=1 WHERE thread=old.thread AND mid=old.mid;
        END""")
    # Upgrade globally keyed display IDs to conversation-local ones.
    db.execute("ALTER TABLE feedbacks RENAME TO old_feedbacks")
    db.execute("ALTER TABLE steps RENAME TO old_steps")
    db.execute("""CREATE TABLE steps(
        id TEXT NOT NULL, thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
        body TEXT NOT NULL, PRIMARY KEY(thread,id)
    )""")
    db.execute("""CREATE TABLE feedbacks(
        id TEXT PRIMARY KEY,step TEXT NOT NULL,thread TEXT NOT NULL,body TEXT NOT NULL,
        FOREIGN KEY(thread,step) REFERENCES steps(thread,id) ON DELETE CASCADE,
        UNIQUE(thread,step)
    )""")
    db.execute("INSERT INTO steps SELECT id,thread,body FROM old_steps ORDER BY rowid")
    db.execute("""INSERT INTO feedbacks SELECT f.id,f.step,s.thread,f.body FROM old_feedbacks f
        JOIN old_steps s ON f.step=s.id""")
    db.execute("DROP TABLE old_feedbacks")
    db.execute("DROP TABLE old_steps")
    db.execute("""CREATE TABLE display_links(
        thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
        step TEXT NOT NULL, mid TEXT NOT NULL, side TEXT NOT NULL,
        PRIMARY KEY(thread,step)
    )""")
    db.execute("CREATE INDEX by_pair ON display_links(thread,mid)")
    for thread, mid in db.execute("SELECT thread,mid FROM turns ORDER BY rowid"):
        record_turn(db, thread, "legacy", mid, origin="migration")
        db.execute(
            """INSERT INTO display_links SELECT thread,id,id,'user' FROM steps
            WHERE thread=? AND id=?""",
            (thread, mid),
        )


def pair(db, thread, step, mid, side):
    row = db.execute(
        "SELECT mid,side FROM display_links WHERE thread=? AND step=?", (thread, step)
    ).fetchone()
    if row and tuple(row) != (mid, side):
        raise PermissionError("Step already linked")
    db.execute(
        "INSERT OR IGNORE INTO display_links VALUES(?,?,?,?)", (thread, step, mid, side)
    )


def delete_pair(db, thread, step):
    row = db.execute(
        "SELECT mid FROM display_links WHERE thread=? AND step=?", (thread, step)
    ).fetchone()
    if row:
        mid = row[0]
        db.execute("DELETE FROM turns WHERE thread=? AND mid=?", (thread, mid))
        keys = [
            r[0]
            for r in db.execute(
                "SELECT step FROM display_links WHERE thread=? AND mid=?", (thread, mid)
            )
        ]
        db.execute("DELETE FROM display_links WHERE thread=? AND mid=?", (thread, mid))
    else:
        keys = [step]
    for key in keys:
        db.execute(
            "DELETE FROM elements WHERE thread=? AND json_extract(body,'$.forId')=?",
            (thread, key),
        )
        db.execute("DELETE FROM steps WHERE thread=? AND id=?", (thread, key))
