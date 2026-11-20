"""Server-owned display messages and feedback for authenticated threads."""

from datetime import datetime, timezone
import json
from uuid import uuid4

from src.storage import events, operations, retention


def record(db, thread, mid, question, out, versions):
    # A client can never invent a completed answer. Create both steps in
    # the same SQLite transaction as its turn, with the committed text.
    created = datetime.now(timezone.utc).isoformat()
    reply = str(uuid4())
    # Keep only references in UI history. A preview requires a fresh read.
    cited = set(out.get("citations", []))
    previews = [
        dict(version=row["version"], position=row["position"], page=row["page"])
        for row in out.get("evidence", [])
        if row.get("id") in cited and "version" in row and "position" in row
    ][:8]
    if previews:
        out["previews"] = previews
    for key, role, text in (
        (mid, "user", question),
        (reply, "assistant", out["answer"]),
    ):
        if db.execute(
            "SELECT 1 FROM revoked_steps WHERE thread=? AND step=?", (thread, key)
        ).fetchone():
            raise operations.Expired
        events.pair(db, thread, key, mid, role)
        step = dict(
            id=key,
            threadId=thread,
            type=role + "_message",
            name="Chronicle" if role == "assistant" else "User",
            createdAt=created,
            output=text,
            metadata={"previews": previews} if previews and role == "assistant" else {},
        )
        db.execute("INSERT INTO steps VALUES(?,?,?)", (key, thread, json.dumps(step)))
    db.execute(
        "UPDATE threads SET title=? WHERE id=? AND title='New chat'",
        ("Conversation " + created[:16].replace("T", " "), thread),
    )
    out["reply_id"] = reply
    for version in versions:
        metadata = db.execute(
            "SELECT name FROM documents WHERE thread=? AND version=?", (thread, version)
        ).fetchone()
        if metadata:
            db.execute(
                "INSERT INTO api_attachments VALUES(?,?,?,?,?)",
                (uuid4().hex, thread, mid, version, metadata[0]),
            )


def original(db, thread, step, version):
    row = db.execute(
        "SELECT name,original FROM documents WHERE thread=? AND version=?",
        (thread, version),
    ).fetchone()
    if not row:
        raise operations.Expired
    key = str(uuid4())
    metadata = dict(
        id=key,
        threadId=thread,
        forId=step,
        name=row["name"],
        version=version,
        display="inline",
        type="file",
    )
    db.execute(
        "INSERT INTO elements VALUES(?,?,?,?)",
        (key, thread, json.dumps(metadata), row["original"]),
    )
    db.execute(
        "INSERT OR IGNORE INTO dependencies VALUES(?,?,?)", (thread, step, version)
    )
    return key


def snapshot(db, thread):
    steps = []
    for key, body, feedback in db.execute(
        """SELECT s.id,s.body,f.body FROM steps s
        LEFT JOIN feedbacks f ON f.step=s.id AND f.thread=s.thread WHERE s.thread=? ORDER BY s.rowid""",
        (thread,),
    ):
        item = json.loads(body)
        if retention.historical(db, thread, key):
            item["metadata"] = {**(item.get("metadata") or {}), "historical": True}
        if feedback:
            item["feedback"] = json.loads(feedback)
        steps.append(item)
    files = []
    for key, name, step in db.execute(
        """SELECT a.id,a.name,l.step FROM artifacts a
        JOIN display_links l ON a.thread=l.thread AND a.mid=l.mid AND l.side='assistant'
        JOIN receipts r ON a.thread=r.thread AND a.mid=r.mid AND r.state='ok'
        WHERE a.thread=?""",
        (thread,),
    ):
        files.append(
            dict(
                id=key,
                name=name,
                forId=step,
                type="file",
                mime="application/pdf",
                display="inline",
                threadId=thread,
            )
        )
    for key, name, step in db.execute(
        """SELECT a.id,a.name,a.mid FROM api_attachments a JOIN documents d
        ON d.thread=a.thread AND d.version=a.version WHERE a.thread=?""",
        (thread,),
    ):
        files.append(
            dict(
                id=key,
                name=name,
                forId=step,
                type="file",
                display="inline",
                threadId=thread,
            )
        )
    for (body,) in db.execute(
        "SELECT body FROM elements WHERE thread=? AND coalesce(json_extract(body,'$.superseded'),0)=0",
        (thread,),
    ):
        item = json.loads(body)
        if not any(f["id"] == item["id"] for f in files):
            files.append(
                {
                    k: v
                    for k, v in item.items()
                    if k
                    in {"id", "threadId", "name", "forId", "type", "display", "mime"}
                }
            )
    return dict(steps=steps, files=files)


def feedback(db, thread, key, data):
    if not db.execute(
        "SELECT 1 FROM steps WHERE thread=? AND id=?", (thread, key)
    ).fetchone():
        raise operations.Expired
    if data is None:
        db.execute("DELETE FROM feedbacks WHERE thread=? AND step=?", (thread, key))
        return dict(status="deleted")
    old = db.execute(
        "SELECT id FROM feedbacks WHERE thread=? AND step=?", (thread, key)
    ).fetchone()
    identifier = old[0] if old else str(uuid4())
    row = dict(id=identifier, threadId=thread, forId=key, **data)
    db.execute(
        """INSERT INTO feedbacks VALUES(?,?,?,?)
        ON CONFLICT(thread,step) DO UPDATE SET body=excluded.body""",
        (identifier, key, thread, json.dumps(row)),
    )
    return row
