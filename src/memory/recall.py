"""Conversation recall and archival notes share isolation and paging, not storage."""

from datetime import datetime, timezone
import json
from uuid import uuid4

from src.storage import operations
from src.storage.events import emit

READS = {"recall_search": ("query",), "archive_search": ("query",)}
WRITES = {"archive_insert": ("text",)}
EXTRA = {"cursor", "limit", "since", "until", "after", "before"}
PAGE_BYTES = 1200


def install(db, session):
    db.execute("""CREATE TABLE archive_notes(
        id TEXT PRIMARY KEY, thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
        version TEXT NOT NULL UNIQUE, body TEXT NOT NULL, author TEXT NOT NULL,
        created TEXT NOT NULL, mid TEXT NOT NULL, episode TEXT NOT NULL,
        UNIQUE(thread,mid))""")
    for op, ref in (("INSERT", "new"), ("DELETE", "old")):
        db.execute(f"""CREATE TRIGGER archive_{op} AFTER {op} ON archive_notes BEGIN
            UPDATE threads SET generation=generation+1 WHERE id={ref}.thread;
            END""")


def insert(db, session, mid, text):
    token = uuid4().hex
    version = uuid4().hex
    db.execute(
        "INSERT INTO archive_notes VALUES(?,?,?,?,?,?,?,?)",
        (
            token,
            session.thread,
            version,
            text,
            "model",
            datetime.now(timezone.utc).isoformat(),
            mid,
            session.episode,
        ),
    )
    db.execute("INSERT INTO dependencies VALUES(?,?,?)", (session.thread, mid, version))
    emit(db, session.thread, session.episode, "archived", mid, detail={"id": token})
    return token


def propose(text, prompt, granted):
    if (
        not granted
        or not isinstance(text, str)
        or not text.strip()
        or text not in prompt
    ):
        raise PermissionError("No grant for this content")
    if len(text.encode()) > 500:
        raise ValueError("Note too large")
    return text


def revoke(db, store, key):
    from src.storage.retention import invalidate

    thread = store.session.thread
    row = db.execute(
        "SELECT mid,version FROM archive_notes WHERE thread=? AND id=?", (thread, key)
    ).fetchone()
    if not row:
        return False
    db.execute("DELETE FROM archive_notes WHERE thread=? AND id=?", (thread, key))
    db.execute("INSERT OR IGNORE INTO dependencies VALUES(?,?,?)", (thread, *row))
    invalidate(db, thread, row["version"])
    store.clear(db=db)
    return True


def dependencies(store, items):
    """Resolve historical dialogue IDs back to their original evidence."""
    versions = set()
    thread = store.session.thread
    with store.transaction(read_only=True) as db:
        for item in items:
            if item["kind"] in ("document", "note"):
                versions.add(item["version"])
            else:
                versions.update(
                    row[0]
                    for row in db.execute(
                        """SELECT d.version FROM dependencies d JOIN events e
                    ON e.thread=d.thread AND e.mid=d.mid
                    WHERE e.thread=? AND e.eid=? AND e.revoked=0""",
                        (thread, item["version"]),
                    )
                )
    return versions


def parse_time(text):
    if not text:
        return
    stamp = datetime.fromisoformat(text)
    if stamp.tzinfo is None:
        raise ValueError("Supply a UTC offset")
    return stamp.astimezone(timezone.utc)


def segments(item):
    # Split very long records into stable, addressable Unicode-safe spans.
    text = item.pop("text")
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + 450)
        while len(text[start:end].encode()) > 540:
            end -= 1
        yield {
            **item,
            "id": item["id"] + (f"@{start}" if start else ""),
            "text": text[start:end],
            "start": start,
            "end": end,
        }
        start = end


def dialogue(db, thread, filters):
    since, until = parse_time(filters.get("since")), parse_time(filters.get("until"))
    lower = int(filters.get("after", 0))
    upper = int(filters.get("before", 2**63 - 1))
    rows = db.execute(
        """SELECT e.*,t.question,t.answer FROM events e JOIN turns t ON t.thread=e.thread AND t.mid=e.mid
        WHERE e.thread=? AND e.revoked=0 AND e.seq>? AND e.seq<? AND e.state='completed'
        AND e.kind IN ('user','assistant','call','result')
        AND NOT EXISTS (SELECT 1 FROM events x WHERE x.thread=e.thread AND x.mid=e.mid
        AND x.kind='call' AND json_extract(x.detail,'$.name') IN ('working_replace','working_append','update_core_memory'))
        ORDER BY e.seq,e.eid""",
        (thread, lower, upper),
    )
    for row in rows:
        stamp = parse_time(row["created"])
        if (since and stamp < since) or (until and stamp >= until):
            continue
        kind = row["kind"]
        text = (
            row["question"]
            if kind == "user"
            else row["answer"]
            if kind == "assistant"
            else json.loads(row["detail"])["name"]
        )
        yield from segments(
            dict(
                id=row["eid"],
                version=row["eid"],
                seq=row["seq"],
                created=row["created"],
                kind=kind,
                episode=row["episode"],
                text=text,
            )
        )


def archive(store, docs, query):
    if query.startswith("semantic:"):
        expression = query[9:].strip()
        if not expression:
            raise ValueError("Missing search text")
        for hit in docs.search(expression, k=100, notes=True):
            yield from segments(hit)
        return
    thread = store.session.thread
    with store.transaction(read_only=True) as db:
        notes = db.execute(
            "SELECT * FROM archive_notes WHERE thread=? ORDER BY created,id", (thread,)
        ).fetchall()
    for row in notes:
        yield from segments(
            dict(
                id=row["id"],
                version=row["version"],
                kind="note",
                author=row["author"],
                created=row["created"],
                text=row["body"],
            )
        )
    for hit in docs.passages(()) if docs.inventory() else []:
        yield from segments({**hit, "kind": "document"})


def page(store, docs, name, query, **filters):
    session = store.session
    session.library(docs)
    if (
        name not in READS
        or not query.strip()
        or set(filters) - EXTRA
        or (name == "archive_search" and set(filters) - {"cursor", "limit"})
    ):
        raise ValueError("Unsupported search")
    size = int(filters.get("limit", 2))
    if not 1 <= size <= 5:
        raise ValueError("Limit must be 1 to 5")
    cursor = filters.pop("cursor", "start")
    with store.transaction(read_only=True) as db:
        token = operations.revision(db, session)
        account = db.execute("SELECT identity FROM workspace").fetchone()[0]
        if name == "recall_search":
            records = list(dialogue(db, session.thread, filters))
        else:
            records = None
    scope = [
        str(session.cfg.root.resolve()),
        account,
        session.owner,
        session.thread,
        token,
        name,
        query,
        filters,
    ]

    def cursor_for(index):
        return str(index) + "." + operations.digest([scope, index])

    start = 0
    if cursor != "start":
        start = int(cursor.split(".")[0])
        if start <= 0 or cursor != cursor_for(start):
            raise operations.Expired()
    if records is None:
        records = list(archive(store, docs, query))
    if query.startswith("id:"):
        matches = [
            item
            for item in records
            if query[3:] in (item["id"], item["version"], item.get("source_id"))
        ]
    elif query.startswith("semantic:") and name == "archive_search":
        matches = records
    else:
        matches = [
            item
            for item in records
            if query == "*" or query.casefold() in item["text"].casefold()
        ]
    items = []
    for item in matches[start : start + size]:
        if len(json.dumps(items + [item], ensure_ascii=False).encode()) > PAGE_BYTES:
            if not items:
                raise ValueError("One record exceeds page size")
            break
        items.append(item)
    with store.transaction(read_only=True) as db:
        operations.require(db, session, token)
    end = start + len(items)
    more = end < len(matches)
    return {
        "items": items,
        "cursor": cursor_for(end) if more else None,
        "end": not more,
        "total": len(matches),
    }
