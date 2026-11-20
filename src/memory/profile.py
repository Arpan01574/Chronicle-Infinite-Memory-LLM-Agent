"""Bounded working memory. Only explicit intent or a session grant permits edits."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import re
import unicodedata

FIELDS = {"name", "preferences", "notes", "persona"}
LISTS = {"preferences", "notes"}
CAPACITY = 1400
MEMORY_TOOLS = {
    "working_append": ("field", "value"),
    "working_replace": ("field", "old", "value"),
}


class Full(ValueError):
    pass


class Conflict(ValueError):
    pass


def install(db, session):
    db.execute("""CREATE TABLE working(
        owner TEXT NOT NULL REFERENCES users(id), field TEXT NOT NULL, revision INTEGER NOT NULL,
        author TEXT NOT NULL, effective TEXT NOT NULL, source TEXT NOT NULL, superseded INTEGER,
        PRIMARY KEY(owner,field,revision))""")
    for owner, body in db.execute("SELECT owner,body FROM profile"):
        for key in json.loads(body):
            if key in FIELDS:
                record(db, owner, key, "migration", "previous profile")


def record(db, owner, field, author, source):
    number = db.execute(
        "SELECT coalesce(max(revision),0)+1 FROM working WHERE owner=? AND field=?",
        (owner, field),
    ).fetchone()[0]
    db.execute(
        "UPDATE working SET superseded=? WHERE owner=? AND field=? AND superseded IS NULL",
        (number, owner, field),
    )
    db.execute(
        "INSERT INTO working VALUES(?,?,?,?,?,?,NULL)",
        (owner, field, number, author, datetime.now(timezone.utc).isoformat(), source),
    )


def inspect(store, *, db=None):
    from contextlib import nullcontext

    with store.transaction() if db is None else nullcontext(db) as db:
        data = store.read(db)
        meta = [
            dict(row)
            for row in db.execute(
                """SELECT field,revision,author,effective,source FROM working
            WHERE owner=? AND superseded IS NULL ORDER BY field""",
                (store.session.owner,),
            )
        ]
        return {
            "blocks": data,
            "provenance": meta,
            "used_bytes": size(data),
            "limit_bytes": CAPACITY,
        }


def size(data):
    return len(json.dumps(data, ensure_ascii=False).encode())


def name_text(value):
    return (
        1 <= len(value) <= 100
        and all(c in " '-’" or unicodedata.category(c)[0] in {"L", "M"} for c in value)
        and any(c.isalpha() for c in value)
    )


def requested_field(text):
    """Recognize explicit requests to copy one profile field without inference."""
    match = re.fullmatch(
        r"(?:please )?(quote|copy|read back|repeat|show) my "
        r"(?:(?:saved|stored|recorded|current|profile) )?"
        r"(name|persona|notes?|(?:(?:response|reply|writing|formatting) )?preferences?)"
        r"(?: (exactly|verbatim|word for word|as written))?[.!?]?",
        " ".join(text.casefold().split()),
    )
    if not match or (match[1] in {"show", "repeat"} and not match[3]):
        return None
    return match[2].split()[-1]


def literal(data, field):
    """Do not guess which item a singular request means."""
    key = {"preference": "preferences", "note": "notes"}.get(field, field)
    if key not in FIELDS:
        raise ValueError("Unknown profile field")
    value = data.get(key)
    if not value:
        return f"No saved {key}."
    if key not in LISTS:
        return value
    if field != key and len(value) > 1:
        return f"Several {key} are saved. Use /memory {key} to view them all."
    return "\n".join(value)


def intention(text, enabled=True):
    text = unicodedata.normalize("NFC", text.strip())
    match = re.fullmatch(r"/forget (name|preferences|notes|persona)", text, re.I)
    if match:
        return match[1].lower(), None, "forget"
    if not enabled:
        return
    match = re.fullmatch(r"(my name is|call me|/name)\s+([^\n]+?)[.!]?", text, re.I)
    if match:
        value = match[2].strip()
        if (
            name_text(value)
            and len(value.split()) <= 6
            and (
                match[1].lower() == "/name"
                or not re.search(
                    r"\b(and|not|but|because|instead|tomorrow|today|maybe|later|soon|back|tonight|please|on|when|after|before|at|next|sometime|if|in|now|again|by|this|every|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                    value,
                    re.I,
                )
            )
        ):
            return "name", value, "replace"
    match = re.fullmatch(r"(i prefer|/prefer|/note|/persona)\s+([^\n]+)", text, re.I)
    if match:
        field = {"/note": "notes", "/persona": "persona"}.get(
            match[1].lower(), "preferences"
        )
        return field, match[2].strip(), "append" if field != "persona" else "replace"
    match = re.fullmatch(r"/replace-memory (preferences|notes) (.+?) => (.+)", text)
    if match:
        return match[1], (match[2], match[3]), "correct"
    match = re.fullmatch(r"/forget-item (preferences|notes) (.+)", text)
    if match:
        return match[1], match[2], "remove"


def opposite(old, new):
    categories = [
        ({"brief", "concise", "short"}, {"long", "detailed", "verbose"}),
        ({"formal"}, {"casual", "informal"}),
    ]
    a, b = (set(re.findall(r"\w+", text.casefold())) for text in (old, new))
    return any((a & x and b & y) or (a & y and b & x) for x, y in categories) and bool(
        (a & b) or len(a) == len(b) == 1
    )


def updated(original, field, value, operation):
    if field not in FIELDS:
        raise ValueError("Unknown working block")
    data = deepcopy(original)
    if operation == "forget":
        data.pop(field, None)
        return data
    if operation == "correct":
        old, value = value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected text")
    if len(value) > 500:
        raise Full()
    if field == "name" and not name_text(value):
        raise ValueError("Invalid name")
    if field in LISTS:
        items = data.setdefault(field, [])
        if operation == "append":
            if value in items:
                return data
        elif operation in {"remove", "correct"}:
            existing = value if operation == "remove" else old
            if existing not in items:
                raise Conflict()
            items.remove(existing)
            if operation == "remove":
                return data
        else:
            raise ValueError("Replace a specific list entry")
        if field == "preferences" and any(opposite(item, value) for item in items):
            raise Conflict()
        if value not in items:
            items.append(value)
    else:
        if (
            operation == "correct"
            and data.get(field) != old
            or operation == "append"
            and data.get(field)
        ):
            raise Conflict()
        if operation not in {"correct", "append", "replace"}:
            raise ValueError("Unsupported edit")
        data[field] = value
    if size(data) > CAPACITY:
        raise Full()
    return data


def propose(name, args, prompt, granted, active):
    if not granted or name not in MEMORY_TOOLS or args["value"] not in prompt:
        raise PermissionError("No grant for this evidence")
    field = args["field"]
    if (
        field == "name"
        and re.fullmatch(r"call me .*", prompt, re.I)
        and not intention(prompt)
    ):
        raise PermissionError("Ambiguous name")
    change = (
        (field, args["value"], "append")
        if name == "working_append"
        else (field, (args["old"], args["value"]), "correct")
    )
    return change, updated(active, *change)


def remember(store, text, enabled=True):
    intent = intention(text, enabled)
    if intent:
        return store.change(*intent)
