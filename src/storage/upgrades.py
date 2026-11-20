"""Transactional migrations. Never use executescript inside a transaction."""

from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
from src.core.identity import credentials
from src.memory import recall
from src.storage import events, operations

BASE = {
    "profile",
    "turns",
    "threads",
    "steps",
    "users",
    "documents",
    "elements",
    "feedbacks",
}


def identity(session):
    record = credentials(session.cfg)
    if record["owner"] != session.owner:
        raise PermissionError("Wrong account")
    return sha256(record.get("secret", record["owner"]).encode()).hexdigest()


def initialize(db, session):
    db.execute(
        "CREATE TABLE IF NOT EXISTS profile (owner TEXT PRIMARY KEY, body TEXT NOT NULL)"
    )
    for statement in (
        Path(__file__).with_name("schema.sql").read_text(encoding="utf8").split(";")
    ):
        if statement.strip():
            db.execute(statement)
    db.execute(
        "INSERT INTO users VALUES(?,?)",
        (session.owner, datetime.now(timezone.utc).isoformat()),
    )


def workspace(db, session):
    db.execute(
        "CREATE TABLE workspace (slot INTEGER PRIMARY KEY CHECK(slot=1), owner TEXT NOT NULL REFERENCES users(id), identity TEXT NOT NULL)"
    )
    db.execute(
        "INSERT INTO workspace VALUES(1,?,?)", (session.owner, identity(session))
    )


from src.storage import retention
from src.memory import profile, pressure
from src.retrieval import indexing, vectors
from src.api import jobs

STEPS = (
    initialize,
    workspace,
    events.install,
    operations.install,
    retention.install,
    profile.install,
    indexing.install,
    indexing.versions,
    recall.install,
    jobs.install,
    vectors.install,
    pressure.install,
)
VERSION = len(STEPS)


def validate(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in range(VERSION + 1):
        raise RuntimeError(
            "Unsupported schema. Use a compatible version or recovery copy."
        )
    tables = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if (
        (not version and tables - {"profile"})
        or (version and not BASE <= tables)
        or (version >= 2 and "workspace" not in tables)
        or (version >= 3 and not {"events", "display_links"} <= tables)
        or (version >= 6 and "working" not in tables)
        or (version >= 10 and not {"api_operations", "api_attachments"} <= tables)
        or (version >= 11 and not {"vector_state", "vector_jobs"} <= tables)
        or (
            version >= 12
            and not {"rolling", "summary_groups", "pressure_warnings"} <= tables
        )
        or (version >= 4 and not {"receipts", "artifacts", "tombstones"} <= tables)
        or (
            version >= 5
            and not {"dependencies", "sources", "managed_files", "retired_sources"}
            <= tables
        )
    ):
        raise RuntimeError("Incomplete database schema. Restore a verified backup.")
    if (
        db.execute("PRAGMA quick_check").fetchone()[0] != "ok"
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise RuntimeError("Database integrity check failed")
    return version


def authorize(db, session):
    if db.execute(
        "SELECT 1 FROM users WHERE id<>? LIMIT 1", (session.owner,)
    ).fetchone():
        raise PermissionError("Mixed workspace owners")
    if not db.execute(
        "SELECT 1 FROM workspace WHERE slot=1 AND owner=? AND identity=?",
        (session.owner, identity(session)),
    ).fetchone():
        raise PermissionError("Wrong workspace")


def migrate(db, session):
    if db.execute("PRAGMA user_version").fetchone()[0] == VERSION:
        authorize(db, session)
        return
    version = validate(db)
    if version >= 2:
        authorize(db, session)
    elif version and {row[0] for row in db.execute("SELECT id FROM users")} != {
        session.owner
    }:
        raise PermissionError("Wrong account")
    if version == VERSION:
        return
    if (
        version
        or db.execute("SELECT 1 FROM sqlite_master WHERE name='profile'").fetchone()
    ):
        from src.storage.recovery import backup

        # A separate read connection copies committed pages under our writer reservation.
        backup(session)
    for step in range(version, VERSION):
        STEPS[step](db, session)
        db.execute(f"PRAGMA user_version={step + 1}")
    validate(db)
    authorize(db, session)
