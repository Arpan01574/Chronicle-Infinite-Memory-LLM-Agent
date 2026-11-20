"""One SQLite file per local account. All writes acquire a short transaction."""

from contextlib import contextmanager, closing, nullcontext
import json
import sqlite3
from src.core.session import Session
from src.storage import events, retention
from src.agent import control


class Store:
    def __init__(self, session: Session):
        self._session = session
        self.migrate()
        retention.cleanup(self)

    @property
    def session(self):
        return self._session

    @contextmanager
    def transaction(self, *, upgrading=False, read_only=False, sync=True):
        self.session.check()
        index = None
        if sync and not upgrading and not read_only:
            from src.retrieval.vectors import current

            index = current(self.session)
        with (
            closing(
                sqlite3.connect(
                    self.session.database,
                    timeout=control.remaining(0.05 if control.CURRENT.get() else 8),
                )
            ) as db,
            db,
        ):
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            if read_only:
                db.execute("PRAGMA query_only=ON")
            # Check stop and deadline between short lock waits instead of sleeping
            # through an entire SQLite busy timeout.
            import time

            end = time.monotonic() + control.remaining(8)
            while True:
                control.check()
                try:
                    db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as error:
                    control.check()
                    if (
                        getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY
                        or time.monotonic() >= end
                    ):
                        raise
            control.check()
            if not upgrading:
                from src.storage.upgrades import authorize

                authorize(db, self.session)
                if db.execute(
                    "SELECT 1 FROM threads WHERE id=? AND owner<>?",
                    (self.session.thread, self.session.owner),
                ).fetchone():
                    raise PermissionError("Wrong thread")
            revision = (
                index and db.execute("SELECT revision FROM vector_state").fetchone()[0]
            )
            yield db
            control.check()
            publish = (
                index
                and db.total_changes
                and db.execute("SELECT revision FROM vector_state").fetchone()[0]
                != revision
            )
        # Exit both SQLite contexts before performing any external vector I/O.
        if publish:
            index.sync()

    @staticmethod
    def validate(profile):
        if not isinstance(profile, dict) or len(profile) > 64:
            raise ValueError("Unsupported profile. Restore from backup.")
        for key, value in profile.items():
            if not isinstance(key, str) or not key or len(key) > 64:
                raise ValueError("Invalid profile field")
            items = value if isinstance(value, list) else [value]
            if len(items) > 64 or any(
                not isinstance(x, str) or not x.strip() or len(x) > 500 for x in items
            ):
                raise ValueError("Invalid profile value")
            if key in {"preferences", "notes"} and not isinstance(value, list):
                raise ValueError("Expected a list")
            if key in {"name", "persona"} and not isinstance(value, str):
                raise ValueError("Expected text")
        return profile

    def read(self, db):
        row = db.execute(
            "SELECT body FROM profile WHERE owner=?", (self.session.owner,)
        ).fetchone()
        if row is None:
            return {"preferences": [], "notes": []}
        try:
            return self.validate(json.loads(row[0]))
        except ValueError:
            raise ValueError("Profile damaged. Restore from backup.") from None

    def profile(self):
        with self.transaction() as db:
            return self.read(db)

    def change(
        self,
        field,
        value=None,
        operation="replace",
        *,
        db=None,
        author="user",
        source="explicit edit",
    ):
        from src.memory import profile
        from src.storage import operations

        with self.transaction() if db is None else nullcontext(db) as db:
            operations.live(db, self.session.thread)
            original = self.read(db)
            data = profile.updated(original, field, value, operation)
            if (
                operation in {"replace", "correct"}
                and field in original
                and data != original
                and db.execute("PRAGMA user_version").fetchone()[0] >= 12
            ):
                # Old answers may echo the superseded value. Preserve visible
                # history, but withdraw this owner's previous model context.
                from src.memory.pressure import correct

                correct(db, self.session.owner)
            if operation in {"forget", "remove"}:
                db.execute(
                    "DELETE FROM turns WHERE thread IN (SELECT id FROM threads WHERE owner=?)",
                    (self.session.owner,),
                )
                db.execute(
                    "UPDATE threads SET generation=generation+1 WHERE owner=?",
                    (self.session.owner,),
                )
                if operation == "forget":
                    db.execute(
                        "DELETE FROM working WHERE owner=? AND field=?",
                        (self.session.owner, field),
                    )
            elif data == original:
                return data
            self.validate(data)
            db.execute(
                "INSERT OR REPLACE INTO profile VALUES(?,?)",
                (self.session.owner, json.dumps(data)),
            )
            if operation != "forget":
                profile.record(db, self.session.owner, field, author, source)
            return data

    def migrate(self):
        from src.storage.upgrades import migrate

        with self.transaction(upgrading=True) as db:
            migrate(db, self.session)

    def ensure(self, db):
        self.ensure_session(db, self.session)

    @staticmethod
    def ensure_session(db, s):
        from src.storage.operations import live

        live(db, s.thread)
        from datetime import datetime, timezone

        db.execute(
            "INSERT OR IGNORE INTO threads(id,owner,created,title) VALUES(?,?,?,?)",
            (s.thread, s.owner, datetime.now(timezone.utc).isoformat(), "New chat"),
        )
        if (
            db.execute("SELECT owner FROM threads WHERE id=?", (s.thread,)).fetchone()[
                0
            ]
            != s.owner
        ):
            raise PermissionError("Wrong workspace")

    def settings(self, *, db=None, **changes):
        with self.transaction() if db is None else nullcontext(db) as db:
            self.ensure(db)
            thread = self.session.thread
            for key, value in changes.items():
                if key not in ("mode", "memory", "retrieval"):
                    raise ValueError("Unknown chat setting")
                db.execute(f"UPDATE threads SET {key}=? WHERE id=?", (value, thread))
            if changes:
                events.emit(
                    db,
                    thread,
                    self.session.episode,
                    "settings",
                    detail={"changed": sorted(changes)},
                )
            return dict(
                db.execute(
                    "SELECT mode,memory,retrieval FROM threads WHERE id=?", (thread,)
                ).fetchone()
            )

    def recent(self, db, limit):
        return db.execute(
            """SELECT mid,question,answer FROM turns t WHERE thread=? AND NOT EXISTS (
                SELECT 1 FROM events e WHERE e.thread=t.thread AND e.mid=t.mid
                AND (e.revoked=1 OR e.kind IN ('timer','memory_warning','upload_complete','document_search'))) AND NOT EXISTS (
                SELECT 1 FROM events e WHERE e.thread=t.thread AND e.mid=t.mid AND e.kind='call'
                AND json_extract(e.detail,'$.name') IN ('working_replace','working_append','update_core_memory')) ORDER BY t.rowid DESC LIMIT ?""",
            (self.session.thread, limit),
        ).fetchall()

    def tail(self, limit=12):
        with self.transaction(read_only=True) as db:
            rows = self.recent(db, limit)
        return [
            dict(role=role, content=value)
            for row in reversed(rows)
            for role, value in zip(("user", "assistant"), row[1:])
        ]

    def saved(self, mid):
        with self.transaction() as db:
            return db.execute(
                "SELECT question,answer FROM turns WHERE thread=? AND mid=?",
                (self.session.thread, mid),
            ).fetchone()

    def save(
        self,
        mid,
        question,
        answer,
        actions=(),
        versions=(),
        *,
        db=None,
        event="user",
        history=0,
    ):
        with self.transaction() if db is None else nullcontext(db) as db:
            self.ensure(db)
            parents = (
                [row["mid"] for row in self.recent(db, history)] if history else []
            )
            versions = retention.track(db, self.session.thread, mid, versions, parents)
            db.execute(
                "INSERT INTO turns VALUES(?,?,?,?)",
                (self.session.thread, mid, question, answer),
            )
            events.record_turn(
                db,
                self.session.thread,
                self.session.episode,
                mid,
                actions,
                versions,
                event=event,
            )

    def events(self, include_revoked=False):
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM events WHERE thread=? AND (revoked=0 OR ?) ORDER BY seq",
                    (self.session.thread, include_revoked),
                )
            ]

    def clear(self, document=None, *, db=None):
        with self.transaction() if db is None else nullcontext(db) as db:
            if document is not None:
                if not db.execute(
                    "DELETE FROM documents WHERE thread=? AND name=?",
                    (self.session.thread, document),
                ).rowcount:
                    return False
            db.execute("DELETE FROM turns WHERE thread=?", (self.session.thread,))
            self.ensure(db)
            db.execute(
                "UPDATE threads SET generation=generation+1 WHERE id=?",
                (self.session.thread,),
            )
            events.emit(db, self.session.thread, self.session.episode, "context_reset")
            return True

    def delete_thread(self):
        with self.transaction() as db:
            db.execute(
                "DELETE FROM threads WHERE id=? AND owner=?",
                (self.session.thread, self.session.owner),
            )
        return retention.cleanup(self, self.session.thread)
