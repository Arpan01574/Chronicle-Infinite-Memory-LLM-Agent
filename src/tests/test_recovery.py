from src.tests.support import Sandbox
from src.core.config import Settings
from unittest.mock import patch
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
from src.storage import upgrades
from src.core.identity import local_session
from src.storage.recovery import backup, check, inventory, main, restore
from src.storage.store import Store


class Recovery(Sandbox):
    def test_offline_recovery(self):
        cfg = Settings(root=self.root / "private")
        cfg.root.mkdir()
        (cfg.root / "owner.json").write_text('{"owner":"sam","secret":"synthetic"}')
        session = local_session(cfg, "thread")
        Store(session).save("msg", "question", "answer")
        snapshot = self.root / "snapshot"
        options = ["--owner", "sam"]
        self.assertEqual(
            main(["backup", str(cfg.root), *options, "--destination", str(snapshot)]), 0
        )
        self.assertEqual(main(["verify", str(snapshot), *options]), 0)
        expected = inventory(snapshot)
        cfg.root.rename(self.root / "unavailable")
        new = self.root / "recovered"
        args = ["restore", str(snapshot), *options, "--destination", str(new)]
        with self.assertRaises(PermissionError):
            restore(snapshot, new, "other")
        with (
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)),
            self.assertRaises(OSError),
        ):
            main(args)
        with patch("shutil.copy2", side_effect=OSError), self.assertRaises(OSError):
            main(args)
        self.assertFalse(new.exists())
        self.assertEqual(main(args), 0)
        self.assertEqual(inventory(new), expected)
        with self.assertRaises(FileExistsError):
            main(args)
        with self.assertRaises(ValueError):
            restore(snapshot, snapshot / "nested", "sam")
        (snapshot / "chronicle.sqlite3").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            restore(snapshot, self.root / "damaged", "sam")
        self.assertFalse((self.root / "damaged").exists())

    def test_schema_rollback_then_retry(self):
        cfg = Settings(root=self.root / "private")
        cfg.root.mkdir()
        (cfg.root / "owner.json").write_text(
            json.dumps(dict(owner="sam", secret="synthetic"))
        )
        s = local_session(cfg, "thread")
        with closing(sqlite3.connect(s.database)) as db, db:
            upgrades.initialize(db, s)
            db.execute("INSERT INTO profile VALUES('sam','{}')")
            db.execute(
                "INSERT INTO threads(id,owner,created,title,mode) VALUES('thread','sam','time','title','Teacher')"
            )
            db.execute("INSERT INTO turns VALUES('thread','msg','ask','answer')")

        def interrupt(db, session):
            upgrades.workspace(db, session)
            raise OSError("interrupted")

        with (
            patch.object(upgrades, "STEPS", (upgrades.initialize, interrupt)),
            self.assertRaises(OSError),
        ):
            Store(s)
        with closing(sqlite3.connect(s.database)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertIsNone(
                db.execute(
                    "SELECT name FROM sqlite_master WHERE name='workspace'"
                ).fetchone()
            )
        rollback = next((cfg.root / "backups").iterdir())
        self.assertEqual(check(rollback, "sam")["version"], 1)
        current = Store(s)
        self.assertEqual(current.settings()["mode"], "Teacher")
        self.assertEqual(Store(s).saved("msg")[1], "answer")
        restored = self.root / "reverted"
        restore(rollback, restored, "sam")
        with closing(sqlite3.connect(restored / "chronicle.sqlite3")) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertEqual(
                db.execute("SELECT * FROM turns").fetchone(),
                ("thread", "msg", "ask", "answer"),
            )
        snap = self.root / "snapshot"
        with closing(sqlite3.connect(s.database)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            current.save("msg2", "new", "value")
            backup(s, snap)
        recovered = self.root / "current"
        restore(snap, recovered, "sam")
        self.assertEqual(
            Store(local_session(Settings(root=recovered), "thread")).saved("msg2")[1],
            "value",
        )
        self.assertEqual(inventory(recovered), inventory(snap))
        with self.assertRaises(PermissionError):
            check(snap, "someone")
        (snap / "owner.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            check(snap, "sam")
