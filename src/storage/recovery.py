"""Back up, verify and restore a private Chronicle SQLite workspace."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from uuid import uuid4

from src.core.config import Settings
from src.core.identity import local_session

CURRENT = ("chronicle.sqlite3", "owner.json")


def plain(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError("Linked snapshot paths are unsupported")
    return path


def directory(path):
    path = plain(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Expected a directory")
    return path


def disjoint(a, b):
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("Select disjoint locations")


def inventory(root):
    root = directory(root)
    files = {}

    for name in CURRENT:
        path = plain(root / name)
        if not path.is_file():
            raise ValueError("Missing snapshot file")
        with path.open("rb") as stream:
            files[name] = [
                path.stat().st_size,
                file_digest(stream, "sha256").hexdigest(),
            ]
    return files


def connection(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5))


def database_check(path, owner):
    with connection(path) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Failed SQLite integrity check")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version and {r[0] for r in db.execute("SELECT id FROM users")} != {owner}:
            raise PermissionError("Backup owner mismatch")
        if db.execute("SELECT 1 FROM profile WHERE owner<>?", (owner,)).fetchone():
            raise PermissionError("Backup profile mismatch")
        return version


def check(folder, owner):
    folder = directory(folder)
    saved = json.loads(plain(folder / "manifest.json").read_bytes())
    if saved.get("owner") != owner:
        raise PermissionError("Wrong snapshot owner")
    if saved.get("format") != "sqlite-v1":
        raise ValueError("Unknown snapshot format")
    if saved["files"].keys() != set(CURRENT) or inventory(folder) != saved["files"]:
        raise ValueError("Snapshot failed verification")
    if json.loads((folder / "owner.json").read_bytes()).get("owner") != owner:
        raise ValueError("Invalid account snapshot")
    if saved["version"] != database_check(folder / "chronicle.sqlite3", owner):
        raise ValueError("Snapshot schema mismatch")
    return saved


def space(parent, size):
    if shutil.disk_usage(parent).free < size + 65536:
        raise OSError("Insufficient space")


def fresh(path):
    parent = directory(path.parent)
    target = parent / path.name
    if plain(target).exists() or path.name in {"", ".", ".."}:
        raise FileExistsError("Select a new destination")
    return target


def publish(stage, final, report):
    (stage / "manifest.json").write_text(json.dumps(report), encoding="utf8")
    if check(stage, report["owner"]) != report:
        raise ValueError("Invalid staged copy")
    stage.rename(fresh(final))
    return report


def copy_files(source, stage, files):
    for name in files:
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plain(source / name), path)


def backup(session, final=None):
    root = directory(session.cfg.root)
    if local_session(session.cfg, "backup").owner != session.owner:
        raise PermissionError("Wrong workspace")
    source = plain(session.database)
    account = plain(root / "owner.json")
    if final is None:
        saved = plain(root / "backups")
        saved.mkdir(mode=0o700, exist_ok=True)
        final = saved / uuid4().hex
    else:
        disjoint(root, final.resolve())
    final = fresh(final)
    with connection(source) as db:
        db.execute("BEGIN")
        space(
            final.parent,
            db.execute("PRAGMA page_count").fetchone()[0]
            * db.execute("PRAGMA page_size").fetchone()[0]
            + account.stat().st_size,
        )
        with tempfile.TemporaryDirectory(dir=final.parent) as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir(mode=0o700)
            out = stage / "chronicle.sqlite3"
            with closing(sqlite3.connect(out)) as dest:
                db.backup(dest)
                dest.execute("PRAGMA journal_mode=DELETE")
            shutil.copy2(account, stage / "owner.json")
            report = dict(
                format="sqlite-v1",
                owner=session.owner,
                files=inventory(stage),
                version=database_check(out, session.owner),
            )
            return publish(stage, final, report)


def restore(snapshot, destination, owner):
    snapshot = directory(snapshot)
    destination = fresh(destination)
    disjoint(snapshot, destination)
    report = check(snapshot, owner)
    files = report["files"]
    space(destination.parent, sum(v[0] for v in files.values()))
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "restored"
        stage.mkdir(mode=0o700)
        copy_files(snapshot, stage, files)
        if inventory(stage) != files or check(snapshot, owner) != report:
            raise ValueError("Restore failed")
        stage.rename(fresh(destination))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("backup", "verify", "restore"):
        sub = commands.add_parser(name)
        sub.add_argument("source", type=Path)
        sub.add_argument("--owner", required=True)
        if name != "verify":
            sub.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    from src.core.service import exclusive

    if args.command == "restore":
        # The destination must be absent and is published only when complete.
        fresh(args.destination)
        with exclusive(directory(args.source)):
            report = restore(args.source, args.destination, args.owner)
    elif args.command == "verify":
        report = check(args.source, args.owner)
    else:
        with exclusive(directory(args.source)):
            session = local_session(Settings(root=args.source), "backup")
            if session.owner != args.owner:
                raise PermissionError("Wrong account")
            report = backup(session, args.destination)
    print(args.command, "complete,", len(report["files"]), "files verified")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        RuntimeError,
        OSError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AttributeError,
    ):
        sys.exit(
            "Recovery failed. Check owner, source integrity, free space and destination."
        )
