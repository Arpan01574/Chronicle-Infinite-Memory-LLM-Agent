"""A workspace is controlled by a single local OS operator."""

from getpass import getpass
import json
import os
import re
import secrets
import bcrypt


def credentials(cfg):
    cfg.require()
    return json.loads((cfg.root / "owner.json").read_text(encoding="utf8"))


def initialize(cfg, owner=None, password=None):
    if owner is None:
        owner = input("Local username: ").strip()
    if password is None:
        password = getpass("New local password (12+ characters): ")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{1,48}", owner):
        raise ValueError(
            "Start with a letter. Use 2–49 characters from A–Z, a–z, 0–9, _ or -."
        )
    if not 12 <= len(password.encode()) <= 72:
        raise ValueError("The password must be 12–72 bytes in UTF-8.")
    _create(
        cfg,
        owner=owner,
        hash=bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode(),
    )


def initialize_desktop(cfg):
    _create(cfg, owner="local", desktop=True)


def _create(cfg, **record):
    cfg.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    record["secret"] = secrets.token_urlsafe(48)
    path = cfg.root / "owner.json"
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as out:
        json.dump(record, out)


def local_session(cfg, thread):
    """The command-line process runs as the trusted OS operator."""
    from src.core.session import Session

    return Session(cfg, credentials(cfg)["owner"], thread)


def authenticate(cfg, username, password):
    record = credentials(cfg)
    if "hash" not in record:
        return False
    if not isinstance(password, str) or not 1 <= len(password.encode()) <= 72:
        return False
    valid = bcrypt.checkpw(password.encode(), record["hash"].encode())
    return valid and username == record["owner"]
