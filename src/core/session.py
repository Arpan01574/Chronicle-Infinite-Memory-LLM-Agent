"""Only the authenticated local operator owns a workspace."""

from dataclasses import dataclass, field
from uuid import uuid4
import re
from src.core.config import Settings
from src.core.identity import credentials


@dataclass(frozen=True)
class Session:
    cfg: Settings
    owner: str
    thread: str
    episode: str = field(default_factory=lambda: uuid4().hex, compare=False)

    def __post_init__(self):
        self.check()

    def check(self):
        if (
            self.database.is_symlink()
            or self.cfg.root.is_symlink()
            or self.cfg.root.is_junction()
            or (self.cfg.root / "owner.json").is_symlink()
        ):
            raise PermissionError("Linked workspace")
        if credentials(self.cfg)["owner"] != self.owner:
            raise PermissionError("Workspace owner mismatch")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", self.thread):
            raise ValueError("Invalid conversation identifier")

    def library(self, documents):
        self.check()
        if documents is None or documents.session != self:
            raise PermissionError("No authorized library")
        from src.retrieval.documents import Documents

        if isinstance(documents, Documents) and documents.store.session != self:
            raise PermissionError("Wrong document store")
        return documents

    @property
    def database(self):
        return self.cfg.root / "chronicle.sqlite3"
