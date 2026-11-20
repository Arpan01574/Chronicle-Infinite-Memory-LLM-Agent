"""Configuration has no import-time filesystem or network effects."""

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MODEL = "hermes3:8b"
EMBEDDING_FILES = (
    "config.json",
    "model.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
CACHE = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"


def windows_user_home():
    """An already-open editor may predate the saved Windows user setting."""
    if os.name != "nt":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, kind = winreg.QueryValueEx(key, "CHRONICLE_HOME")
    except FileNotFoundError:
        return None
    if kind == winreg.REG_EXPAND_SZ:
        value = winreg.ExpandEnvironmentStrings(value)
    elif kind != winreg.REG_SZ:
        raise ValueError("Set CHRONICLE_HOME to an absolute folder path.")
    return value


def home():
    value = os.environ.get("CHRONICLE_HOME")
    if value is None:
        value = windows_user_home()
    if value is not None:
        return Path(value).expanduser()
    return Path.home() / ".chronicle"


@dataclass(frozen=True)
class Settings:
    root: Path = field(default_factory=home)
    model: str = field(
        default_factory=lambda: os.getenv("CHRONICLE_MODEL", DEFAULT_MODEL)
    )
    port: int = field(default_factory=lambda: int(os.getenv("CHRONICLE_PORT", "8020")))
    online: bool = field(default_factory=lambda: os.getenv("CHRONICLE_ONLINE") == "1")
    rerank: bool = field(
        default_factory=lambda: os.getenv("CHRONICLE_RERANK", "1") == "1"
    )
    context: int = field(
        default_factory=lambda: int(os.getenv("CHRONICLE_CONTEXT", "4096"))
    )
    max_bytes: int = 5 * 1024 * 1024
    max_files: int = 5
    embedding: Path = CACHE
    warning_percent: int = field(
        default_factory=lambda: int(os.getenv("CHRONICLE_WARNING_PERCENT", "70"))
    )
    flush_percent: int = field(
        default_factory=lambda: int(os.getenv("CHRONICLE_FLUSH_PERCENT", "90"))
    )
    target_percent: int = field(
        default_factory=lambda: int(os.getenv("CHRONICLE_TARGET_PERCENT", "50"))
    )

    def __post_init__(self):
        if not (
            0 < self.target_percent < self.warning_percent < self.flush_percent <= 100
        ):
            raise ValueError("Choose increasing target, warning and flush percentages")
        if not self.root.is_absolute() or self.root.resolve().is_relative_to(PROJECT):
            raise ValueError("Use an absolute CHRONICLE_HOME outside the source tree")
        if (
            not self.model
            or self.model != self.model.strip()
            or self.model.casefold().endswith((":cloud", "-cloud"))
        ):
            raise ValueError("Select an installed local model")
        if not (0 < self.port < 65536 and 2048 <= self.context <= 32768):
            raise ValueError("Invalid port or context size")
        if os.getenv("CHRONICLE_ONLINE", "0") not in ("0", "1"):
            raise ValueError("CHRONICLE_ONLINE must be 0 or 1")
        if os.getenv("CHRONICLE_RERANK", "1") not in ("0", "1"):
            raise ValueError("CHRONICLE_RERANK must be 0 or 1")

    @property
    def ui_root(self):
        return self.root / "runtime" / f"ui-{self.port}"

    @property
    def runs(self):
        return self.root / "evaluations"

    def require(self):
        if not (self.root / "owner.json").is_file():
            raise RuntimeError("Run app.py once to initialize the local workspace.")
