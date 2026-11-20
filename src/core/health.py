"""Shared local readiness checks. Never install packages, migrate or generate here."""

from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
import json
import os
import re
import sqlite3
import tempfile

from src.core.config import EMBEDDING_FILES, OLLAMA, PROJECT


class Unavailable(RuntimeError):
    """Only explicit operator guidance is displayed to the user."""


class ModelUnavailable(Unavailable):
    """Keep transport, availability and configuration failures distinct."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def dependencies():
    mismatches = []
    for line in (PROJECT / "requirements.txt").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            if version(name) == expected:
                continue
        except PackageNotFoundError:
            pass
        mismatches.append(name)
    if mismatches:
        raise Unavailable(
            "Install requirements.txt. Missing or mismatched: " + ", ".join(mismatches)
        )


def owner(cfg):
    if not (cfg.root / "owner.json").is_file():
        raise Unavailable("Run app.py to create the local workspace.")
    try:
        value = json.loads((cfg.root / "owner.json").read_text(encoding="utf8"))
        if (
            isinstance(value, dict)
            and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{1,48}", value.get("owner", ""))
            and (
                (value.get("desktop") is True and "hash" not in value)
                or (
                    "desktop" not in value
                    and re.fullmatch(
                        r"\$2[aby]\$(?:0[4-9]|[12][0-9]|3[01])\$[./0-9A-Za-z]{53}",
                        value.get("hash", ""),
                    )
                )
            )
            and re.fullmatch("[a-zA-Z0-9_-]{43,}", value.get("secret", ""))
        ):
            return value
    except (ValueError, TypeError, OSError):
        pass
    raise Unavailable(
        "Owner configuration is invalid. Restore the original owner file."
    )


def database(cfg):
    """Return whether an existing database was checked, without creating one."""
    db = cfg.root / "chronicle.sqlite3"
    if not cfg.root.is_dir() or not os.access(cfg.root, os.W_OK):
        raise Unavailable("Select an initialized writable workspace.")
    if db.is_symlink():
        raise Unavailable("Check the database location.")
    if not db.exists():
        # Probe permissions without provisioning or touching any existing user file.
        with tempfile.TemporaryFile(dir=cfg.root):
            return False
    if not db.is_file():
        raise Unavailable("Check the database location.")
    with closing(sqlite3.connect(db.as_uri() + "?mode=rw", uri=True, timeout=1)) as con:
        from src.storage.upgrades import validate

        try:
            validate(con)
        except RuntimeError as error:
            raise Unavailable(str(error)) from None
        con.execute("BEGIN IMMEDIATE")
        con.rollback()
    return True


def model_identity(cfg):
    import httpx
    from src.agent import control

    try:
        with httpx.Client(
            base_url=OLLAMA,
            timeout=control.remaining(5),
            trust_env=False,
            follow_redirects=False,
        ) as client:
            tags = client.get("/api/tags").raise_for_status().json()["models"]
            current = next((row for row in tags if row["name"] == cfg.model), None)
            if not current or not current.get("digest"):
                raise ModelUnavailable(
                    "Install the configured local model with Ollama.", "missing_model"
                )
            control.check()
            info = (
                client.post("/api/show", json={"model": cfg.model})
                .raise_for_status()
                .json()
            )
            limits = [
                value
                for key, value in info["model_info"].items()
                if key.endswith(".context_length")
            ]
            if (
                info.get("remote_model")
                or info.get("remote_host")
                or current.get("remote_model")
                or current.get("remote_host")
            ):
                raise ModelUnavailable(
                    "Select an installed local model. Remote models are disabled.",
                    "denied",
                )
            if not limits or cfg.context > max(limits) or cfg.context < 2048:
                raise ModelUnavailable(
                    "Choose a local model and supported context of at least 2048 tokens.",
                    "invalid",
                )
            control.check()
            server = client.get("/api/version").raise_for_status().json()["version"]
            return dict(model_digest=current["digest"], server=server)
    except httpx.TimeoutException:
        raise ModelUnavailable("Local model service timed out.", "timeout") from None
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise ModelUnavailable(
            "Ollama unavailable or incompatible. Check the local service.", "offline"
        ) from None


def embeddings(cfg):
    if not all((cfg.embedding / n).is_file() for n in EMBEDDING_FILES):
        raise Unavailable(
            "Missing embedding files. Prepare the cache separately with python app.py prepare."
        )
    from src.retrieval.documents import DIM, encoder
    import numpy as np

    vector = np.asarray(encoder(cfg.embedding)(["Chronicle offline readiness check"]))
    if (
        vector.shape != (1, DIM)
        or not np.isfinite(vector).all()
        or np.linalg.norm(vector) < 1e-7
    ):
        raise Unavailable("Invalid local embedding output. Check the cache version.")


def pdf():
    from src.files.pdf import render

    if not render("Check", "Chronicle test")["content"].startswith(b"%PDF"):
        raise Unavailable("Check ReportLab and CHRONICLE_FONT.")


def checks(cfg):
    from src.retrieval import reranking

    return {
        "Dependencies": dependencies,
        "Owner": lambda: owner(cfg),
        "Database": lambda: database(cfg),
        "Local model": lambda: model_identity(cfg),
        "Embeddings": lambda: embeddings(cfg),
        **({"Cross-encoder": reranking.probe} if cfg.rerank else {}),
        "PDF": pdf,
    }


def doctor(cfg):
    failed = False
    for label, probe in checks(cfg).items():
        try:
            checked = probe()
        except Unavailable as error:
            print(label, "-", str(error))
            failed = True
        except Exception:
            # Dependency errors can contain paths, URLs, untrusted text or credentials.
            print(label, "- unable to verify. Check the local installation and access.")
            failed = True
        else:
            if label == "Database" and checked is False:
                print(
                    label, "- workspace writable, database will be created on first use"
                )
            else:
                print(label, "- ready")
    return int(failed)
