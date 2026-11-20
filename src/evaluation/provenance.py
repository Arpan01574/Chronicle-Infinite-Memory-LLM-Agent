"""Reviewable release inventory and separate source and execution identities."""

from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import platform
import re
import shutil

from src.evaluation.dataset import digest
from src.core import config


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def distributable(key):
    """Limit the review list to project locations, even after accidental additions."""
    if "/" not in key:
        return key in {
            ".env.example",
            ".gitignore",
            ".gitattributes",
            "app.py",
            "readme.md",
            "requirements.txt",
            "pyproject.toml",
        }
    if key in {
        "src/ui/chainlit.md",
        "src/tests/release-files.txt",
        "samples/stargazing-night.txt",
    }:
        return True
    folder, relative = key.split("/", 1)
    if folder == ".github":
        return relative.startswith("workflows/") and relative.endswith(
            (".yml", ".yaml")
        )
    if key == "src/evaluation/prompt.py" or key.startswith("src/evaluation/results/"):
        return False
    if any(
        part.startswith(".") or part == "__pycache__" for part in relative.split("/")
    ):
        return False
    if key.startswith("src/ui/assets/"):
        return key.endswith((".svg", ".js", ".css"))
    if key.startswith("src/evaluation/fixtures/"):
        return key.endswith((".py", ".json", ".jsonl"))
    if key.startswith(("src/evaluation/", "src/tests/")):
        return key.endswith(".py")
    suffixes = {
        "src": (".py", ".toml", ".sql"),
        "samples": (".md", ".pdf"),
        "docs": (
            ".md",
            ".png",
            ".webp",
            ".svg",
            ".vtt",
            ".html",
            ".mp4",
            ".js",
            ".css",
        ),
    }
    return relative.endswith(suffixes.get(folder, ()))


def files(root, *, documentation=True):
    root = root.resolve()
    manifest = root / "src/tests/release-files.txt"
    if manifest.resolve() != manifest or manifest.is_symlink():
        raise ValueError("Unexpected manifest path")
    names = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        name = line.strip()
        if name == "# Documentation" and not documentation:
            break
        if not name or name.startswith("#"):
            continue
        key = name.casefold()
        path = root / name
        if (
            not re.fullmatch(r"[\w./-]+", name)
            or key in names
            or not distributable(key)
            or path.resolve() != path
            or not path.is_relative_to(root)
            or path.relative_to(root).as_posix() != name
            or ".." in path.parts
            or not path.is_file()
        ):
            raise ValueError(f"Invalid release entry on line {len(names) + 1}")
        names.add(key)
        yield name, path


def revision(root):
    return digest(
        {name: fingerprint(path) for name, path in files(root, documentation=False)}
    )


def export(destination, *, documentation=True):
    paths = list(files(config.PROJECT, documentation=documentation))
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in paths:
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    return len(paths)


def runtime(model, mode):
    from src.retrieval.documents import CUTOFF, MODEL, TOP_K

    packages = {}
    for name in (
        "httpx",
        "numpy",
        "chromadb",
        "onnxruntime",
        "tokenizers",
        "pypdf",
        "reportlab",
        "chainlit",
        "starlette",
        "fastapi",
        "Django",
        "uvicorn",
        "bcrypt",
        "langchain-core",
        "langchain-ollama",
        "langsmith",
        "ollama",
        "filelock",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cfg = config.Settings()
    result = dict(
        python=platform.python_version(),
        packages=packages,
        model=model,
        backend=mode,
        context=cfg.context,
        pressure=[cfg.target_percent, cfg.warning_percent, cfg.flush_percent],
        provider={
            "offline": "fixture",
            "live": "ChatOllama",
            "retrieval": "scripted-tool",
            "browser": "browser-import",
        }[mode],
        contracts={
            name: fingerprint(config.PROJECT / source)
            for name, source in (
                ("backend", "src/api/backend.py"),
                ("api", "src/api/routes.py"),
                ("api_files", "src/api/api_files.py"),
                ("policy", "src/core/policy.py"),
                ("llm", "src/agent/llm.py"),
                ("vectors", "src/retrieval/vectors.py"),
                ("retriever", "src/retrieval/retriever.py"),
                ("agent", "src/agent/runtime.py"),
                ("literals", "src/agent/literals.py"),
                ("tools", "src/agent/tools.py"),
                ("control", "src/agent/control.py"),
            )
        },
        encoder=MODEL,
        metric="cosine",
        k=TOP_K,
        cutoff=CUTOFF,
    )
    if mode in {"live", "retrieval"}:
        from src.retrieval.indexing import validate_cache

        validate_cache(cfg.embedding)
        result["encoder_files"] = {
            name: fingerprint(config.CACHE / name) for name in config.EMBEDDING_FILES
        }
    if mode == "live":
        from src.core.health import model_identity

        result.update(model_identity(config.Settings(model=model)))
    return result
