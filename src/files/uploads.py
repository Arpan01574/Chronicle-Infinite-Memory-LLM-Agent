"""Keep user text, file selection and ingest status separate."""

from pathlib import Path
from src.retrieval.evidence import Selection
from src.agent import control


def receive_files(session, docs, items, text, stop):
    session.library(docs)
    cfg = session.cfg
    if len(items) > cfg.max_files:
        return [], "", ["Too many files"]
    replacement = text[9:].strip() if text.startswith("/replace ") else None
    if replacement and len(items) != 1:
        return [], "", ["Replace requires one new file"]
    reports = []
    selected = Selection(summary=not text.strip())
    for file in items:
        if stop.is_set():
            return [], "", reports
        if not file.path or not Path(file.path).resolve().is_relative_to(
            (cfg.ui_root / ".files").resolve()
        ):
            reports.append("Attachment unavailable")
            continue
        # A native embedding batch may finish after cancellation. Its copied
        # Work context is checked again inside the transaction before publishing.
        result = control.bounded(
            docs.add, file.path, file.name, replace=replacement, stop=stop
        )
        label = result.get("source", file.name)
        if result["status"] in ("indexed", "duplicate"):
            selected.include(label, result["version"])
        reports.append(
            f"{file.name} — {result['status']} ({result['chunks']} passages) · {label} · {(result['version'] or '')[:12]} · {result['next_action']}"
        )
    if replacement or not selected:
        return [], "", reports
    return (
        selected,
        text.strip() or "Summarize these attached documents individually.",
        reports,
    )
