"""Execution-only child process. Receives synthetic documents and questions via stdin."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from src.agent.runtime import MemoryAgent, plain_request
from src.core.config import Settings
from src.retrieval.documents import CUTOFF, TOP_K, Documents
from src.retrieval.evidence import intent
from src.retrieval.indexing import CONTRACT
from src.core.service import exclusive
from src.core.session import Session
from src.retrieval.vectors import owned


def fingerprint(text):
    return sha256(text.encode("utf8")).hexdigest()


def inventory(docs):
    """Bind every passage, including overlaps, to the bytes actually indexed."""
    files = []
    with docs.store.transaction(read_only=True) as db:
        rows = db.execute(
            """SELECT name,source_id,version,original,digest,chunks FROM documents
               WHERE thread=? ORDER BY name""",
            (docs.session.thread,),
        )
        for row in rows:
            body = row["original"].decode("utf8")
            if fingerprint(body) != row["digest"]:
                raise ValueError("Changed source bytes")
            spans = []
            start = 0
            for chunk in json.loads(row["chunks"]):
                text = chunk["text"]
                # Plain text fixtures have one page and overlapping windows.
                start = body.index(text, start)
                spans.append(
                    [chunk["page"], start, start + len(text), fingerprint(text)]
                )
                start += max(1, len(text) - 50)
            files.append(
                dict(
                    name=row["name"],
                    source_id=row["source_id"],
                    version=row["version"],
                    sha256=row["digest"],
                    spans=spans,
                )
            )
    return files


@contextmanager
def library(root, owner, model=None):
    # This frozen retrieval study compares cosine positions to an exact index.
    cfg = Settings(
        root=root, online=False, rerank=False, **({"model": model} if model else {})
    )
    with exclusive(root):
        owner_path = root / "owner.json"
        if not owner_path.exists():
            owner_path.write_text(json.dumps({"owner": owner}), encoding="utf8")
        docs = Documents(Session(cfg, owner, "probe"))
        with owned(docs.store) as index:
            if index.failed:
                raise RuntimeError("Index unavailable")
            yield docs


def put(docs, i, text, previous=None):
    name = f"source-{i:04d}.txt"
    path = docs.session.cfg.root / name
    path.write_bytes(text.encode("utf8"))
    result = docs.add(path, name, replace=name if previous else None, expected=previous)
    if result["status"] != "indexed":
        raise RuntimeError("Index fixture failed: " + result["status"])
    return result["version"]


def observe(docs, prompt, *, live=False, reset=True, mid=None, timeout=150):
    """Drive the production prompt packer. The fixture reader makes no claims."""
    if reset:
        docs.store.clear()
    initial = intent(plain_request(prompt))

    def request(messages):
        if not docs.searches:
            offset = 0
        else:
            offset = docs.trace.get("next_offset")
            # Pinned selections have no follow-up search grant. The fixture
            # reader must respect the same tool set as the live model.
            if docs.trace["allowed"] or offset is None or len(docs.searches) >= 3:
                return '{"claims":[]}'
        return json.dumps(
            {
                "tool": "search_knowledge_base",
                "args": {"query": initial.query, "offset": str(offset)},
            }
        )

    agent = MemoryAgent(docs.session, None if live else request, documents=docs)
    # Observe arguments only inside the synthetic worker. Product receipts keep
    # argument text out of history and logs.
    observed = []
    dispatch = agent.tools.run_tool
    edit = agent.store.change

    def record_tool(name, args, **kwargs):
        observed.append((name, dict(args)))
        return dispatch(name, args, **kwargs)

    def record_edit(field, value, operation, **kwargs):
        observed.append(
            ("update_core_memory", dict(field=field, value=value, operation=operation))
        )
        return edit(field, value, operation, **kwargs)

    agent.tools.run_tool = record_tool
    agent.store.change = record_edit
    start = perf_counter()
    docs.searches = []
    out = agent.chat(prompt, mid=mid, timeout=timeout)
    elapsed = (perf_counter() - start) * 1000
    actions = [dict(action) for action in out.get("actions", [])]
    for action in actions:
        if observed and action["tool"] == observed[0][0]:
            action["args"] = observed.pop(0)[1]
    route = out.get("routing", {})
    calls = []
    for n, trace in enumerate(docs.searches):
        if trace.get("automatic"):
            caller = "automatic"
        elif n == 0 and initial.grounded:
            caller = "explicit"
        else:
            caller = "model" if live else "scripted-tool"
        calls.append(dict(trace, caller=caller, score_unit="cosine_similarity"))
    return dict(
        status=out["status"],
        answer=out.get("answer", ""),
        support=out.get("support"),
        actions=actions,
        usage=out.get("usage", {}),
        state=agent.store.profile(),
        ms=round(elapsed, 3),
        routing=route,
        diagnostics=out.get("diagnostics", {}),
        calls=calls,
        visible=[r["id"] for r in out.get("evidence", [])],
        citations=out.get("citations", []),
    )


def prepare(root, files, previous, foreign):
    history = []
    if foreign:
        with library(root / "separate", "other") as unrelated:
            put(unrelated, 0, foreign)
            foreign_id = inventory(unrelated)[0]["version"]
    else:
        foreign_id = None
    with library(root / "subject", "reader") as docs:
        for i, content in enumerate(files):
            version = None
            if str(i) in previous:
                older, prompt = previous[str(i)]
                version = put(docs, i, older)
                history.append(
                    dict(files=inventory(docs), observation=observe(docs, prompt))
                )
            put(docs, i, content, version)
        return dict(
            pid=os.getpid(), files=inventory(docs), history=history, foreign=foreign_id
        )


def run(payload):
    mids = payload.pop("operations", None)
    remaining = payload.pop("remaining", None)
    deadline = None if remaining is None else perf_counter() + remaining
    if set(payload) != {"files", "questions", "mode", "model", "previous", "foreign"}:
        raise ValueError("Unexpected evaluation inputs")
    mode = payload["mode"]
    if mode not in ("stages", "live", "retrieval"):
        raise ValueError("Invalid execution mode")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        args = (root, payload["files"], payload["previous"], payload["foreign"])
        if mode == "stages":
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                snapshot = pool.submit(prepare, *args).result()
        else:
            snapshot = prepare(*args)
        with library(root / "subject", "reader", payload["model"]) as docs:
            actual = inventory(docs)
            if actual != snapshot["files"]:
                raise ValueError("Index changed on restart")
            rows = []
            for prompt, mid in zip(
                payload["questions"],
                mids or [None] * len(payload["questions"]),
                strict=True,
            ):
                timeout = (
                    150 if deadline is None else min(150, deadline - perf_counter())
                )
                if timeout <= 0:
                    raise TimeoutError("Budget exhausted before turn")
                rows.append(
                    observe(
                        docs,
                        prompt,
                        live=mode == "live",
                        reset=mode != "live",
                        mid=mid,
                        timeout=timeout,
                    )
                )
            return dict(
                files=actual,
                restarted=snapshot["pid"] != os.getpid(),
                history=snapshot["history"],
                foreign=snapshot["foreign"],
                engine="langchain-chroma",
                embedding=CONTRACT,
                k=TOP_K,
                cutoff=CUTOFF,
                context=docs.session.cfg.context,
                rows=rows,
            )


if __name__ == "__main__":
    result = run(json.load(sys.stdin))
    if (
        "src.evaluation.dataset" in sys.modules
        or "src.evaluation.metrics" in sys.modules
    ):
        raise RuntimeError("Scorer imported by execution process")
    print(json.dumps(result, allow_nan=False))
