"""Offline comparison of exact ranking and Chronicle's persistent search path."""

import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

from src.evaluation.benchmark_index import ms, peak_rss
from src.evaluation.calibrate import CALIBRATION, CHECK
from src.evaluation.dataset import digest
from src.core.config import Settings
from src.retrieval.documents import CUTOFF, TOP_K, Documents
from src.core.identity import local_session
from src.core.service import exclusive
from src.retrieval.vectors import Index, owned

SETS = {"calibration": CALIBRATION, "check": CHECK}
REPEATS = 3


def open_libraries(root, backend, stack):
    cfg = Settings(root=root, rerank=False)
    stack.enter_context(exclusive(root))
    libs = {
        name: Documents(local_session(cfg, name), reference=backend == "exact")
        for name in SETS
    }
    if backend == "chroma":
        index = stack.enter_context(owned(next(iter(libs.values())).store))
        if index.failed:
            raise RuntimeError("Persistent index unavailable")
    return libs


def summary(values):
    p50, p95 = ms(values)
    return {"n": len(values), "p50_ms": p50, "p95_ms": p95}


def query(libs, backend):
    samples = []
    answers = []
    signatures = []
    for name, (_, questions) in SETS.items():
        lib = libs[name]
        signatures.extend(sha256(row["embeddings"]).hexdigest() for row in lib.rows())
        for question, _ in questions:
            start = perf_counter()
            hits = lib.search(question, k=TOP_K, cutoff=CUTOFF)
            samples.append(perf_counter() - start)
            if backend == "chroma" and (
                lib.trace["retriever_calls"] != 1 or lib.trace["chroma_queries"] < 1
            ):
                raise RuntimeError("Missing deployed query")
            if any(not h["source"].startswith(name + "-") for h in hits):
                raise RuntimeError("Wrong conversation")
            answers.append(
                [int(h["source"].split("-")[-1].split(".")[0]) for h in hits]
            )
    return samples, answers, digest(signatures)


def worker():
    # Only the parent selects paths inside its new disposable directory.
    root, backend, stage = json.load(sys.stdin)
    root = Path(root).resolve()
    with ExitStack() as stack:
        if stage == "restart" and backend == "chroma":
            # A successful query must use the on-disk collection as written.
            for method in ("put", "rebuild"):
                stack.enter_context(
                    patch.object(
                        Index,
                        method,
                        side_effect=RuntimeError("Unexpected vector write"),
                    )
                )
        started = perf_counter()
        libs = open_libraries(root, backend, stack)
        opened = perf_counter() - started
        if stage == "build":
            before = perf_counter()
            next(iter(libs.values())).vectors(["initialize encoder"])
            model = perf_counter() - before
            additions = []
            replacements = []
            for scope, (files, _) in SETS.items():
                lib = libs[scope]
                for i, text in enumerate(files):
                    path = root.parent / f"{scope}-{i}.txt"
                    for rev in range(2):
                        path.write_text(
                            ("Draft. " if rev == 0 else "") + text, encoding="utf8"
                        )
                        start = perf_counter()
                        if rev == 0:
                            result = lib.add(path, path.name)
                            additions.append(perf_counter() - start)
                        else:
                            result = lib.add(
                                path,
                                path.name,
                                replace=path.name,
                                expected=result["version"],
                            )
                            replacements.append(perf_counter() - start)
                        if result["status"] != "indexed":
                            raise RuntimeError("Ingestion failed")
            result = {
                "open_ms": round(opened * 1000, 3),
                "encoder_ms": round(model * 1000, 3),
                "insert": summary(additions),
                "replace": summary(replacements),
            }
        else:
            samples, answers, signature = query(libs, backend)
            warm = []
            for _ in range(REPEATS):
                times, actual, checksum = query(libs, backend)
                if answers != actual or checksum != signature:
                    raise RuntimeError("Unstable search results")
                warm.extend(times)
            result = {
                "reopen_ms": round(opened * 1000, 3),
                "first_query_ms": round(samples[0] * 1000, 3),
                "warm": summary(warm),
                "answers": answers,
                "signature": signature,
            }
    result["peak_process_bytes"] = peak_rss()
    result["workspace_bytes"] = sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file()
    )
    print(json.dumps(result))


def evaluate(answers):
    gold = [labels for _, cases in SETS.values() for _, labels in cases]
    pos = []
    misses = []
    for labels, found in zip(gold, answers, strict=True):
        if labels:
            pos.append(len(set(labels) & set(found)) / len(labels))
        else:
            misses.append(bool(found))
    return {
        "recall_at_3": round(sum(pos) / len(pos), 4),
        "positive_questions": len(pos),
        "no_answer_errors": [sum(misses), len(misses)],
    }


def trace_trial(client, app, base):
    """One genuine adapter request to a local HTTP fixture, with cached retrieval."""
    from uuid import uuid4

    from src.tests.test_llm import Adapter, completion

    harness = Adapter()
    try:
        harness.setUp()
        fact = "Harbor has nine boats."
        harness.results.append(completion(fact))
        response = client.post(
            base + "documents",
            content=fact.encode(),
            headers={
                "Content-Type": "application/octet-stream",
                "X-Document-Name": "harbor.txt",
            },
            timeout=90,
        )
        response.raise_for_status()
        live = response.json()["version"]
        op = uuid4().hex
        turn = client.post(
            base + "turns", json={"operation": op, "prompt": "/ask " + fact}, timeout=90
        )
        turn.raise_for_status()
        row = turn.json()
        path = row["routing"]
        attempts = [entry[0] for entry in harness.incoming]
        if (
            attempts != ["/api/chat"]
            or path["provider"] != "ChatOllama"
            or (
                path["retriever_calls"],
                path["chroma_queries"],
                path["generation_calls"],
            )
            != (1, 1, 1)
            or row.get("citations") != [live + ".0"]
            or row.get("support") != "supported"
            or fact not in row["answer"]
            or row["status"] != "ok"
            or row["operation"] != op
        ):
            raise RuntimeError("Incomplete trace")
        receipt = client.get("operations/" + op).raise_for_status().json()
        if receipt["work_id"] != row["work_id"] or receipt["answer"] != row["answer"]:
            raise RuntimeError("Receipt mismatch")
        action = next(
            r for r in reversed(app.backend.gate.recent) if r["action"] == "turns"
        )
        if action["decision"] != "allowed" or action["status"] != 200:
            raise RuntimeError("Permission record unavailable")
        return {
            "request": "synthetic-01",
            "model": "scripted loopback HTTP",
            "policy": action["decision"],
            "retrieval": "BaseRetriever / MiniLM / Chroma",
            "route": path,
            "status": row["status"],
            "receipt_matches": True,
            "citation": "current version, passage 1",
        }
    finally:
        harness.doCleanups()


def api_cost(samples=12):
    import secrets
    from uuid import uuid4

    from src.agent.runtime import MemoryAgent
    from src.core.identity import initialize
    from src.tests.test_backend import serve

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Settings(root=Path(tmp) / "workspace", online=False, model="test")
        password = secrets.token_urlsafe(20)
        initialize(cfg, "bench", password)
        with exclusive(cfg.root), serve(cfg) as (client, app):
            access = (
                client.post(
                    "sessions", json={"username": "bench", "password": password}
                )
                .raise_for_status()
                .json()
            )
            client.headers["Authorization"] = "Bearer " + access["token"]
            base = (
                "threads/"
                + client.post("threads", json={}).raise_for_status().json()["id"]
                + "/"
            )
            local = MemoryAgent(local_session(cfg, "control"))
            session = []
            direct = []
            route = []
            for _ in range(samples + 1):
                start = perf_counter()
                client.get("ready").raise_for_status()
                session.append(perf_counter() - start)
                start = perf_counter()
                one = local.chat("/calc sqrt(81)")
                direct.append(perf_counter() - start)
                start = perf_counter()
                two = (
                    client.post(
                        base + "turns",
                        json={"operation": uuid4().hex, "prompt": "/calc sqrt(81)"},
                    )
                    .raise_for_status()
                    .json()
                )
                route.append(perf_counter() - start)
                if (
                    one["answer"] != "9.0"
                    or two["answer"] != "9.0"
                    or two["routing"]["generation_calls"]
                ):
                    raise RuntimeError("Invalid generation-free baseline")
            return {
                "trace": trace_trial(client, app, base),
                "loopback_ready": summary(session[1:]),
                "controller_calc": summary(direct[1:]),
                "api_calc": summary(route[1:]),
                "paired_difference": summary(
                    [a - b for a, b in zip(route[1:], direct[1:])]
                ),
            }


def compare():
    results = {}
    ranked = {}
    with tempfile.TemporaryDirectory() as temp:
        for backend in ("exact", "chroma"):
            root = Path(temp) / backend
            root.mkdir()
            (root / "owner.json").write_text('{"owner":"bench"}', encoding="utf8")
            data = {}
            for stage in ("build", "restart"):
                start = perf_counter()
                child = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "from src.tests.guard.sitecustomize import install;install();from src.evaluation.deployed import worker;worker()",
                    ],
                    input=json.dumps([str(root), backend, stage]),
                    text=True,
                    check=False,
                    capture_output=True,
                    timeout=300,
                    env=dict(
                        os.environ,
                        HF_HUB_OFFLINE="1",
                        CHRONICLE_ONLINE="0",
                        ANONYMIZED_TELEMETRY="False",
                        DO_NOT_TRACK="1",
                    ),
                )
                if child.returncode:
                    raise RuntimeError(
                        backend
                        + " "
                        + stage
                        + " failed. Check the local cache and dependencies."
                    )
                data[stage] = json.loads(child.stdout)
                data[stage]["process_total_ms"] = round(
                    (perf_counter() - start) * 1000, 3
                )
            ranked[backend] = data["restart"].pop("answers")
            results[backend] = dict(**data, quality=evaluate(ranked[backend]))
    if (
        results["exact"]["restart"]["signature"]
        != results["chroma"]["restart"]["signature"]
    ):
        raise RuntimeError("Stored embedding mismatch")
    pairs = list(zip(ranked["exact"], ranked["chroma"], strict=True))
    return {
        "version": "persistent-1",
        "data": digest(SETS),
        "k": TOP_K,
        "cutoff": CUTOFF,
        "packages": {
            name: version(name)
            for name in (
                "chromadb",
                "langchain-core",
                "langchain-ollama",
                "Django",
                "chainlit",
                "numpy",
                "onnxruntime",
            )
        },
        "trials": len(pairs),
        "documents": sum(len(files) for files, _ in SETS.values()),
        "scopes": len(SETS),
        "ranked_agreement": [sum(x == y for x, y in pairs), len(pairs)],
        "failures": 0,
        "results": results,
        "api": api_cost(),
    }


def main():
    try:
        print(json.dumps(compare(), indent=2))
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.TimeoutExpired,
        KeyError,
        httpx.HTTPError,
        StopIteration,
    ):
        print(
            json.dumps(
                {"version": "persistent-1", "failures": 1, "status": "incomplete"}
            )
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
