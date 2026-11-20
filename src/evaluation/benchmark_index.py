"""Legacy ephemeral comparison. Use python -m src.evaluation.deployed for persistent search."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from uuid import uuid4
import json
from pathlib import Path
import tempfile
from threading import Barrier
from time import perf_counter
import tracemalloc
import os
import sys
import subprocess

import numpy as np
from src.core.config import Settings
from src.core.identity import local_session
from src.retrieval.documents import BATCH, DIM, Documents, rank as exact_rank


BENCHMARK_LOCK = Lock()


@lru_cache(maxsize=1)
def ephemeral():
    import chromadb
    from chromadb.config import Settings

    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


def rank(keys, embeddings, q, k, backend, metrics=None):
    if backend == "exact":
        return exact_rank(keys, embeddings, q, k, metrics=metrics)
    if backend != "chroma" or k < 1:
        raise ValueError("Unknown ranking strategy")
    start = perf_counter()
    # A short-lived Chroma collection can never see an obsolete or foreign version.
    with BENCHMARK_LOCK:
        local = ephemeral()
        collection = local.create_collection(
            "library-" + uuid4().hex,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        try:
            for i in range(0, len(keys), BATCH):
                collection.add(
                    ids=keys[i : i + BATCH],
                    embeddings=np.asarray(embeddings[i : i + BATCH]),
                )
            built = perf_counter()
            ranked = collection.query(
                query_embeddings=[q.tolist()],
                n_results=min(k, len(keys)),
                include=["distances"],
            )
            if metrics is not None:
                metrics.update(build=built - start, query=perf_counter() - built)
        finally:
            local.delete_collection(collection.name)

    return [
        (key, 1 - float(d)) for key, d in zip(ranked["ids"][0], ranked["distances"][0])
    ]


def ms(values):
    return [round(float(v) * 1000, 4) for v in np.percentile(values, [50, 95])]


def peak_rss():
    if os.name == "nt":
        import ctypes as c

        class Memory(c.Structure):
            _fields_ = [
                ("cb", c.c_uint32),
                ("faults", c.c_uint32),
                ("peak", c.c_size_t),
                ("rest", c.c_size_t * 7),
            ]

        kernel = c.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = c.c_void_p
        kernel.K32GetProcessMemoryInfo.argtypes = [
            c.c_void_p,
            c.POINTER(Memory),
            c.c_uint32,
        ]
        stats = Memory()
        if not kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), c.byref(stats), c.sizeof(stats)
        ):
            raise OSError("No peak working set")
        return stats.peak
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def cold(count):
    matrix = np.random.default_rng(71).standard_normal((count, DIM), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    keys = list(map(str, range(count)))
    result = {}
    for backend in ("exact", "chroma"):
        start = perf_counter()
        rank(keys, matrix, matrix[0], 3, backend)
        result[backend] = [perf_counter() - start, peak_rss()]
    return result


def benchmark(sizes=(32, 256, 1024), repeats=7):
    rng = np.random.default_rng(71)
    for count in sizes:
        matrix = rng.standard_normal((count, DIM), dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        keys = [str(i) for i in range(count)]
        results = {}
        starts = [
            json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "src.evaluation.benchmark_index",
                        "--cold",
                        str(count),
                    ]
                )
            )
            for _ in range(3)
        ]
        for backend in ("exact", "chroma"):
            rows = []
            matches = []
            for attempt in range(repeats + 1):
                q = matrix[attempt % count]
                entry = {}
                start = perf_counter()
                output = rank(keys, matrix, q, 3, backend, entry)
                entry["total"] = perf_counter() - start
                rows.append(entry)
                matches.append([key for key, _ in output])
            tracemalloc.start()
            rank(keys, matrix, q, 3, backend)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results[backend] = dict(
                cold_ms=ms([x[backend][0] for x in starts]),
                peak_process_bytes=max(x[backend][1] for x in starts),
                peak_traced_bytes=peak,
                warm_ms={
                    field: ms([r[field] for r in rows[1:]])
                    for field in ("total", "build", "query")
                },
                matches=matches,
            )
        pairs = list(
            zip(results["exact"].pop("matches"), results["chroma"].pop("matches"))
        )
        yield dict(
            count=count,
            rank=results,
            identical_top3=sum(a == b for a, b in pairs),
            identical_first=sum(a[0] == b[0] for a, b in pairs),
            trials=len(pairs),
            sessions=concurrent(matrix, repeats),
        )


def concurrent(matrix, repeats):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "owner.json").write_text('{"owner":"bench"}')
        cfg = Settings(root=root, rerank=False)
        barrier = Barrier(2, timeout=30)
        sessions = []
        for thread in ("left", "right"):
            docs = Documents(
                local_session(cfg, thread),
                lambda texts: matrix[: len(texts)],
                reference=True,
            )
            for i in range(0, len(matrix), 400):
                source = root / f"sample{i}.txt"
                n = min(400, len(matrix) - i)
                source.write_text(thread + str(i) + "x" * (n * 450 - 20))
                status = docs.add(source, source.name)
                assert status["status"] == "indexed" and status["chunks"] == n
            sessions.append(docs)

        def run(docs):
            timings = []
            waits = []
            for _ in range(repeats):
                barrier.wait()
                start = perf_counter()
                with docs.store.transaction() as db:
                    waits.append(perf_counter() - start)
                    db.execute(
                        "UPDATE threads SET title=title WHERE id=?",
                        (docs.session.thread,),
                    )
                start = perf_counter()
                assert docs.search("probe", cutoff=-1)
                timings.append(perf_counter() - start)
            return timings, waits

        with ThreadPoolExecutor(2) as pool:
            samples = list(pool.map(run, sessions))
        return {
            "search_ms": ms(samples[0][0] + samples[1][0]),
            "writer_acquire_ms": ms(samples[0][1] + samples[1][1]),
        }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cold"]:
        print(json.dumps(cold(int(sys.argv[2]))))
        raise SystemExit
    for row in benchmark():
        print(json.dumps(row), flush=True)
