"""Deterministic nested UUID lookup controls. The solver has no agent imports."""

from dataclasses import dataclass
import random
from uuid import UUID
from time import perf_counter

from src.evaluation.dataset import digest

ARMS = {"fixed": 6, "default": 3, "research": 6}
PAIRS = 140


@dataclass(frozen=True)
class Graph:
    depth: int
    ordering: int
    pairs: tuple
    start: str
    kind: str = "path"


def graph(depth, ordering, kind="path"):
    if (
        depth not in range(5)
        or ordering not in range(30)
        or kind not in {"path", "cycle", "missing"}
    ):
        raise ValueError("Unexpected lookup design")
    # A fixed set of 140 unique keys per depth. Only presentation order changes.
    rng = random.Random(12457 + depth)
    values = [
        str(UUID(int=rng.getrandbits(128), version=4)) for _ in range(2 * PAIRS + 1)
    ]
    pairs = [(values[i], values[PAIRS + i]) for i in range(PAIRS)]
    for i in range(depth):
        pairs[i] = (values[i], values[i + 1])
    if kind == "cycle":
        pairs[depth] = (values[depth], values[0])
    random.Random(7100 + ordering).shuffle(pairs)
    return Graph(
        depth,
        ordering,
        tuple(pairs),
        values[-1] if kind == "missing" else values[0],
        kind,
    )


def solve(g):
    """Independent map walk includes a final membership check."""
    table = dict(g.pairs)
    if len(table) != PAIRS or len(g.pairs) != PAIRS:
        raise ValueError("Ambiguous graph")
    path = [g.start]
    while path[-1] in table:
        value = table[path[-1]]
        if value in path:
            return dict(path=path + [value], status="cycle", answer=None)
        path.append(value)
    if len(path) == 1:
        return dict(path=path, status="missing", answer=None)
    return dict(path=path, status="terminal", answer=path[-1])


def material(g):
    # No references, root markers, depth labels or expected path in the archive.
    return [f"Key {key} Value {value}" for key, value in g.pairs]


def scan(g, arm):
    """Reader scans text, independently of the map used to score the path."""
    budget = ARMS[arm]
    started = perf_counter()
    source = material(g)
    visible = source
    if arm == "fixed":
        visible = "\n".join(source).encode()[: 8192 - 640].decode().splitlines()
        visible = [s for s in visible if len(s) == len(source[0])]
    trace = []
    current = g.start
    status = "exhausted"
    answer = None
    while len(trace) < budget:
        trace.append(current)
        matches = [s for s in visible if s.startswith("Key " + current + " ")]
        if not matches:
            status = "terminal" if len(trace) > 1 else "missing"
            answer = current if len(trace) > 1 else None
            break
        current = matches[0].split()[-1]
        if current in trace:
            trace.append(current)
            status = "cycle"
            break
    return dict(
        status=status,
        answer=answer,
        path=trace,
        available=len(visible),
        budget=budget,
        ms=round(1000 * (perf_counter() - started), 3),
    )


def grade(g, observation):
    reference = solve(g)
    path = observation["path"]
    exact = (
        reference["status"] == "terminal"
        and observation["answer"] == reference["answer"]
    )
    positions = {k: i for i, (k, v) in enumerate(g.pairs, 1)}
    complete = (
        path == reference["path"] and observation["status"] == reference["status"]
    )
    sufficient = all(
        positions.get(k, 0) <= observation["available"] for k in reference["path"]
    )
    valid = (
        complete
        and sufficient
        and len(path) - int(reference["status"] == "cycle") <= observation["budget"]
    )
    return dict(
        answer_correct=exact if g.kind == "path" else None,
        path_valid=valid,
        passed=valid and (exact if g.kind == "path" else observation["answer"] is None),
    )


def design(g):
    oracle = solve(g)
    path = oracle["path"]
    positions = {k: i for i, (k, v) in enumerate(g.pairs, 1)}
    return dict(
        depth=g.depth,
        order=g.ordering,
        kind=g.kind,
        pairs=len(g.pairs),
        digest=digest(g.pairs),
        ranks=[positions[k] for k in path if k in positions],
        reads=sum(k in positions for k in path) - int(g.kind == "cycle"),
        terminal_checks=int(g.kind == "path"),
    )


def cases():
    for depth in range(5):
        for order in range(30):
            yield graph(depth, order)
    yield graph(2, 0, "cycle")
    yield graph(2, 0, "missing")


def run():
    records = []
    for g in cases():
        for arm in ARMS:
            observation = scan(g, arm)
            records.append(
                dict(
                    design=design(g),
                    arm=arm,
                    observation=observation,
                    **grade(g, observation),
                )
            )
    return records
