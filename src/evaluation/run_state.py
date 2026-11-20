"""Private evaluation progress. Only a completed, validated trial can count."""

from contextvars import ContextVar
from contextlib import contextmanager
import math
from time import monotonic

from src.evaluation.dataset import digest


def key(story, trial):
    return story["id"] if trial == 1 else f"{story['id']}.{trial}"


def operation(run, trial, item):
    return digest([run, trial, item["id"]])[:32]


def units(stories, manifest):
    return [(s, n) for n in range(1, manifest["repeats"] + 1) for s in stories]


def verified(envelope):
    data = envelope["state"]
    if digest(data) != envelope["checksum"]:
        raise ValueError("Damaged run progress")
    return data


class Journal:
    def __init__(self, folder, selection, ordered, clock=monotonic):
        from src.evaluation.runner import load_checked

        self.path = folder / "progress.json"
        self.clock = clock
        self.start = clock()
        self.cap = selection["manifest"]["budget"]
        expected = digest(selection)
        if self.path.exists():
            state = verified(load_checked(self.path))
            if (
                state["selection"] != expected
                or state["completed"] + state["outstanding"] != ordered
                or not 0 <= state["setup"] <= state["elapsed"]
                or not math.isfinite(state["elapsed"])
            ):
                raise ValueError("Incompatible progress")
            self.state = state
            if state["status"] in ("overrun", "exhausted"):
                raise TimeoutError("Plan time budget exhausted")
            if state["inflight"] and (
                not state["outstanding"]
                or state["inflight"] != state["outstanding"][0]
                or not (folder / (state["inflight"] + ".json")).is_file()
            ):
                raise RuntimeError(
                    "Interrupted worker has no confirmed result. Preserve this run for review."
                )
            self.state["resumes"] += 1
        else:
            self.state = dict(
                selection=expected,
                completed=[],
                outstanding=list(ordered),
                partial=[],
                calls={},
                elapsed=0.0,
                setup=0.0,
                resumes=0,
                preflight=False,
                status="created",
                inflight=None,
            )
        self.carry = self.state["elapsed"]

    def elapsed(self):
        return self.carry + max(0.0, self.clock() - self.start)

    def save(self, status):
        from src.evaluation.runner import write

        self.state.update(elapsed=self.elapsed(), status=status)
        write(self.path, dict(state=self.state, checksum=digest(self.state)))

    def remaining(self):
        if self.cap is None:
            return None
        left = self.cap - self.elapsed()
        if left <= 0:
            self.save("overrun" if left < 0 else "exhausted")
            raise TimeoutError("Evaluation time budget exhausted")
        return left

    def preflight(self, probe):
        self.remaining()
        start = self.clock()
        try:
            value = probe()
        finally:
            self.state["setup"] += max(0.0, self.clock() - start)
        self.state["preflight"] = True
        self.remaining()
        return value

    def finish(self, identity):
        if self.state["outstanding"][0] != identity:
            raise ValueError("Unexpected trial order")
        self.state["completed"].append(self.state["outstanding"].pop(0))
        self.state.update(partial=[], calls={}, inflight=None)
        self.save("checkpoint")
        self.remaining()


_active = ContextVar("controlled_evaluation_steps", default=None)


@contextmanager
def controlled(journal, mid):
    marker = _active.set((journal, mid))
    try:
        yield
    finally:
        _active.reset(marker)


def once(step, call):
    """Journal a deterministic simulated step of an offline multi-call turn."""
    context = _active.get()
    if context is None or not isinstance(step, str) or not step:
        raise ValueError("Use a named step inside a controlled evaluation")
    journal, mid = context
    journal.remaining()
    cache = journal.state["calls"]
    identity = digest([mid, step])
    if identity not in cache:
        journal.state["inflight"] = "step-" + identity
        journal.save("dispatch")
        cache[identity] = call()
        journal.state["inflight"] = None
        journal.save("step")
        journal.remaining()
    return cache[identity]
