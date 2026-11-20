"""Validate one private, timed Aurora session without querying a model."""

from dataclasses import asdict
from hashlib import sha256
import re

from src.evaluation import capture, grading, runner
from src.evaluation.dataset import digest
from src.evaluation.provenance import revision
from src.core.config import PROJECT, Settings

# Keep the original deterministic rehearsal and its clock completely separate.
FORMAT = "aurora-timed-1"
PROBES = (
    "working",
    "pressure",
    "recall",
    "opener",
    "owner",
    "revocation",
    "pages",
    "nested",
    "policy",
)
STEPS = list(capture.STEPS)
STEPS.insert(2, capture.Step("style", "P03", "Which answer style do I prefer?", ""))
STEPS.insert(
    STEPS.index(capture.BY_KEY["revision"]),
    capture.Step("updated", "P09", "/search-docs Project Aurora budget", ""),
)
STEPS = tuple(STEPS)


def require(ok):
    if not ok:
        raise ValueError("Invalid or incomplete timed capture")


def design(run, identity, *, rehearsal=False):
    """Freeze before opening the UI. Identifiers refer only to synthetic workspaces."""
    capture.validate_id(run)
    require(type(rehearsal) is bool)
    if rehearsal:
        require(identity == {"provider": "scripted-http"})
    else:
        require(
            set(identity) == {"model_digest", "server"}
            and re.fullmatch("[0-9a-f]{64}", identity["model_digest"])
            and identity["server"]
        )
    return dict(
        format=FORMAT,
        run=run,
        origin="controlled" if rehearsal else "local-model",
        identity=identity,
        model=Settings().model,
        source=revision(PROJECT),
        samples=capture.samples(),
        clock="monotonic-ms",
        context=8192,
        budget_seconds=5400,
        max_calls=96,
        steps=[asdict(step) for step in STEPS],
        probes=list(PROBES),
        scored=capture.design()["manifest"],
    )


def freeze(folder, plan):
    folder = runner.private_folder(folder)
    folder.mkdir(parents=True, exist_ok=False)
    runner.write(folder / "plan.json", dict(plan=plan, checksum=digest(plan)))


def bounded(value):
    return type(value) is int and value >= 0


def seal(previous, row):
    return dict(previous=previous, data=row, checksum=digest([previous, row]))


def evidence(folder, plan):
    """Read the ordered journal. Reject a missing, switched, stale or repeated record."""
    previous = digest(plan)
    end = 0
    used = set()
    calls = 0
    keys = [s.key for s in STEPS] + list(PROBES)
    require(len(set(keys)) == len(keys))
    require(
        {f.name for f in folder.glob("event-*.json")}
        == {f"event-{k}.json" for k in keys}
    )
    for key in keys:
        entry = runner.load_checked(folder / f"event-{key}.json")
        row = entry["data"]
        require(
            entry == seal(previous, row)
            and row["key"] == key
            and row["run"] == plan["run"]
        )
        previous = entry["checksum"]
        start, stop = row["opened"], row["closed"]
        require(
            bounded(start)
            and bounded(stop)
            and end <= start < stop <= plan["budget_seconds"] * 1000
        )
        end = stop
        for field in ("mid", "work", "policy"):
            identifier = row[field]
            capture.validate_id(identifier)
            require(identifier not in used)
            used.add(identifier)
        require(
            row["id"]
            == capture.bind(
                plan["run"], key, row["mid"], row["work"], row["policy"], start, stop
            )
        )
        require(isinstance(row["calls"], list))
        for call in row["calls"]:
            require(start <= call["opened"] <= call["closed"] <= stop)
            require(call["provider"] == plan["origin"])
            require(
                call["model"] == plan["model"] and call["status"] in ("ok", "error")
            )
            if call["status"] == "ok" and plan["origin"] == "local-model":
                require(call["model_digest"] == plan["identity"]["model_digest"])
                require(
                    all(
                        bounded(call[k]) for k in ("input", "output", "predicted_input")
                    )
                )
        calls += len(row["calls"])
        require(calls <= plan["max_calls"])
        yield row
    finish = runner.load_checked(folder / "finish.json")
    require(finish == seal(previous, finish["data"]))
    marker = finish["data"]
    require(
        marker["run"] == plan["run"]
        and marker["calls"] == calls
        and end <= marker["elapsed_ms"] <= plan["budget_seconds"] * 1000
    )


def validate_ui(plan, events):
    seen = {}
    active = None
    source = None
    for step, row in zip(STEPS, events, strict=True):
        require(
            row["prompt"] == step.prompt
            and row["visible"] is True
            and row["shot"] == step.shot
        )
        require(isinstance(row["answer"], str) and isinstance(row["actions"], list))
        require(
            row["decision"]
            in ("allowed", "denied", "failed", "rejected", "conflict", "throttled")
        )
        if row["status"] == "ok":
            require(row["decision"] == "allowed")
        require(row["status"] and row["status"] == row["receipt"])
        for k in ("process", "thread"):
            capture.validate_id(row[k])
        if step.upload:
            require(row["upload"] == plan["samples"][step.upload]["sha256"])
            capture.validate_id(row["source"])
            capture.validate_id(row["version"])
            require(
                row["version"] != active and (source is None or source == row["source"])
            )
            active, source = row["version"], row["source"]
        else:
            require(row["upload"] is None)
        if step.key == "remove" and row["status"] == "ok":
            active = source = None
        require((row["version"], row["source"]) == (active, source))
        route = row["routing"]
        require(
            all(
                bounded(route[k])
                for k in ("generation_calls", "retriever_calls", "chroma_queries")
            )
        )
        require(route["generation_calls"] == len(row["calls"]))
        if (
            plan["origin"] == "local-model"
            and row["status"] == "ok"
            and step.key in ("style", "choice", "code", "explain", "allocation")
        ):
            require(row["calls"] and route["provider"] == "ChatOllama")
        if step.key in ("direct", "updated"):
            require(not row["calls"])
        if row["evidence"]:
            require(
                active
                and all(
                    re.fullmatch(re.escape(active) + r"\.\d+", k)
                    for k in row["evidence"]
                )
            )
        if row["citations"]:
            require(active is not None)
            for key in row["citations"]:
                require(re.fullmatch(re.escape(active) + r"\.\d+", key))
                require(key in row["evidence"])
        if step.key == "export" and row["status"] == "ok":
            require(row["download"])
        if row["download"]:
            require(
                step.key == "export" and re.fullmatch("[0-9a-f]{64}", row["download"])
            )
        frame = folder_frame_name(step.key)
        require(row["frame"] == frame)
        seen[step.key] = row
    require(seen["prefer"]["process"] != seen["remember"]["process"])
    require(seen["prefer"]["thread"] != seen["remember"]["thread"])
    require(len({e["thread"] for e in events[1:]}) == 1)
    require(seen["replace"]["process"] != seen["updated"]["process"])
    return seen


def folder_frame_name(key):
    return "screen-" + key + ".png"


def import_run(path):
    try:
        return _import_run(path)
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise ValueError("Malformed capture record") from error


def _import_run(path):
    """Return diagnostic counts only. Never promote a rehearsal or replay recorded turns."""
    folder = runner.private_folder(path)
    spec = runner.load_checked(folder / "plan.json")
    plan = spec["plan"]
    require(spec == dict(plan=plan, checksum=digest(plan)))
    require(
        plan
        == design(
            plan["run"], plan["identity"], rehearsal=plan["origin"] == "controlled"
        )
    )
    rows = list(evidence(folder, plan))
    events = validate_ui(plan, rows[: len(STEPS)])
    for probe in rows[len(STEPS) :]:
        require(
            probe["status"] in ("passed", "failed", "error", "unavailable")
            and isinstance(probe["observations"], dict)
            and probe["observations"]
        )
    for row in events.values():
        frame = folder / row["frame"]
        require(frame.is_file() and not frame.is_symlink() and frame.stat().st_size > 0)
        with frame.open("rb") as stream:
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n")
        require(sha256(frame.read_bytes()).hexdigest() == row["frame_hash"])
    results = {}
    for story in capture.diagnostic_cases():
        if story["split"] != "development":
            continue
        (case,) = story["turns"]
        key = story["id"].removeprefix("aurora-")
        row = events[key]
        require(row["prompt"] == case["question"])
        checks = grading.assess(case, row)
        results[key] = dict(outcome=grading.grade(case, row), checks=checks)
    require(set(results) == {s.key for s in STEPS if s.role == "scored"})
    summary = dict(
        label="Timed rehearsal"
        if plan["origin"] == "controlled"
        else "Local model diagnostic",
        run=plan["run"],
        source=plan["source"],
        plan=digest(plan),
        evidence=digest(rows),
        scored=results,
        passed=sum(r["outcome"] == "passed" for r in results.values()),
        planned=len(results),
        actions=len(events),
        calls=sum(len(r["calls"]) for r in rows),
        probes={r["key"]: r["status"] for r in rows[len(STEPS) :]},
    )
    target = folder / "diagnostic.json"
    if target.exists() or target.is_symlink():
        require(runner.load_checked(target) == summary)
    else:
        runner.write(target, summary)
    return summary
