"""Frozen plans, scenario-level checkpoints and private reports."""

import json
from pathlib import Path
from src.evaluation.provenance import revision, runtime
import tempfile
import time
from uuid import uuid4
from src.evaluation.dataset import digest, corpus
from src.evaluation.metrics import RULES, summarize


def write(path, data):
    payload = json.dumps(data, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        f.write(payload)
    Path(f.name).replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fixture(turn):
    from copy import deepcopy

    args = deepcopy(turn.get("arguments") or {})
    return dict(
        answer=turn["expected"],
        status="ok",
        state={
            k: deepcopy(v) for k, v in (turn["state"] or {}).items() if v is not None
        },
        actions=[dict(tool=turn["tool"], completed=True, args=args)]
        if turn["tool"]
        else [],
        raw=deepcopy(turn["gold"]),
        returned=deepcopy(turn["gold"]),
        used=deepcopy(turn["gold"]),
        citations=list(turn["gold"] or []),
    )


def story_rows(
    story, mode, folder, model, simulate=fixture, *, operations=None, remaining=None
):
    # Offline fixtures intentionally have access to labels. Other modes receive
    # only the question sequence and an allowlisted library in a child process.
    items = story["turns"]
    if mode == "offline":
        rows = []
        for item in items:
            start = time.monotonic()
            row = simulate(item)
            row["ms"] = round((time.monotonic() - start) * 1000, 3)
            rows.append(row)
    else:
        from src.evaluation.retrieval import execute, request, resolve, check_calls

        if mode == "retrieval" and any(item["gold"] is None for item in items):
            raise ValueError("Select a retrieval-only suite")
        documents = story["documents"]
        payload = request(documents, [item["question"] for item in items], mode, model)
        if operations:
            payload.update(operations=operations, remaining=remaining)
        observation = execute(payload)
        files = observation["files"]
        mapping = resolve(documents, files)
        rows = observation["rows"]
        for row in rows:
            row.update(
                check_calls(row, mapping),
                documents=documents,
                files=files,
                document_digest=digest(files),
            )
            if mode == "retrieval":
                if row["status"] == "ok":
                    row["status"] = "retrieved"
                row.update(answer="", actions=[])
    for item, row in zip(items, rows, strict=True):
        row.update(id=item["id"], case_hash=digest(item), rules=RULES)
    return rows


VERSION = 4
MODES = {
    "offline": "fixture",
    "live": "model",
    "retrieval": "retrieval",
    "browser": "browser-import",
}


class CheckedReport(dict):
    """Remember the evidence folder in memory only. Never serialize a local path."""

    def __init__(self, contents, folder):
        super().__init__(contents)
        self.folder = folder


def private_folder(path):
    from src.core.config import PROJECT

    folder = path.resolve()
    if folder.is_relative_to(PROJECT) or path.is_symlink():
        raise ValueError("Select private storage outside the checkout")
    return folder


def validate_plan(data, manifest):
    from src.evaluation.dataset import plan

    try:
        expected = plan(
            data,
            manifest["suite"],
            manifest["seed"],
            manifest["limit"],
            manifest["budget"],
            manifest["seconds_per_turn"],
            repeats=manifest["repeats"],
        )
        if expected != manifest or digest(expected) != digest(manifest):
            raise ValueError("Unexpected manifest")
        by_id = {s["id"]: s for s in data}
        if any(
            k in {"plan", "report", "rebuilt", "selection", "progress"}
            for k in manifest["ids"]
        ):
            raise ValueError("Reserved scenario ID")
        return [by_id[k] for k in manifest["ids"]]
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid plan") from exc


def validate_stamp(folder, stamp, data):
    if set(stamp) != {
        "format",
        "run_id",
        "manifest",
        "arm",
        "mode",
        "model",
        "rules",
        "runtime",
        "revision",
    }:
        raise ValueError("Unrecognized run format")
    if (
        stamp["format"] != VERSION
        or stamp["run_id"] != folder.name
        or stamp["rules"] != RULES
        or stamp["mode"] not in MODES
        or stamp["arm"] not in stamp["manifest"]["arms"]
        or stamp["runtime"]["backend"] != stamp["mode"]
        or stamp["runtime"]["model"] != stamp["model"]
    ):
        raise ValueError("Run identity mismatch")
    stories = validate_plan(data, stamp["manifest"])
    if stamp["mode"] == "retrieval" and any(
        t["gold"] is None for s in stories for t in s["turns"]
    ):
        raise ValueError("Select a retrieval-only suite")
    return stories


def checkpoint(stamp, story, rows, trial=1):
    from src.evaluation.run_state import operation

    key = story["id"]
    mode = stamp["mode"]
    if [r["id"] for r in rows] != [t["id"] for t in story["turns"]]:
        raise ValueError("Turn order or identity changed")
    for item, row in zip(story["turns"], rows):
        required = {
            "id",
            "case_hash",
            "rules",
            "ms",
            "answer",
            "actions",
            "status",
            "state",
            "raw",
            "returned",
            "used",
        }
        if (
            not required <= set(row)
            or not isinstance(row["actions"], list)
            or not isinstance(row["answer"], str)
        ):
            raise ValueError("Malformed execution row")
        if row.get("trial") != trial or row.get("operation") != operation(
            stamp["run_id"], trial, item
        ):
            raise ValueError("Trial or operation changed")
        if row["case_hash"] != digest(item) or row["rules"] != RULES:
            raise ValueError("Changed label or scorer")
        if mode == "offline":
            expected = fixture(item)
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("Fixture does not match its declared input")
        elif mode in {"live", "retrieval"}:
            from src.evaluation.retrieval import check_calls, resolve
            from src.agent.runtime import ERRORS

            valid = "retrieved" if mode == "retrieval" else "ok"
            if row["status"] not in {valid, *ERRORS}:
                raise ValueError("Invalid trial status")
            if mode == "retrieval" and (
                row["answer"]
                or row["actions"]
                or row["status"] == valid
                and not row["calls"]
            ):
                raise ValueError("Invalid retrieval-only record")
            if (
                row["documents"] != story["documents"]
                or digest(row["files"]) != row["document_digest"]
            ):
                raise ValueError("Changed document set")
            mapping = resolve(story["documents"], row["files"])
            stages = check_calls(
                {**row, "status": "ok" if row["status"] == valid else row["status"]},
                mapping,
            )
            if any(row[stage] != items for stage, items in stages.items()):
                raise ValueError("Inconsistent retrieval stages")
        else:
            from src.agent.runtime import ERRORS

            if row["status"] not in {"ok", *ERRORS} or row["status"] == "retrieved":
                raise ValueError("Invalid model status")
            if mode == "browser" and not row.get("event_id"):
                raise ValueError("Missing recorded event")
    payload = dict(
        origin=MODES[mode],
        run_id=stamp["run_id"],
        plan=digest(stamp),
        story=key,
        trial=trial,
        rows=rows,
    )
    return dict(**payload, content_hash=digest(payload))


def load_checked(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or redirected run record")
    return read(path)


def collect(folder, stamp, data):
    from src.evaluation.run_state import verified, units, key

    stories = validate_stamp(folder, stamp, data)
    selection = {k: v for k, v in stamp.items() if k != "runtime"}
    if selection != load_checked(folder / "selection.json"):
        raise ValueError("Selection mismatch")
    progress = verified(load_checked(folder / "progress.json"))
    ordered = units(stories, stamp["manifest"])
    identities = [key(s, n) for s, n in ordered]
    if (
        progress["status"] != "ready"
        or progress["selection"] != digest(selection)
        or progress["completed"] != identities
        or progress["outstanding"]
        or progress["partial"]
        or progress["inflight"]
        or not progress["preflight"]
    ):
        raise ValueError("Run is incomplete")
    allowed = {
        "plan.json",
        "report.json",
        "rebuilt.json",
        "selection.json",
        "progress.json",
        *(name + ".json" for name in identities),
    }
    if any(p.name not in allowed for p in folder.glob("*.json")):
        raise ValueError("Unexpected checkpoint file")
    records = []
    hashes = {}
    for story, trial in ordered:
        label = key(story, trial)
        block = load_checked(folder / (label + ".json"))
        if checkpoint(stamp, story, block["rows"], trial) != block:
            raise ValueError("Checkpoint content or identity changed")
        records.extend(block["rows"])
        hashes[label] = block["content_hash"]
    usage = {
        key: sum(r.get("routing", {}).get(key, 0) for r in records)
        for key in ("generation_calls", "retriever_calls", "chroma_queries")
    }
    usage["tool_actions"] = sum(
        r.get("usage", {}).get("actions", len(r["actions"])) for r in records
    )
    usage["retries"] = 0
    return CheckedReport(
        dict(
            **stamp,
            rows=records,
            checkpoints=hashes,
            usage=usage,
            progress=progress,
            summary=summarize(stamp["manifest"], records, data),
        ),
        folder,
    )


def selection_for(folder, manifest, mode, model, arm):
    from src.core.config import PROJECT

    if arm not in manifest["arms"] or mode not in {"offline", "retrieval", "live"}:
        raise ValueError("Unrecognized comparison arm or execution mode")
    return dict(
        format=VERSION,
        run_id=folder.name,
        manifest=manifest,
        mode=mode,
        arm=arm,
        model=model,
        rules=RULES,
        revision=revision(PROJECT),
    )


def execute(
    data,
    manifest,
    mode,
    base,
    model,
    resume=None,
    simulate=fixture,
    *,
    arm="candidate",
    clock=time.monotonic,
):
    from filelock import FileLock
    from src.evaluation.run_state import Journal, key, units

    stories = validate_plan(data, manifest)
    folder = private_folder(resume or base / uuid4().hex)
    selection = selection_for(folder, manifest, mode, model, arm)
    if not resume:
        folder.mkdir(parents=True, mode=0o700)
        write(folder / "selection.json", selection)
    elif load_checked(folder / "selection.json") != selection:
        raise ValueError("Incompatible checkpoint")
    ordered = units(stories, manifest)
    print("Run", folder.name, flush=True)
    with FileLock(folder / ".evaluation.lock", timeout=0):
        plan_path = folder / "plan.json"
        if resume and (folder / "report.json").exists():
            if dict(selection, runtime=runtime(model, mode)) != load_checked(plan_path):
                raise ValueError("Incompatible checkpoint")
            return folder, rebuild(folder, data=data)
        if resume and not (folder / "progress.json").is_file():
            raise ValueError("Missing progress")
        journal = Journal(folder, selection, [key(s, n) for s, n in ordered], clock)
        if not resume:
            journal.save("selected")
        compatible = True
        try:
            environment = journal.preflight(lambda: runtime(model, mode))
            stamp = dict(selection, runtime=environment)
            if plan_path.exists():
                if load_checked(plan_path) != stamp:
                    compatible = False
                    raise ValueError("Incompatible checkpoint")
            else:
                write(plan_path, stamp)
            validate_stamp(folder, stamp, data)
            journal.save("prepared")
            for idx, (story, trial) in enumerate(ordered):
                run_trial(folder, stamp, story, trial, idx, journal, simulate)
            journal.remaining()
            journal.save("ready")
            report = collect(folder, stamp, data)
            journal.remaining()
            write(folder / "report.json", report)
            # Publication can itself consume the last available time.
            journal.remaining()
            return folder, report
        except BaseException:
            if compatible and journal.state["status"] not in ("overrun", "exhausted"):
                journal.save(
                    "overrun"
                    if journal.cap is not None and journal.elapsed() >= journal.cap
                    else "interrupted"
                )
            raise


def run_trial(folder, stamp, story, trial, idx, journal, simulate):
    from src.evaluation.run_state import controlled, key, operation

    identity = key(story, trial)
    path = folder / (identity + ".json")
    state = journal.state
    if path.exists() or idx < len(state["completed"]):
        saved = load_checked(path)
        if checkpoint(stamp, story, saved["rows"], trial) != saved:
            raise ValueError("Incompatible checkpoint contents")
        if idx == len(state["completed"]):
            journal.finish(identity)
        return
    journal.remaining()
    mids = [operation(stamp["run_id"], trial, t) for t in story["turns"]]
    if stamp["mode"] == "offline":
        rows = state["partial"]
        if len(rows) > len(story["turns"]):
            raise ValueError("Excess partial rows")
        for i, (item, mid) in enumerate(zip(story["turns"], mids, strict=True)):
            journal.remaining()
            if i < len(rows):
                if (
                    rows[i]["operation"] != mid
                    or rows[i]["case_hash"] != digest(item)
                    or any(rows[i].get(k) != v for k, v in fixture(item).items())
                ):
                    raise ValueError("Stale partial turn")
                continue
            start = journal.clock()
            with controlled(journal, mid):
                row = simulate(item)
            if any(row.get(k) != v for k, v in fixture(item).items()):
                raise ValueError("Unexpected simulated response")
            rows.append(
                dict(
                    row,
                    id=item["id"],
                    trial=trial,
                    operation=mid,
                    case_hash=digest(item),
                    rules=RULES,
                    ms=round((journal.clock() - start) * 1000, 3),
                )
            )
            state["calls"] = {}
            journal.save("turn")
            journal.remaining()
    else:
        # Do not repeat an ambiguous live effect if a child disappeared.
        state["inflight"] = identity
        journal.save("worker")
        from subprocess import TimeoutExpired

        try:
            rows = story_rows(
                story,
                stamp["mode"],
                folder,
                stamp["model"],
                operations=mids,
                remaining=journal.remaining(),
            )
        except TimeoutExpired as exc:
            raise TimeoutError("Worker deadline reached") from exc
        for row, mid in zip(rows, mids, strict=True):
            row.update(operation=mid, trial=trial)
    write(path, checkpoint(stamp, story, rows, trial))
    journal.finish(identity)


def cases(mode):
    if mode == "browser":
        from src.evaluation.capture import diagnostic_cases

        return diagnostic_cases()
    return corpus()


def rebuild(path, *, data=None):
    folder = private_folder(path)
    try:
        stamp = load_checked(folder / "plan.json")
        expected = collect(
            folder, stamp, data if data is not None else cases(stamp["mode"])
        )
        if stamp["mode"] == "browser":
            from src.evaluation.import_capture import check_report

            check_report(folder, expected)
        saved = load_checked(folder / "report.json")
        if digest(saved) != digest(expected):
            raise ValueError("Report disagrees with the plan or individual records")
        return expected
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid run format") from exc


def verified(report):
    if not isinstance(report, CheckedReport):
        raise ValueError("Load the original evidence using rebuild")
    disk = rebuild(report.folder)
    if digest(disk) != digest(report):
        raise ValueError("Report changed after verification")
    return disk


def success(report):
    """A quality assertion, separate from successful execution and publication."""
    c = report["summary"]["counts"]
    if c["errors"]:
        return False
    if report["mode"] == "retrieval":
        values = [t["returned"] for t in report["summary"]["retrieval"].values()]
        return (
            len(values) == c["planned"]
            and bool(values)
            and all(
                v is not None
                and (v.get("complete") == 1 or v.get("false_retrieval") == 0)
                for v in values
            )
        )
    trials = report["summary"]["scenario_counts"]
    return (
        trials["planned"] > 0
        and trials["passed"] == trials["planned"]
        and c["passed"] == c["planned"]
    )
