"""Verify and score the two public UI diagnostics without a second execution."""

from pathlib import Path
import tempfile

from src.evaluation import capture as c, runner
from src.evaluation.dataset import digest
from src.evaluation.run_state import Journal, operation


def verify_capture(path):
    folder = runner.private_folder(path)
    frozen = runner.load_checked(folder / "plan.json")
    captured = runner.load_checked(folder / "events.json")
    plan = c.design()
    run = frozen["run"]
    if frozen != dict(run=run, plan=plan, checksum=digest([run, plan])) or digest(
        frozen["plan"]
    ) != digest(plan):
        raise ValueError("Rehearsal no longer matches this build or plan")
    if set(captured) != {"data", "checksum"} or captured["checksum"] != digest(
        captured["data"]
    ):
        raise ValueError("Damaged capture")
    data = captured["data"]
    if (
        set(data) != {"run", "plan", "steps", "research", "elapsed_ms"}
        or data["run"] != run
        or data["plan"] != frozen["checksum"]
    ):
        raise ValueError("Capture identity mismatch")
    if (
        type(data["elapsed_ms"]) != int
        or not 0 < data["elapsed_ms"] <= sum(plan["window_seconds"].values()) * 1000
    ):
        raise ValueError("Outside rehearsal window")
    c.check_steps(run, data["steps"])
    c.check_probes(run, data["research"])
    stamp = dict(
        format=runner.VERSION,
        run_id=run,
        manifest=plan["manifest"],
        mode="browser",
        arm="candidate",
        model=plan["model"],
        rules=runner.RULES,
        revision=plan["source"],
        runtime=dict(
            plan["runtime"], capture=captured["checksum"], clock=plan["clock"]
        ),
    )
    return stamp, {e["key"]: e for e in data["steps"] if e["role"] == "scored"}


def recorded(stamp, events, story):
    (item,) = story["turns"]
    key = story["id"].removeprefix("aurora-")
    event = events[key]
    step = c.BY_KEY[key]
    if step.prompt != item["question"] or digest(step.marker) != event["outcome"]:
        raise ValueError("Scored prompt or answer mismatch")
    return dict(
        id=item["id"],
        case_hash=digest(item),
        rules=runner.RULES,
        trial=1,
        operation=operation(stamp["run_id"], 1, item),
        event_id=event["id"],
        status=event["status"],
        ms=event["closed"] - event["opened"],
        answer=step.marker,
        actions=[
            dict(tool=t, args=a, completed=True)
            for t, a in zip(event["actions"], event["arguments"], strict=True)
        ],
        state={"preferences": ["concise answers"]}
        if event["profile"] == "concise"
        else {},
        raw=None,
        returned=None,
        used=None,
    )


def check_report(folder, report):
    if folder.parent.name != "score" or folder.parent.is_symlink():
        raise ValueError("Missing original rehearsal")
    stamp, events = verify_capture(folder.parent.parent)
    if any(digest(report[k]) != digest(v) for k, v in stamp.items()):
        raise ValueError("Rehearsal fingerprint changed")
    expected = [
        recorded(stamp, events, s)
        for s in runner.validate_plan(c.diagnostic_cases(), stamp["manifest"])
    ]
    if digest(expected) != digest(report["rows"]):
        raise ValueError("Report disagrees with browser events")


def import_run(path):
    folder = runner.private_folder(path)
    stamp, events = verify_capture(folder)
    data = c.diagnostic_cases()
    parent = folder / "score"
    if parent.resolve() != parent:
        raise ValueError("Redirected report folder")
    target = parent / stamp["run_id"]
    if target.is_symlink() or target.resolve() != target:
        raise ValueError("Redirected run")
    if target.exists():
        return runner.rebuild(target)
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / stamp["run_id"]
        stage.mkdir()
        selection = {k: v for k, v in stamp.items() if k != "runtime"}
        runner.write(stage / "selection.json", selection)
        runner.write(stage / "plan.json", stamp)
        journal = Journal(stage, selection, stamp["manifest"]["ids"], clock=lambda: 0.0)
        journal.state["preflight"] = True
        for story in runner.validate_stamp(stage, stamp, data):
            row = recorded(stamp, events, story)
            runner.write(
                stage / (story["id"] + ".json"), runner.checkpoint(stamp, story, [row])
            )
            journal.finish(story["id"])
        journal.save("ready")
        runner.write(stage / "report.json", runner.collect(stage, stamp, data))
        stage.rename(target)
    return runner.rebuild(target)
