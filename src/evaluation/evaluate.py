"""Plan, run, resume or rescore public synthetic Chronicle checks."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from src.evaluation.dataset import corpus, digest, inventory, plan


def succeeded(out):
    return out.get("status") == "ok" and bool((out.get("answer") or "").strip())


def frozen(data, path):
    from src.evaluation.runner import load_checked, validate_plan

    body = load_checked(path)
    if (
        set(body) != {"manifest", "checksum"}
        or digest(body["manifest"]) != body["checksum"]
    ):
        raise ValueError("Invalid frozen plan")
    validate_plan(data, body["manifest"])
    return body["manifest"]


def replay_failure(report, turn_id, trial, parent):
    """Replay one saved observation through the current scorer without a provider."""
    from src.evaluation.metrics import grade, retrieval
    from src.evaluation.runner import private_folder, verified, write

    report = verified(report)
    rows = [r for r in report["rows"] if r["id"] == turn_id and r["trial"] == trial]
    if len(rows) != 1:
        raise ValueError("Select an existing trial and full turn ID")
    row = rows[0]
    from src.evaluation.runner import cases

    case = next(
        t for s in cases(report["mode"]) for t in s["turns"] if t["id"] == turn_id
    )
    outcome = grade(case, row)
    if report["mode"] == "retrieval" and row["status"] == "retrieved":
        stage = retrieval(case["gold"], row["returned"], 3)
        outcome = (
            "passed"
            if stage.get("complete") == 1 or stage.get("false_retrieval") == 0
            else "failed"
        )
    if outcome == "passed":
        raise ValueError("The selected turn passed")
    target = private_folder(parent / ("replay-" + uuid4().hex))
    if target.is_relative_to(report.folder):
        raise ValueError("Select a separate private diagnostic directory")
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = dict(
        kind="saved observation diagnostic",
        parent=report["run_id"],
        parent_digest=digest(report),
        turn=turn_id,
        trial=trial,
        outcome=outcome,
        provider_calls=0,
        promotable=False,
    )
    write(target / "diagnostic.json", result)
    print(target.name, json.dumps(result))
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in (
        "inventory",
        "plan",
        "offline",
        "live",
        "retrieval-only",
        "charts-only",
        "rebuild-from-saved",
    ):
        group.add_argument("--" + flag, action="store_true")
    group.add_argument("--replay-failure", metavar="TURN_ID")
    group.add_argument("--import-capture", type=Path, metavar="PRIVATE_FOLDER")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument(
        "--suite", choices=["regression", "smoke", "calibration", "heldout"]
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--budget-seconds", type=float)
    parser.add_argument("--seconds-per-turn", type=float)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--arm", choices=("reference", "candidate"))
    parser.add_argument(
        "--compare", type=Path, help="Second saved run for --rebuild-from-saved"
    )
    args = parser.parse_args(argv)
    if args.import_capture:
        from src.evaluation import measured, runner

        folder = runner.private_folder(args.import_capture)
        frozen_record = runner.load_checked(folder / "plan.json")
        if frozen_record.get("plan", {}).get("format") == measured.FORMAT:
            result = measured.import_run(folder)
            print(
                result["label"],
                result["run"],
                result["passed"],
                "of",
                result["planned"],
            )
            return int(result["passed"] != result["planned"])

        from src.evaluation.import_capture import import_run
        from src.evaluation.runner import success

        report = import_run(args.import_capture)
        print(
            "Scripted UI rehearsal",
            report["run_id"],
            json.dumps(report["summary"]["counts"]),
        )
        return 0 if success(report) else 1
    data = corpus()
    if args.inventory:
        print(json.dumps(inventory(data), indent=2))
        return 0
    from src.core.config import Settings
    from src.evaluation.runner import (
        execute,
        load_checked,
        private_folder,
        rebuild,
        success,
        write,
    )

    cfg = Settings()
    if args.compare and not args.rebuild_from_saved:
        parser.error("Use --compare with --rebuild-from-saved")
    if args.charts_only or args.rebuild_from_saved or args.replay_failure:
        if not args.resume:
            parser.error("Specify --resume with the run folder")
        report = rebuild(args.resume)
        if args.replay_failure:
            return replay_failure(
                report,
                args.replay_failure,
                args.trial,
                args.output_dir or report.folder.parent,
            )
        if args.charts_only:
            from src.evaluation.charts import draw

            draw(report, args.resume)
        else:
            if args.compare:
                from src.evaluation.metrics import compare

                other = rebuild(args.compare)
                if report["arm"] == other["arm"]:
                    parser.error("Compare distinct planned arms")
                print(json.dumps(compare(report, other), indent=2))
            write(report.folder / "rebuilt.json", report["summary"])
    else:
        selection = (
            args.suite,
            args.seed,
            args.limit,
            args.budget_seconds,
            args.repeats,
            args.seconds_per_turn,
        )
        if args.frozen_plan and any(item is not None for item in selection):
            parser.error("A frozen plan already specifies selection and timing")
        previous = None
        if args.resume:
            previous = load_checked(private_folder(args.resume) / "selection.json")
        if args.frozen_plan:
            manifest = frozen(data, args.frozen_plan)
        elif previous and all(item is None for item in selection):
            manifest = previous["manifest"]
        else:
            manifest = plan(
                data,
                args.suite or "regression",
                42 if args.seed is None else args.seed,
                args.limit,
                args.budget_seconds,
                30 if args.seconds_per_turn is None else args.seconds_per_turn,
                repeats=1 if args.repeats is None else args.repeats,
            )
        if args.plan:
            if args.resume:
                parser.error("Use a new plan path")
            if args.output_dir:
                parent = private_folder(args.output_dir)
                parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                checksum = digest(manifest)
                path = parent / ("plan-" + checksum[:16] + ".json")
                if path.exists():
                    if frozen(data, path) != manifest:
                        raise ValueError("Existing frozen plan differs")
                else:
                    write(path, dict(manifest=manifest, checksum=checksum))
                print(path.name)
            print(json.dumps(manifest, indent=2))
            return 0
        mode = (
            "live" if args.live else "retrieval" if args.retrieval_only else "offline"
        )
        arm = args.arm or (previous["arm"] if previous else "candidate")
        try:
            _, report = execute(
                data,
                manifest,
                mode,
                args.output_dir or cfg.runs,
                cfg.model,
                args.resume,
                arm=arm,
            )
        except TimeoutError:
            print(
                "Incomplete run. Inspect the private progress file for the remaining work."
            )
            return 2
    print(json.dumps(report["summary"], indent=2))
    return int(not success(report))


if __name__ == "__main__":
    raise SystemExit(main())
