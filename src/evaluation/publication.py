"""Only allow validated counters across the publication boundary."""


def counters(values):
    allowed = {"planned", "passed", "failed", "ungraded", "errors"}
    if set(values) != allowed or any(
        type(n) is not int or n < 0 for n in values.values()
    ):
        raise ValueError("Invalid report fields")
    if not values["planned"] or sum(values.values()) != 2 * values["planned"]:
        raise ValueError("Incomplete report")
    return dict(values)


def approved(report):
    """Explicit review gate. Return only recomputed synthetic fixture counts."""
    from src.evaluation.runner import verified

    report = verified(report)
    from src.evaluation.dataset import corpus, plan
    from src.evaluation.metrics import summarize

    manifest = report["manifest"]
    if (
        report["mode"] != "offline"
        or manifest["suite"] != "regression"
        or manifest["limit"] is not None
        or manifest["budget"] is not None
    ):
        raise ValueError("Diagnostic only")
    if manifest != plan(corpus(), seed=manifest["seed"]):
        raise ValueError("Unapproved manifest")
    summary = summarize(manifest, report["rows"], corpus())
    trials = summary["scenario_counts"]
    if (
        summary != report["summary"]
        or summary["counts"]["passed"] != manifest["turns"]
        or trials["passed"] != trials["planned"]
        or trials["graded"] != trials["planned"]
    ):
        raise ValueError("Incomplete checks")
    return {
        "kind": "synthetic fixture replay only",
        "scenarios": {key: trials[key] for key in ("planned", "passed", "graded")},
        "counts": counters(summary["counts"]),
    }
