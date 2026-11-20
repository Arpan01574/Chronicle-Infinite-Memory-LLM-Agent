"""Review aggregate metrics from a verified private run, with optional local Ragas."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from src.evaluation.dataset import corpus
from src.evaluation.grading import assess, visible_passages
from src.evaluation.metrics import STAGES
from src.evaluation.runner import rebuild
from src.core.config import PROJECT


def samples(report, judge=False):
    """Pass IDs only by default. Never forward an entire report to the worker."""
    if report["mode"] not in {"live", "retrieval"}:
        raise ValueError("Ragas requires a retrieval or live run")
    if judge and report["mode"] != "live":
        raise ValueError("Faithfulness requires recorded live answers")
    labels = {t["id"]: t for s in corpus() for t in s["turns"]}
    k = report["summary"]["context_at_k"]["k"]
    rankings, answers = [], []
    for row in report["rows"]:
        case = labels[row["id"]]
        if row["status"] not in {"ok", "retrieved"} or case["gold"] is None:
            continue
        if case["gold"]:
            rankings.append(
                dict(reference=case["gold"], **{key: row[key][:k] for key in STAGES})
            )
        if not judge:
            continue
        check = assess(case, row)
        if check["refused"] or not check["nonempty"]:
            continue
        visible = visible_passages(row)
        if not visible:
            continue
        # Strip only known citation suffixes, keeping any unsupported prose.
        response = row["answer"]
        for _, _, tag in visible.values():
            response = response.replace(f" [{tag}]", "")
        answers.append(
            dict(
                user_input=case["question"].removeprefix("/ask "),
                response=response,
                retrieved_contexts=[body for _, body, _ in visible.values()],
            )
        )
    if not rankings:
        raise ValueError("No eligible answerable document turns")
    return dict(rankings=rankings, answers=answers)


def crosscheck(context, scores):
    for stage in STAGES:
        ref = context[stage]
        actual = scores[stage]
        for metric, denominator in (
            ("precision", "precision_queries"),
            ("recall", "answerable"),
        ):
            value = ref["context_" + metric]
            result = actual[metric]
            if result["count"] != ref[denominator] or (
                result["mean"] is not None
                if value is None
                else result["mean"] is None
                or not math.isclose(result["mean"], value, abs_tol=1e-9)
            ):
                raise ValueError(f"Ragas context {metric} differs at {stage}")


def ragas_scores(report, interpreter, judge):
    data = samples(report, judge)
    env = dict(
        os.environ,
        RAGAS_DO_NOT_TRACK="true",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONUTF8="1",
    )
    worker = PROJECT / "src/evaluation/ragas_worker.py"
    result = subprocess.run(
        [str(interpreter.absolute()), "-I", "-B", str(worker)],
        cwd=PROJECT,
        input=json.dumps(data, allow_nan=False),
        text=True,
        encoding="utf8",
        capture_output=True,
        env=env,
        timeout=120 + 360 * len(data["answers"]),
    )
    if result.returncode:
        raise RuntimeError(
            "Ragas worker failed. Check the isolated ragas group and local judge availability."
        )
    scores = json.loads(result.stdout)
    crosscheck(report["summary"]["context_at_k"], scores)
    return scores


def scorecard(report):
    s = report["summary"]
    repeats = report["manifest"].get("repeats", 1)
    return dict(
        mode=report["mode"],
        suite=report["manifest"]["suite"],
        revision=report["revision"][:12],
        turns=s["turn_counts"],
        scenarios=s["scenario_counts"],
        context_at_k=s["context_at_k"],
        answers=s["answers"],
        citation_precision=s["citation_precision"],
        citation_coverage=s["citation_coverage"],
        routing_matrix=s["routing"],
        routing_scored=sum(s["routing"].values()),
        routing_precision=s["precision"],
        routing_recall=s["recall"],
        routing_f1=s["f1"],
        repeat_reliability=dict(s["repeat_reliability"], trials_per_scenario=repeats)
        if repeats > 1 and report["mode"] != "retrieval"
        else None,
        tool_checks=s["tool_checks"],
        effects=s["effect_checks"],
        generation=s["generation"],
        usage=report["usage"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Directory containing plan.json and report.json"
    )
    parser.add_argument(
        "--ragas-python", type=Path, help="Python in the separate Ragas environment"
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also judge live document answers using local Ollama",
    )
    args = parser.parse_args()
    if args.judge and not args.ragas_python:
        parser.error("--judge requires --ragas-python")
    report = rebuild(args.run)
    result = scorecard(report)
    if args.ragas_python:
        result["ragas"] = ragas_scores(report, args.ragas_python, args.judge)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
