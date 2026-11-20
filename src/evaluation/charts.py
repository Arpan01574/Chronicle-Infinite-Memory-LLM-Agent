"""Render validated scorecards offline. Never replace a previous chart directory."""

import argparse
from pathlib import Path
import tempfile
from uuid import uuid4
from src.evaluation.runner import rebuild
from src.evaluation.publication import approved


def draw(report, target):
    from src.evaluation.runner import verified

    report = verified(report)
    if target.resolve() != report.folder:
        raise ValueError("Charts belong to their original private run")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from src.evaluation.metrics import summarize
    from src.evaluation.runner import cases

    s = summarize(report["manifest"], report["rows"], cases(report["mode"]))
    if s != report["summary"]:
        raise ValueError("Report changed")
    mode = report["mode"]
    labels = {
        "live": "Local model",
        "offline": "Synthetic replay · scorer checks only",
        "retrieval": "Retrieval only",
        "browser": "Scripted UI rehearsal · synthetic clock",
    }
    if mode not in labels:
        raise ValueError("No validated chart label")
    count = s["scenario_counts"]["planned"]
    with tempfile.TemporaryDirectory(dir=target) as temp:
        folder = Path(temp) / "assets"
        folder.mkdir()

        def bars(slug, title, values, unit):
            if not values:
                return
            fig, ax = plt.subplots(figsize=(9, 4.8))
            try:
                fig.patch.set_facecolor("#10172a")
                ax.set_facecolor("#10172a")
                width = max(1, max(values.values()))
                ax.barh(
                    list(values), list(values.values()), color="#44dbc6", height=0.48
                )
                for i, v in enumerate(values.values()):
                    ax.text(
                        v + width * 0.022,
                        i,
                        f"{v:g}",
                        va="center",
                        color="white",
                        fontsize=11,
                    )
                ax.set_xlim(0, 1.2 * width)
                ax.invert_yaxis()
                ax.set_xticks([])
                ax.tick_params(
                    axis="y", length=0, pad=14, colors="#c9d7ec", labelsize=11
                )
                for spine in ax.spines.values():
                    spine.set_visible(False)
                fig.text(0.055, 0.89, title, color="white", weight="bold", size=18)
                fig.text(
                    0.055,
                    0.80,
                    f"{labels[mode]}    /    {unit}    /    {count} planned trials",
                    color="#abc0df",
                    size=11,
                )
                fig.subplots_adjust(left=0.29, right=0.96, bottom=0.09, top=0.72)
                fig.savefig(folder / (slug + ".png"), dpi=120)
            finally:
                plt.close(fig)

        bars(
            "category-performance",
            "Coverage by category",
            {k: sum(v.values()) for k, v in sorted(s["categories"].items())},
            "turns",
        )
        bars(
            "evaluation-summary",
            "Scenario outcomes"
            if mode != "retrieval"
            else "Answer grading on retrieval runs",
            {
                k: s["scenario_counts"][k]
                for k in (
                    "passed",
                    "failed",
                    "errors",
                    "timeout",
                    "cancelled",
                    "unavailable",
                    "ungraded",
                )
            },
            "trials",
        )
        bars("conversation-length", "Turns per conversation", s["chats"], "turns")
        if mode != "retrieval":
            bars(
                "tool-confusion-matrix",
                "Tool routing outcomes",
                {
                    "True positive": s["routing"]["tp"],
                    "True negative": s["routing"]["tn"],
                    "False positive": s["routing"]["fp"],
                    "False negative": s["routing"]["fn"],
                },
                "turns",
            )
            bars(
                "memory-performance",
                "Memory checks",
                dict(s["categories"].get("Memory", {})),
                "turns",
            )
            bars(
                "answer-quality",
                "Repeat reliability",
                {
                    "Every repeat passed": s["repeat_reliability"]["all_passed"],
                    "Failed a repeat": sum(v == 0 for v in s["success"].values()),
                    "Incomplete": sum(v is None for v in s["success"].values()),
                },
                "scenarios",
            )
        if mode == "live" and s["p50"] is not None:
            bars(
                "response-latency",
                "Finished turn duration",
                {"Median": s["p50"], "95th percentile": s["p95"]},
                "milliseconds",
            )
        if mode == "retrieval":
            traces = [
                t["returned"]
                for t in s["retrieval"].values()
                if t["returned"] is not None
            ]
            bars(
                "retrieval-quality",
                "Evidence returned in the first three",
                {
                    "Answerable": sum("complete" in t for t in traces),
                    "All evidence found": sum(t.get("complete", 0) for t in traces),
                    "No evidence expected": sum("false_retrieval" in t for t in traces),
                    "False matches": sum(t.get("false_retrieval", 0) for t in traces),
                    "Ungraded queries": s["counts"]["planned"] - len(traces),
                },
                "queries",
            )
        out = target / ("charts-" + uuid4().hex)
        folder.rename(out)
    print(out.name)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--review-fixture", action="store_true")
    args = parser.parse_args()
    report = rebuild(args.run)
    if args.review_fixture:
        print(approved(report))
    draw(report, args.run)


if __name__ == "__main__":
    main()
