"""Public synthetic retrieval diagnostics with no live generation."""

from contextlib import ExitStack
from src.core.service import exclusive
from src.retrieval.vectors import owned
import argparse
import tempfile
from pathlib import Path
from src.retrieval.documents import Documents
from src.core.session import Session
from src.core.config import Settings

CALIBRATION = (
    [
        "Orchid greenhouse opens at sunrise on Friday.",
        "Orchid greenhouse admission is seven dollars.",
        "Westbrook pottery courses last six weeks.",
        "Lake Quill boat trips leave at ten each morning.",
        "Sycamore buses stop beside the north gate.",
    ],
    [
        ("What is the Orchid greenhouse admission price?", [1]),
        ("When does Orchid greenhouse open and how much is admission?", [0, 1]),
        ("Where do Sycamore buses stop?", [4]),
        ("How long are Westbrook pottery courses?", [2]),
        ("Which cinema has parking?", []),
        ("What is the nearest railway station?", []),
        ("How do I learn chess?", []),
    ],
)
CHECK = (
    [
        "The Atlas art studio sells prints for eight coins.",
        "Ashgrove climbing classes meet on Wednesdays.",
        "Fernwood radio broadcasts on channel nine.",
    ],
    [
        ("What do Atlas studio prints cost?", [0]),
        ("Which day is Ashgrove climbing class?", [1]),
        ("Which channel does Fernwood radio use?", [2]),
        ("How do I make a pizza?", []),
        ("Where can I rent a racing bicycle?", []),
    ],
)


def ranked(dataset, k, cutoff):
    files, cases = dataset
    with tempfile.TemporaryDirectory() as d, ExitStack() as resources:
        root = Path(d)
        (root / "owner.json").write_text('{"owner":"test"}')
        resources.enter_context(exclusive(root))
        docs = Documents(Session(Settings(root=root, rerank=False), "test", "probe"))
        resources.enter_context(owned(docs.store))
        for i, content in enumerate(files):
            path = root / f"{i}.txt"
            path.write_text(content, encoding="utf8")
            if docs.add(path, path.name)["status"] != "indexed":
                raise RuntimeError("Check the local MiniLM cache")
        return [docs.search(question, k, cutoff) for question, _ in cases]


def measure(dataset, k, cutoff):
    return [
        (
            set(expected),
            [int(h["source"].split(".")[0]) for h in hits],
            sum(len(h["text"]) for h in hits),
        )
        for hits, (_, expected) in zip(
            ranked(dataset, k, cutoff), dataset[1], strict=True
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Historical five-question smoke check"
    )
    mode.add_argument("--stages", choices=("development", "calibration"))
    parser.add_argument(
        "--output-dir", type=Path, help="Parent for a new private run directory"
    )
    args = parser.parse_args()
    if args.stages:
        import json
        from src.evaluation.retrieval import run
        from src.evaluation.runner import private_folder, write

        parent = private_folder(args.output_dir or Settings().runs)
        parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="retrieval-", dir=parent))
        report = run(args.stages)
        write(folder / "stages.json", report)
        print(folder.name)
        print(
            json.dumps(
                dict(summary=report["summary"], thresholds=report.get("thresholds")),
                indent=2,
            )
        )
        if any(r["failures"] for r in report["summary"].values()):
            raise SystemExit(1)
        return
    if args.output_dir:
        parser.error("Use --output-dir with --stages")
    if args.check:
        print(measure(CHECK, 3, 0.42))
        return
    # Query once per question. Derive each threshold and depth from that
    # ordering without rebuilding collections or invoking an LLM.
    files, cases = CALIBRATION
    hits = ranked(CALIBRATION, 5, -1)
    for k in (1, 3, 5):
        for minimum in (-1, 0.3, 0.42, 0.5, 0.6):
            complete = wrong = cost = 0
            for group, (_, gold) in zip(hits, cases, strict=True):
                found = {
                    int(row["source"].split(".")[0])
                    for row in group[:k]
                    if row["score"] >= minimum
                }
                complete += int(bool(gold) and set(gold) <= found)
                wrong += int(not gold and bool(found))
                cost += sum(len(files[i]) for i in found)
            print(k, minimum, complete, wrong, cost)


if __name__ == "__main__":
    main()
