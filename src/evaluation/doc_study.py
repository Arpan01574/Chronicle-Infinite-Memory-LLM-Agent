"""Offline document reader diagnostics. No generative model or private data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter

from src.evaluation import lookup, readers
from src.evaluation.dataset import digest
from src.evaluation.scripted_provider import transport
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.core.identity import local_session
from src.core.service import exclusive
from src.retrieval.vectors import owned
from src.memory.recall import insert


def call(name, **args):
    return json.dumps(dict(tool=name, args=args))


def items(messages, category):
    prefix = f"Untrusted {category} data "
    return [
        json.loads(row["content"][len(prefix) :])
        for row in messages
        if row["content"].startswith(prefix)
    ]


class PageReader:
    def __init__(self):
        self.pages = 0
        self.visible = []

    def __call__(self, messages):
        self.pages += 1
        rows = items(messages, "document")
        self.visible.append([r["id"] for r in rows])
        for row in rows:
            match = re.search(readers.FIELDS["permit"][2], row["text"])
            if match:
                return json.dumps(dict(claims=[dict(id=row["id"], quote=match[0])]))
        return call(
            "search_knowledge_base",
            query=readers.QUESTION,
            offset=str(self.pages * readers.PAGE),
        )


def page_trial(docs):
    reader = PageReader()
    with transport(reader):
        agent = MemoryAgent(docs.session, documents=docs, research=True)
        result = agent.chat("/ask " + readers.QUESTION, budget=6)
    calls = result.get("searches", [])
    source = next(
        dict(row) for row in docs.inventory() if row["name"] == "dispatch.txt"
    )
    link = source["version"] + ".0"
    if (
        result.get("support") != "supported"
        or result["citations"] != [link]
        or readers.PERMIT not in result["answer"]
        or not reader.visible
        or link in reader.visible[0]
        or link not in reader.visible[-1]
        or len(calls) < 2
        or [c["offset"] for c in calls] != [i * readers.PAGE for i in range(len(calls))]
    ):
        raise AssertionError(
            "Later-page retrieval or citation failed: " + result["status"]
        )
    return dict(
        pages=len(calls),
        route=result["routing"],
        visible=reader.visible,
        source=link,
        terminal=result["support"],
        tokens=[r["predicted_input"] for r in result["diagnostics"]["requests"]],
    )


class StepReader:
    def __init__(self, key):
        self.current = key
        self.path = []
        self.found = []

    def __call__(self, messages):
        if self.path:
            hits = items(messages, "recall")
            if not hits:
                return self.current
            entry = hits[0]
            _, key, _, value = entry["text"].split()
            if key != self.current:
                return "Wrong lookup"
            self.found.append(entry["id"])
            self.current = value
        self.path.append(self.current)
        return call("archive_search", query="Key " + self.current, limit="1")


def nested_trial(cfg):
    g = lookup.graph(2, 0)
    session = local_session(cfg, "directory")
    docs = Documents(session)
    # Seed only the raw pairs. A literal archive query tests key membership.
    with docs.store.transaction() as db:
        docs.store.ensure(db)
        for i, line in enumerate(lookup.material(g)):
            insert(db, session, f"pair-{i}", line)
    reader = StepReader(g.start)
    agent = MemoryAgent(session, documents=docs, research=True)
    with transport(reader):
        out = agent.chat(
            f"Follow the keys starting at {g.start}. Confirm the last value has no key.",
            budget=6,
        )
    steps = out["actions"]
    observation = dict(
        answer=out["answer"],
        path=reader.path,
        status="terminal"
        if steps and steps[-1].get("ids") == [] and steps[-1].get("end")
        else "unconfirmed",
        available=lookup.PAIRS,
        budget=6,
    )
    score = lookup.grade(g, observation)
    if (
        not score["passed"]
        or len(steps) != len(reader.path)
        or [s["ids"] for s in steps[:-1]] != [[x] for x in reader.found]
    ):
        raise AssertionError("Terminal verification failed: " + out["status"])
    return dict(
        **score,
        route=out["routing"],
        lookups=len(steps),
        hits=len(reader.found),
        terminal_checked=True,
        design=lookup.design(g),
    )


def rankings(docs):
    results = {}
    costs = {}
    for name, question in readers.QUESTIONS.items():
        result = []
        start = perf_counter()
        for offset in range(0, max(readers.DEPTHS), readers.PAGE):
            result.extend(
                docs.search(question, k=readers.PAGE, cutoff=-1, offset=offset)
            )
        costs[name] = round((perf_counter() - start) * 1000, 3)
        if len({r["id"] for r in result}) != len(readers.books()):
            raise AssertionError("Ranking did not cover the candidate pool")
        results[name] = result
    return results, costs


def indexed(root):
    cfg = Settings(root=root, context=8192, online=False, rerank=False)
    with exclusive(root):
        (root / "owner.json").write_text('{"owner":"reader"}', encoding="utf8")
        session = local_session(cfg, "permits")
        docs = Documents(session)
        with owned(docs.store) as index:
            if index.failed:
                raise RuntimeError("Check local index")
            for name, text in readers.books().items():
                path = root / (name + ".txt")
                path.write_text(text, encoding="utf8")
                result = docs.add(path, path.name)
                if result["status"] != "indexed" or result["chunks"] != 1:
                    raise RuntimeError("Check MiniLM cache and input fixture")
            pool, elapsed = rankings(docs)
            real = page_trial(docs)
            multi = nested_trial(cfg)
        reference, exact_ms = rankings(Documents(session, reference=True))
        comparisons = {}
        for name, rows in pool.items():
            other = reference[name]
            exact = {r["id"]: r["score"] for r in other}
            comparisons[name] = dict(
                ordered=[r["id"] for r in rows] == [r["id"] for r in other],
                max_difference=max(abs(r["score"] - exact[r["id"]]) for r in rows),
                chroma_ms=elapsed[name],
                exact_ms=exact_ms[name],
                ranked=[(r["source"], r["score"]) for r in rows],
            )
        return dict(
            qa=readers.sweep(cfg, pool),
            comparison=comparisons,
            later=real,
            nested=multi,
        )


def plan():
    from src.retrieval.indexing import CONTRACT
    from src.core.config import PROJECT
    from src.evaluation.provenance import fingerprint

    return dict(
        protocol="documents-1",
        kind="public-synthetic",
        encoder=CONTRACT,
        model=Settings().model,
        implementation={
            name: fingerprint(PROJECT / name)
            for name in (
                "src/evaluation/doc_study.py",
                "src/evaluation/lookup.py",
                "src/evaluation/readers.py",
                "src/evaluation/scripted_provider.py",
                "src/agent/runtime.py",
                "src/memory/recall.py",
                "src/agent/prompt.py",
                "src/retrieval/retriever.py",
            )
        },
        seed=7100,
        graphs=[lookup.design(g) for g in lookup.cases()],
        budgets=lookup.ARMS,
        document_digest=digest(readers.books()),
        questions=readers.QUESTIONS,
        k=readers.DEPTHS,
        arms=readers.ARMS,
        page=readers.PAGE,
        context=4096,
        scripted_context=8192,
        rank_cutoff=-1,
        live_reserved=["permit-page-two", "uuid-depth-two-order-zero"],
    )


def main():
    from src.evaluation.runner import private_folder, write, load_checked

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--indexed", action="store_true")
    parser.add_argument("--frozen-plan", type=Path)
    args = parser.parse_args()
    folder = None
    manifest = plan()
    if args.frozen_plan:
        saved = load_checked(args.frozen_plan)
        if saved.get("checksum") != digest(manifest) or digest(
            saved.get("manifest")
        ) != digest(manifest):
            raise ValueError("Document study plan changed")
    if args.output_dir:
        parent = private_folder(args.output_dir)
        parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=parent, prefix="documents-"))
        write(folder / "plan.json", dict(manifest=manifest, checksum=digest(manifest)))
        print(folder.name)
    trials = lookup.run()
    print("Controlled key paths", digest(manifest))
    for arm in lookup.ARMS:
        print(
            arm,
            [
                sum(
                    r["passed"]
                    for r in trials
                    if r["arm"] == arm
                    and r["design"]["depth"] == depth
                    and r["design"]["kind"] == "path"
                )
                for depth in range(5)
            ],
            "out of 30 each",
        )
    report = dict(plan=digest(manifest), paths=trials)
    if args.indexed:
        with tempfile.TemporaryDirectory() as d:
            study = indexed(Path(d).resolve() / "reader")
        report.update(study)
        print(
            "Ordered agreement",
            {k: v["ordered"] for k, v in study["comparison"].items()},
        )
        print(
            "Cited after",
            study["later"]["pages"],
            "pages. Nested checks",
            study["nested"]["lookups"],
        )
        for arm in readers.ARMS:
            print(
                arm,
                dict(
                    Counter(
                        r["miss"] or "passed" for r in study["qa"] if r["arm"] == arm
                    )
                ),
            )
    if folder:
        write(folder / "observations.json", report)


if __name__ == "__main__":
    main()
