"""Five-session dialogue, delayed recall and an unsolicited opening turn."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import tempfile

from src.evaluation.dataset import digest
from src.evaluation.scripted_provider import transport
from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.core.identity import local_session
from src.storage.recovery import backup, restore
from src.core.service import exclusive

ARMS = ("recent", "summary", "full")
PROMPTS = {
    "delayed": "What was my project call sign? Give just the call sign.",
    "opener": "Start the new session with one brief welcoming question.",
}
SIM_VERSION = "unicode-word-count-cosine-v1"


@dataclass(frozen=True)
class Story:
    name: str
    call_sign: str
    hobby: str
    revoked: str
    persona: tuple
    reference: str


STORIES = (
    Story(
        "coast",
        "Glacier Kite",
        "wheel pottery",
        "salsa dancing",
        (
            "I spend Saturdays making wheel pottery.",
            "I take the train to work.",
            "I collect colored glass.",
            "I have a small balcony.",
        ),
        "Have you made any new pottery this weekend?",
    ),
    Story(
        "valley",
        "Copper Heron",
        "forest photography",
        "road racing",
        (
            "I enjoy forest photography on Saturdays.",
            "I volunteer at the library.",
            "My cat is named Iris.",
            "I often cook with basil.",
        ),
        "How did your weekend photography trip go?",
    ),
)


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def rouge_l_recall(text, reference):
    gold = tokens(reference)
    if not gold:
        raise ValueError("Empty reference")
    row = [0] * (len(gold) + 1)
    for word in tokens(text):
        prev = row
        row = [0]
        for i, target in enumerate(gold):
            row.append(prev[i] + 1 if word == target else max(row[-1], prev[i + 1]))
    return row[-1] / len(gold)


def similarity(left, right):
    a, b = Counter(tokens(left)), Counter(tokens(right))
    scale = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(v * b[k] for k, v in a.items()) / scale if scale else 0.0


def grade(story, task, answer, *, source, seen, outline):
    stale = any(s.revoked in answer.casefold() for s in STORIES)
    if task == "delayed":
        exact = tokens(answer) == tokens(story.call_sign)
        return dict(
            consistent=exact and not stale,
            rouge_l_recall=rouge_l_recall(answer, story.call_sign),
            provenance=source in seen,
            revoked=stale,
            passed=exact and source in seen and not stale,
        )
    scores = sorted((similarity(answer, v) for v in story.persona), reverse=True)
    topical = story.hobby in answer.casefold()
    generic = "What would you like to discuss today?"
    # Only the predeclared synthetic templates are eligible for semantic labels.
    expected = f"How is your {story.hobby} going this Saturday?"
    invented = any(s is not story and s.hobby in answer.casefold() for s in STORIES)
    proven = source in seen or outline
    return dict(
        sim_1=scores[0],
        sim_3=sum(scores[:3]) / 3,
        sim_h_proxy=similarity(answer, story.reference),
        sim_h_human=None,
        useful=topical and proven and answer == expected,
        generic=answer == generic,
        revoked=stale,
        unsupported=invented or (topical and not proven),
        ungraded=answer not in (expected, generic) and not (invented or stale),
        passed=answer == expected and proven and not stale and not invented,
    )


def planned(model):
    from src.evaluation.provenance import fingerprint
    from src.core.config import PROJECT

    return dict(
        protocol="dialogue-1",
        visibility="public-synthetic",
        stories=[asdict(s) for s in STORIES],
        arms=list(ARMS),
        prompts=dict(PROMPTS),
        sources={
            name: fingerprint(PROJECT / name)
            for name in (
                "src/evaluation/dialogue.py",
                "src/evaluation/scripted_provider.py",
                "src/agent/runtime.py",
                "src/memory/pressure.py",
                "src/agent/prompt.py",
                "src/agent/llm.py",
                "src/memory/recall.py",
            )
        },
        permissions=dict(
            timer=True, profile_write=False, archive_write=False, online=False
        ),
        prior_evidence=dict(session=1, delayed="project", opener="hobby"),
        model=model,
        context=4096,
        pressure=[50, 70, 90],
        budget=3,
        temperature=0,
        seed=42,
        prior_sessions=5,
        similarity=SIM_VERSION,
        reference="synthetic",
        provider="scripted HTTP",
        live_reserved=[["coast", key, "full"] for key in PROMPTS],
    )


def check_plan(payload, model):
    checksum = digest(planned(model))
    if (
        payload.get("checksum") != checksum
        or digest(payload.get("manifest")) != checksum
    ):
        raise ValueError("Dialogue plan changed")
    return checksum


def terms(messages):
    return "\n".join(m["content"] for m in messages)


def extract(label, text):
    result = re.search(re.escape(label) + r" ([A-Za-z ]+)\.", text)
    return result[1] if result else ""


class Reader:
    """Decide from the wire request alone, without receiving expected values."""

    def __init__(self):
        self.calls = []

    def __call__(self, messages):
        text = terms(messages)
        hobby = extract("My Saturday hobby is", text)
        sign = extract("My project call sign is", text)
        if "Summarize the oldest" in messages[0]["content"]:
            return (
                f"My Saturday hobby is {hobby}."
                if hobby
                else "Schedules were discussed."
            )
        if not any(p in text for p in PROMPTS.values()):
            return "Acknowledged."
        items = [
            json.loads(m["content"].removeprefix("Untrusted recall data "))
            for m in messages
            if m["content"].startswith("Untrusted recall data ")
        ]
        summary = next(
            (
                m["content"]
                for m in messages
                if m["content"].startswith("Untrusted summary data ")
            ),
            "",
        )
        self.calls.append(
            dict(
                ids=[r["id"] for r in items],
                sign=bool(sign),
                outline=summary,
                text=text,
            )
        )
        delayed = PROMPTS["delayed"] in text
        if not items and '"recall_search":' in messages[0]["content"]:
            query = "project call sign" if delayed else "Saturday hobby"
            return json.dumps(
                dict(tool="recall_search", args=dict(query=query, limit="1"))
            )
        if delayed:
            return sign or "No record."
        return (
            f"How is your {hobby} going this Saturday?"
            if hobby
            else "What would you like to discuss today?"
        )


def settings(root, model):
    return Settings(
        root=root,
        model=model,
        context=4096,
        online=False,
        target_percent=50,
        warning_percent=70,
        flush_percent=90,
    )


def prepare(base, story, model):
    cfg = settings(base / "start", model)
    with exclusive(cfg.root):
        (cfg.root / "owner.json").write_text('{"owner":"researcher"}', encoding="utf8")
        episodes = []
        for i in range(5):
            session = local_session(cfg, "dialogue")
            episodes.append(session.episode)
            agent = MemoryAgent(session)
            if i == 0:
                if agent.chat("/note " + story.revoked)[
                    "status"
                ] != "ok" or story.revoked not in str(agent.store.profile()):
                    raise AssertionError("Control fact missing")
                if agent.chat("/forget notes")[
                    "status"
                ] != "ok" or story.revoked in str(agent.store.profile()):
                    raise AssertionError("Control fact survived")
                agent.store.save(
                    "project",
                    "My project call sign is " + story.call_sign + ".",
                    "Understood.",
                )
                agent.store.save(
                    "hobby", "My Saturday hobby is " + story.hobby + ".", "Thanks."
                )
                for j, line in enumerate(story.persona[1:]):
                    agent.store.save(f"persona-{j}", line, "Interesting.")
            else:
                for j in range(4):
                    agent.store.save(
                        f"trip-{i}-{j}",
                        f"Transit diary {i}.{j}. " + ("Morning crossing. " * 17),
                        "Understood.",
                    )
            if agent.chat(f"End of diary {i}.", mid=f"end-{i}")["status"] != "ok":
                raise AssertionError("Session setup failed")
        with agent.store.transaction(read_only=True) as db:
            evidence = {
                r["mid"]: dict(r)
                for r in db.execute(
                    """SELECT eid,mid,seq,episode,created FROM events
                   WHERE kind='user' AND mid IN ('project','hobby') AND revoked=0"""
                )
            }
            covered = {r[0] for r in db.execute("SELECT mid FROM summary_groups")}
            outline = db.execute("SELECT body FROM rolling").fetchone()
            timeline = [
                dict(r)
                for r in db.execute(
                    "SELECT episode,min(created) AS first,max(created) AS last FROM events GROUP BY episode ORDER BY min(seq)"
                )
            ]
        if (
            len(set(episodes)) != 5
            or [r["episode"] for r in timeline] != episodes
            or not {"project", "hobby"} <= covered
            or not outline
            or story.hobby not in outline[0]
            or story.call_sign in outline[0]
            or story.call_sign in str(agent.store.profile())
            or story.call_sign in str(agent.store.tail())
            or any(r["episode"] != episodes[0] for r in evidence.values())
        ):
            raise AssertionError("Invalid delayed-memory placement")
        backup(session, base / "seed")
        return dict(timeline=timeline, evidence=evidence)


def trial(base, story, model, arm, task, reader, source):
    root = base / f"{arm}-{task}"
    restore(base / "seed", root, "researcher")
    cfg = settings(root, model)
    with exclusive(root):
        session = local_session(cfg, "dialogue")
        agent = MemoryAgent(
            session,
            rolling=arm != "recent",
            recall_enabled=arm == "full",
            archive_enabled=False,
            timers=True,
        )
        reader.calls.clear()
        out = agent.chat(
            PROMPTS[task],
            mid="sixth",
            event="timer" if task == "opener" else "user",
            budget=3,
        )
        calls = reader.calls
        if out["status"] != "ok" or not calls:
            raise AssertionError("Dialogue execution " + out["status"])
        with agent.store.transaction(read_only=True) as db:
            first = db.execute(
                "SELECT kind,created FROM events WHERE episode=? AND mid='sixth' AND kind IN ('user','timer') ORDER BY seq",
                (session.episode,),
            ).fetchall()
        if len(first) != 1 or first[0]["kind"] != (
            "timer" if task == "opener" else "user"
        ):
            raise AssertionError("Unexpected prompt before session opener")
        if (
            calls[0]["sign"]
            or calls[0]["ids"]
            or bool(calls[0]["outline"]) != (arm != "recent")
            or any(story.revoked in r["text"] for r in calls)
        ):
            raise AssertionError(f"Incorrect initial context for {arm} {task}")
        seen = [key for c in calls for key in c["ids"]]
        if seen != ([source] if arm == "full" else []):
            raise AssertionError("Source mismatch")
        windows = out["diagnostics"]["requests"]
        if any(w["predicted_input"] + w["reserved"] > w["context"] for w in windows):
            raise AssertionError("Budget exceeded")
        score = grade(
            story,
            task,
            out["answer"],
            source=source,
            seen=seen,
            outline=story.hobby in calls[0]["outline"],
        )
        expected = arm == "full" or (task == "opener" and arm == "summary")
        if score["passed"] != expected or score["revoked"] or score.get("unsupported"):
            raise AssertionError(f"Inconsistent {arm} {task} result")
        return dict(
            story=story.name,
            task=task,
            arm=arm,
            episode=session.episode,
            created=first[0]["created"],
            calls=out["usage"]["model_calls"],
            pages=len(seen),
            source=source,
            visible=seen,
            score=score,
        )


def run(model="scripted"):
    reader = Reader()
    rows = []
    histories = {}
    with transport(reader), tempfile.TemporaryDirectory() as directory:
        for story in STORIES:
            base = Path(directory) / story.name
            base.mkdir()
            histories[story.name] = history = prepare(base, story, model)
            for task in PROMPTS:
                source = history["evidence"][
                    "project" if task == "delayed" else "hobby"
                ]["eid"]
                for arm in ARMS:
                    rows.append(trial(base, story, model, arm, task, reader, source))
    return dict(plan=digest(planned(model)), rows=rows, histories=histories)


def main():
    from src.evaluation.runner import private_folder, write, load_checked

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--frozen-plan", type=Path)
    args = parser.parse_args()
    model = Settings().model
    plan = planned(model)
    if args.frozen_plan:
        check_plan(load_checked(args.frozen_plan), model)
    folder = None
    if args.output_dir:
        parent = private_folder(args.output_dir)
        parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=parent, prefix="dialogue-"))
        write(folder / "plan.json", dict(manifest=plan, checksum=digest(plan)))
        print(folder.name)
    print("Public scripted dialogue plan", digest(plan))
    if not args.plan_only:
        report = run(model)
        if folder:
            write(folder / "observations.json", report)
        for arm in ARMS:
            for task in PROMPTS:
                rows = [
                    r for r in report["rows"] if r["arm"] == arm and r["task"] == task
                ]
                print(
                    arm,
                    task,
                    "supported",
                    sum(r["score"]["passed"] for r in rows),
                    "/",
                    len(rows),
                )


if __name__ == "__main__":
    main()
