"""Original, synthetic scenarios. No model imports, file reads or sampling on import."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import random
import re
from difflib import SequenceMatcher

VERSION = "chronicle-2"
GROUPS = ("development", "calibration", "test")
TAGS = (
    "Memory",
    "Math",
    "Knowledge Base",
    "Tool Routing",
    "Coding",
    "World QA",
    "Background",
)

# Source keys, split assignments and support annotations belong to the scorer.
# Each execution receives opaque filenames and only that scope's source text.
SOURCES = {
    "lark": ("The harbor office keeps a register of tides and maintenance visits. " * 9)
    + "The Lark ferry leaves from dock eight.",
    "lark-time": "The Lark ferry departs at 9 am.",
    "lark-office": "For ferry reservations the Lark ticket office uses desk three.",
    "reed": "Reed boats return to pier six.",
    "permit": "The Juniper trail pass is valid for five days.",
    "harbor": "Harbor library opens at noon.",
    "orchid": "Orchid Bay closes on Mondays.",
    "dock": "The Silver quay accepts freight until sunset.",
    "ticket": "Harbor library charges three credits for replacement cards.",
    "wind": "The wind farm has six turbines.",
    "mill": "The Raven flour mill has five grinding stones.",
    "oats": "Golden fields are harvested in September.",
}
ALLOWED = {
    "development": ("lark", "lark-time", "lark-office", "reed", "permit"),
    "calibration": ("harbor", "orchid", "dock", "ticket"),
    "test": ("wind", "mill", "oats"),
}
SUPPORT = {
    "lark": "The Lark ferry leaves from dock eight.",
    "lark-time": "The Lark ferry departs at 9 am.",
    "permit": "The Juniper trail pass is valid for five days.",
    "harbor": "Harbor library opens at noon.",
    "ticket": "Harbor library charges three credits for replacement cards.",
    "orchid": "Orchid Bay closes on Mondays.",
    "wind": "The wind farm has six turbines.",
}

# Explicit relationships also cover prompts that do not share many words.
# Values identify the entity, question template and source lineage.
RELATIONS = {
    "name": ("inez-ada", "identity-change", "profile-history"),
    "area": ("rectangle", "multiply", "geometry"),
    "root": ("radical", "square-root", "radicals"),
    "lark": ("lark", "departure-dock", "lark-schedule"),
    "lark-pair": ("lark", "joint-departure", "lark-schedule"),
    "lark-alt": ("lark", "departure-dock", "lark-schedule"),
    "permit": ("juniper", "permit-duration", "park-bulletin"),
    "absent": ("rally", "winner", "rally-news"),
    "tuple": ("tuple", "literal", "python"),
    "capital": ("france", "capital", "geography"),
    "note": ("captain", "inline-extraction", "captain-log"),
    "harbor": ("harbor", "opening-time", "harbor-rules"),
    "card": ("harbor", "opening-and-fee", "harbor-rules"),
    "orchid": ("orchid", "closed-weekday", "bay-schedule"),
    "no-map": ("volcano", "altitude", "volcano-map"),
    "wind": ("wind", "turbine-count", "wind-survey"),
    "rotation": ("rotation", "divide", "rotation-angles"),
    "unseen": ("sonnet", "author", "poetry"),
    "pref": ("reader", "preference-recall", "reading-notes"),
}
SOURCE_ENTITY = {"lark-time": "lark", "lark-office": "lark", "ticket": "harbor"}


def turn(
    question,
    expected,
    tool=None,
    *,
    gold=None,
    state=None,
    arguments=None,
    facts=(),
    units=(),
    forbidden=(),
    alternatives=(),
    budget=3,
):
    if tool == "evaluate_math_expression" and question.startswith("/calc "):
        arguments = {"expression": question[6:].strip()}
    if tool == "update_core_memory" and state:
        field, value = next(iter(state.items()))
        append = isinstance(value, list)
        arguments = dict(
            field=field,
            value=value[-1] if append else value,
            operation="append" if append else "replace",
        )
    return dict(
        question=question,
        expected=expected,
        tool=tool,
        gold=gold,
        state=state,
        arguments=arguments,
        facts=list(facts),
        units=list(units),
        forbidden=list(forbidden),
        alternatives=list(alternatives),
        budget=budget,
    )


def scenario(key, split, category, *turns, risk="normal"):
    entity, template, lineage = RELATIONS.get(key, (key, key, key))
    return dict(
        id=key,
        family=lineage,
        split=split,
        category=category,
        risk=risk,
        entity=entity,
        template=template,
        lineage=lineage,
        paraphrase="lark" if key == "lark-alt" else key,
        visibility="public-synthetic",
        documents=list(ALLOWED[split]) if category == "Knowledge Base" else [],
        turns=[dict(t, id=f"{key}.{i}") for i, t in enumerate(turns)],
    )


def corpus():
    memory = "update_core_memory"
    math_tool = "evaluate_math_expression"
    return [
        scenario(
            "name",
            "development",
            "Memory",
            turn(
                "My name is Inez Park",
                "Profile updated.",
                memory,
                state={"name": "Inez Park"},
            ),
            turn("What is my full name? Reply only with my name.", "Inez Park"),
            turn(
                "/name Ada Roy", "Profile updated.", memory, state={"name": "Ada Roy"}
            ),
            turn(
                "/forget name",
                "Profile field forgotten. Conversation context cleared across your workspace. Visible chat history remains.",
                state={"name": None},
            ),
            risk="update",
        ),
        scenario("area", "development", "Math", turn("/calc 12 * 7", "84", math_tool)),
        scenario(
            "root",
            "development",
            "Tool Routing",
            turn("/calc sqrt(144)", "12", math_tool),
        ),
        scenario(
            "lark",
            "development",
            "Knowledge Base",
            turn(
                "/ask Which dock does the Lark ferry use? Reply with the dock only.",
                "dock eight",
                gold=["lark"],
            ),
        ),
        scenario(
            "absent",
            "development",
            "Knowledge Base",
            turn(
                "/ask Which racing car won the rally?",
                "No relevant evidence found in this conversation.",
                gold=[],
            ),
            risk="abstain",
        ),
        scenario(
            "tuple",
            "development",
            "Coding",
            turn("Give only the Python literal for an empty tuple.", "()"),
        ),
        scenario(
            "capital",
            "development",
            "World QA",
            turn("Which city is the capital of France? City only.", "Paris"),
        ),
        scenario(
            "note",
            "development",
            "Background",
            turn("The fictional captain is Jo. Give the captain's name only.", "Jo"),
        ),
        scenario(
            "harbor",
            "calibration",
            "Knowledge Base",
            turn(
                "/ask When does Harbor library open? Time only.",
                "noon",
                gold=["harbor"],
            ),
        ),
        scenario(
            "orchid",
            "calibration",
            "Knowledge Base",
            turn(
                "/ask What weekday is Orchid Bay closed? Day only.",
                "Mondays",
                gold=["orchid"],
            ),
        ),
        scenario(
            "no-map",
            "calibration",
            "Knowledge Base",
            turn(
                "/ask What is the volcano's height?",
                "No relevant evidence found in this conversation.",
                gold=[],
            ),
            risk="abstain",
        ),
        scenario(
            "wind",
            "test",
            "Knowledge Base",
            turn(
                "/ask Count the turbines at the wind farm. Number word only.",
                "six",
                gold=["wind"],
            ),
        ),
        scenario("rotation", "test", "Math", turn("/calc 360 / 4", "90", math_tool)),
        scenario(
            "unseen",
            "test",
            "Knowledge Base",
            turn(
                "/ask Who wrote the sonnet?",
                "No relevant evidence found in this conversation.",
                gold=[],
            ),
            risk="abstain",
        ),
        scenario(
            "pref",
            "test",
            "Memory",
            turn(
                "I prefer brief answers",
                "Profile updated.",
                memory,
                state={"preferences": ["brief answers"]},
            ),
            turn("Repeat my recorded response preference verbatim.", "brief answers"),
            risk="restart",
        ),
    ]


def retrieval_cases():
    rows = [row for row in corpus() if row["category"] == "Knowledge Base"]
    rows.extend(
        [
            scenario(
                "lark-alt",
                "development",
                "Knowledge Base",
                turn(
                    "Where do passengers board the Lark ferry?",
                    "dock eight",
                    gold=["lark"],
                ),
            ),
            scenario(
                "lark-pair",
                "development",
                "Knowledge Base",
                turn(
                    "Give the Lark ferry departure time and dock.",
                    "9 am, dock eight",
                    gold=["lark-time", "lark"],
                ),
                risk="multi",
            ),
            scenario(
                "permit",
                "development",
                "Knowledge Base",
                turn(
                    "How long does a Juniper trail pass remain valid?",
                    "five days",
                    gold=["permit"],
                ),
                risk="correction",
            ),
            scenario(
                "card",
                "calibration",
                "Knowledge Base",
                turn(
                    "Give the Harbor library opening time and card replacement charge.",
                    "noon, three credits",
                    gold=["harbor", "ticket"],
                ),
                risk="multi",
            ),
        ]
    )
    inventory(rows)
    return rows


def normalized(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def inventory(items):
    ids = set()
    families = {}
    groups = set()
    origins = {}
    prompts = {}
    sources = {}
    related = {}
    contents = {}

    def bind(kind, key, split):
        identity = key if kind == "pattern" else normalized(key or "")
        if not identity or related.setdefault((kind, identity), split) != split:
            raise ValueError("Split leakage in " + kind)

    for split, labels in ALLOWED.items():
        for label in labels:
            bind("source", label, split)
            bind("entity", SOURCE_ENTITY.get(label, label), split)
            passage = normalized(SOURCES[label])
            if not passage or any(
                s != split and SequenceMatcher(None, passage, p).ratio() > 0.92
                for p, s in contents.items()
            ):
                raise ValueError("Source leakage")
            contents[passage] = split
            if label in SUPPORT and SUPPORT[label] not in SOURCES[label]:
                raise ValueError("Unresolvable support")
    counts = Counter()
    for row in items:
        key, split = row["id"], row["split"]
        if (
            not key
            or not re.fullmatch("[a-z0-9-]+", key)
            or key in ids
            or split not in GROUPS
            or row["category"] not in TAGS
            or not row["turns"]
        ):
            raise ValueError("Invalid scenario")
        ids.add(key)
        if row.get("visibility") != "public-synthetic":
            raise ValueError("Public fixtures require a public label")
        for kind in ("family", "entity", "template", "lineage", "paraphrase"):
            bind(kind, row.get(kind), split)
        expected = list(ALLOWED[split]) if row["category"] == "Knowledge Base" else []
        if row["documents"] != expected:
            raise ValueError("Document scope or distractors changed")
        if families.setdefault(row["family"], split) != split:
            raise ValueError("Family leak")
        groups.add(split)
        for n, item in enumerate(row["turns"]):
            if (
                item["id"] != f"{key}.{n}"
                or not item["expected"].strip()
                or not item["question"].strip()
            ):
                raise ValueError("Invalid turn")
            prompt = normalized(item["question"])
            bind(
                "pattern",
                re.sub(r"\d+", "#", " ".join(item["question"].casefold().split())),
                split,
            )
            if any(
                s != split and SequenceMatcher(None, prompt, p).ratio() > 0.92
                for p, s in prompts.items()
            ):
                raise ValueError("Prompt leakage")
            prompts[prompt] = split
            for label in item["gold"] or []:
                if (
                    label not in expected
                    or label not in SUPPORT
                    or sources.setdefault(label, split) != split
                ):
                    raise ValueError("Evidence leakage")
            counts[f"{split} / {row['category']} / {row['risk']}"] += 1
            grade = (
                "other"
                if item["gold"] is None
                else "answerable"
                if item["gold"]
                else "absent"
            )
            origins[grade] = origins.get(grade, 0) + 1
    if groups != set(GROUPS):
        raise ValueError("Missing split")
    return dict(
        version=VERSION,
        hash=digest([VERSION, items, SOURCES, ALLOWED, SUPPORT]),
        visibility="public-synthetic",
        families=len(families),
        scenarios=len(ids),
        turns=sum(counts.values()),
        by_slice=dict(counts),
        evidence=origins,
    )


def plan(
    items,
    suite="regression",
    seed=42,
    limit=None,
    budget=None,
    seconds=30,
    *,
    repeats=1,
):
    info = inventory(items)
    group = {
        "regression": "development",
        "smoke": "development",
        "calibration": "calibration",
        "heldout": "test",
    }[suite]
    rows = sorted((r for r in items if r["split"] == group), key=lambda r: r["id"])
    total = sum(len(r["turns"]) for r in rows)
    if type(repeats) != int or not 1 <= repeats <= 100 or type(seed) != int:
        raise ValueError("Invalid trial settings")
    if limit is not None and (type(limit) != int or not 1 <= limit <= total * repeats):
        raise ValueError("Limit outside available turns")
    if (
        not math.isfinite(seconds)
        or seconds <= 0
        or budget is not None
        and (not math.isfinite(budget) or budget <= 0)
    ):
        raise ValueError("Invalid time budget")
    capacity = (
        min(
            limit or total * repeats,
            int(budget // seconds) if budget is not None else total * repeats,
        )
        // repeats
    )
    rng = random.Random(seed)
    rng.shuffle(rows)
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["risk"] == "normal", row["category"])].append(row)
    chosen = []
    while buckets:
        for key in sorted(buckets, key=lambda k: (k[0], -len(buckets[k]))):
            row = buckets[key].pop()
            if len(row["turns"]) <= capacity:
                chosen.append(row)
                capacity -= len(row["turns"])
            if not buckets[key]:
                del buckets[key]
    if not chosen:
        raise ValueError("No complete scenario fits")
    count = sum(len(r["turns"]) for r in chosen) * repeats
    selected = {r["id"] for r in chosen}
    coverage = {}
    for row in rows:
        group_id = f"{row['category']} / {row['risk']}"
        group_counts = coverage.setdefault(group_id, dict(eligible=0, selected=0))
        group_counts["eligible"] += 1
        group_counts["selected"] += int(row["id"] in selected)
    return dict(
        version=VERSION,
        dataset=info["hash"],
        seed=seed,
        suite=suite,
        limit=limit,
        budget=budget,
        repeats=repeats,
        seconds_per_turn=seconds,
        visibility=info["visibility"],
        coverage=coverage,
        weights={r["id"]: 1 / len(chosen) for r in chosen},
        exclusions={
            r["id"]: "other split" if r["split"] != group else "capacity"
            for r in items
            if r["id"] not in selected
        },
        arms=["reference", "candidate"],
        max_retries=0,
        trials=len(chosen) * repeats,
        ids=[r["id"] for r in chosen],
        omitted=sorted({r["id"] for r in rows} - {r["id"] for r in chosen}),
        turns=count,
        estimated_seconds=count * seconds,
    )
