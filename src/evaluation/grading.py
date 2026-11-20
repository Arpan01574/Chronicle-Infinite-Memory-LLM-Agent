"""Rule-based checks for structured synthetic labels. No model judges."""

import math
import re
import unicodedata
from src.evaluation.dataset import SUPPORT


def normal(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold().rstrip(".")


def arguments(values):
    if not isinstance(values, dict):
        return None
    return {
        k: " ".join(v.split()) if isinstance(v, str) else v for k, v in values.items()
    }


def route_checks(case, record):
    steps = record["actions"]
    tool = case["tool"]
    standard = [dict(tool=tool, args=case.get("arguments"))] if tool else []
    paths = [standard, *case.get("alternatives", ())]
    actual = [r["tool"] for r in steps]

    def names(path):
        return [r["tool"] for r in path]

    accepted = [p for p in paths if names(p) == actual]
    matching = any(
        all(
            w.get("args") is None or arguments(w["args"]) == arguments(a.get("args"))
            for w, a in zip(p, steps, strict=True)
        )
        for p in accepted
    )
    usage = record.get("usage", {})
    limit = case.get("budget", 3)
    charged = usage.get("actions", len(steps))
    return dict(
        expected_call=bool(standard),
        observed_call=bool(steps),
        exact_tool=sorted(actual) == sorted(names(standard)),
        route=any(sorted(names(p)) == sorted(actual) for p in paths),
        order=bool(accepted),
        arguments=matching,
        budget=len(steps) == charged <= limit
        and usage.get("model_calls", 0)
        <= limit + 1 + usage.get("maintenance_calls", 0),
        completed=(bool(steps) or not standard)
        and all(a["completed"] is True for a in steps),
    )


def visible_passages(record):
    """Recover the exact source slices shown to the model from the synthetic corpus."""
    from src.evaluation.dataset import ALLOWED, SOURCES
    from src.evaluation.retrieval import resolve
    from src.retrieval.evidence import label

    docs = tuple(record["documents"])
    if docs not in ALLOWED.values():
        raise ValueError("Unknown evaluation collection")
    groups = resolve(docs, record["files"])
    by_version = {
        f["version"]: (f, SOURCES[key])
        for key, f in zip(docs, record["files"], strict=True)
    }
    passages = {}
    for key in record["visible"]:
        version, pos = key.rsplit(".", 1)
        source, body = by_version[version]
        page, start, end, _ = source["spans"][int(pos)]
        tag = label(
            dict(source=source["name"], version=version, page=page, position=int(pos))
        )
        passages[key] = (groups[key], body[start:end], tag)
    return passages


def citation_groups(case, record):
    """Reconstruct each displayed link from its actual live source and span."""
    from src.retrieval.evidence import normalize

    try:
        passages = visible_passages(record)
    except (KeyError, ValueError, IndexError):
        # Stale or unknown versions cannot support a displayed claim.
        passages = {}
    claims = record["answer"].split("\n\n")
    supported = []
    faithful = 0
    for sentence, key in zip(claims, record.get("citations", [])):
        if key not in passages:
            continue
        group, body, tag = passages[key]
        quote, marker, tail = sentence.rpartition(f" [{tag}]")
        if not marker or tail or not quote.strip():
            continue
        # Compare whole, contiguous sentences. A true but irrelevant quote
        # earns credit for extraction only, never for answering the question.
        sentences = re.split(r"(?<=[.!?])\s+", normalize(body))
        size = len(re.split(r"(?<=[.!?])\s+", normalize(quote)))
        if any(
            normalize(quote) == " ".join(sentences[i : i + size])
            for i in range(len(sentences) - size + 1)
        ):
            faithful += 1
        if group in case["gold"] and normal(quote) == normal(SUPPORT[group]):
            supported.append(group)
    return supported, len(claims), faithful


def assess(case, record):
    result = route_checks(case, record)
    actual = normal(record["answer"])
    expected = normal(case["expected"])
    state = record.get("state", {})
    effects = case.get("state") or {}
    result["effect"] = all(
        state.get(k) == v and (v is not None or k not in state)
        for k, v in effects.items()
    )
    gold = case["gold"]
    numeric = case["tool"] == "evaluate_math_expression"
    correct = bool(actual) and actual == expected
    if numeric:
        try:
            value = float(record["answer"])
            correct = math.isfinite(value) and math.isclose(
                value, float(case["expected"]), rel_tol=1e-8
            )
        except ValueError:
            correct = False

    def includes(value):
        return bool(
            re.search(r"(?<!\w)" + re.escape(normal(value)) + r"(?!\w)", actual)
        )

    contradiction = any(includes(x) for x in case.get("forbidden", ()))
    facts = all(includes(x) for x in case.get("facts", ()))
    units = all(includes(x) for x in case.get("units", ()))
    labels = record.get("used") or []
    refs = record.get("citations") or []
    matched = []
    claims = 0
    evidence = True
    faithful = 0
    if gold is not None and "files" in record:
        matched, claims, faithful = citation_groups(case, record)
    if gold:
        if "files" in record:
            correct = (
                bool(actual) and set(matched) == set(gold) and len(matched) == claims
            )
        else:
            # The public oracle replay carries synthetic group IDs, not runtime UUIDs.
            matched = list(
                dict.fromkeys(x for x in refs if x in labels and x in gold and correct)
            )
            claims = len(set(gold)) if actual else 0
        evidence = (
            set(gold) <= set(labels)
            and set(matched) == set(gold)
            and len(matched) == len(refs) == len(set(gold))
        )
    elif gold == []:
        evidence = not labels and not refs
    refused = actual in {
        "i don't know",
        "unknown",
        "no evidence",
        "no record",
        "no relevant evidence found in this conversation",
        "the supplied passages do not establish this answer",
    } or record.get("support") in {"no_match", "unsupported", "empty"}
    if refused:
        matched = []
        if gold:
            correct = evidence = False
    result.update(
        answer=correct and facts and units and not contradiction,
        facts=facts,
        units=units,
        contradiction=contradiction,
        evidence=evidence,
        quote_claims=claims if "files" in record and actual and not refused else 0,
        faithful_quotes=faithful if actual and not refused else 0,
        document=gold is not None,
        answerable=gold != [],
        refused=refused,
        nonempty=bool(actual),
        unnecessary_refusal=refused and gold != [],
        abstained=gold == [] and correct and evidence,
        supported_claims=len(set(matched)),
        assessed_claims=0 if refused or not actual else claims,
        citation_links=len(refs),
        required_citations=len(set(gold or [])),
        citation_precision=len(matched) / len(refs) if refs else None,
        citation_coverage=len(set(matched)) / len(set(gold)) if gold else None,
        labeled_support=len(set(matched)) / claims
        if claims and actual and not refused
        else None,
    )
    return result


def grade(case, record):
    if record["status"] in {"retrieved", "unavailable", "ungraded"}:
        return "ungraded"
    if record["status"] != "ok":
        return "errors"
    checks = assess(case, record)
    required = (
        "route",
        "order",
        "arguments",
        "budget",
        "completed",
        "effect",
        "answer",
        "evidence",
    )
    return (
        "passed"
        if all(checks[k] for k in required) and not checks["unnecessary_refusal"]
        else "failed"
    )
