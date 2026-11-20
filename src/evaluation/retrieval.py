"""Scorer for public synthetic document trials. Execution never receives a label."""

from hashlib import sha256
import json
import math
import statistics
import subprocess
import sys

from src.core.config import PROJECT
from src.evaluation.dataset import ALLOWED, SOURCES, SUPPORT, digest, retrieval_cases
from src.evaluation.metrics import STAGES, retrieval
from src.retrieval.documents import TOP_K, CUTOFF
from src.retrieval.indexing import CONTRACT

ARMS = ("explicit", "unprefixed")
OLD = "The Juniper trail pass is valid for two days."
FOREIGN = "The racing car which won the rally was a Raven."


def request(documents, questions, mode, model=None):
    if documents and tuple(documents) not in ALLOWED.values():
        raise ValueError("Unknown collection")
    return dict(
        files=[SOURCES[key] for key in documents],
        questions=questions,
        mode=mode,
        model=model,
        previous={},
        foreign=None,
    )


def execute(payload):
    remaining = payload.get("remaining")
    timeout = max(240, 180 * len(payload["questions"]))
    if remaining is not None:
        timeout = min(timeout, remaining)
    completed = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "src.evaluation.search_worker"],
        input=json.dumps(payload),
        text=True,
        encoding="utf8",
        capture_output=True,
        cwd=PROJECT,
        timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError("Synthetic retrieval worker failed")
    result = json.loads(completed.stdout)
    if (
        result["engine"] != "langchain-chroma"
        or result["embedding"] != CONTRACT
        or result["k"] != TOP_K
        or result["cutoff"] != CUTOFF
    ):
        raise ValueError("Changed retrieval contract")
    return result


def fingerprint(text):
    return sha256(text.encode("utf8")).hexdigest()


def resolve(documents, files, *, sources=SOURCES, support=SUPPORT):
    """Resolve version.position to a group only if the exact span provides it."""
    if len(files) != len(documents):
        raise ValueError("Unexpected document count")
    mapping = {}
    versions = set()
    for i, (key, file) in enumerate(zip(documents, files, strict=True)):
        body = sources[key]
        version = file["version"]
        if (
            file["name"] != f"source-{i:04d}.txt"
            or file["sha256"] != fingerprint(body)
            or not version
            or version in versions
            or not file["spans"]
        ):
            raise ValueError("Unrecognized document version")
        versions.add(version)
        end = 0
        for pos, (page, first, last, stamp) in enumerate(file["spans"]):
            if (
                page != 1
                or not 0 <= first < last <= len(body)
                or last <= end
                or body[end:first].strip()
                or fingerprint(body[first:last]) != stamp
            ):
                raise ValueError("Invalid evidence span")
            end = last
            span = f"{key}@{file['sha256']}:{page}:{first}-{last}"
            if key in support and support[key] in body[first:last]:
                span = key
            mapping[f"{version}.{pos}"] = span
        if body[end:].strip():
            raise ValueError("Incomplete evidence spans")
    return mapping


def check_calls(row, mapping):
    calls = row["calls"]
    if row["status"] == "ok" and row["routing"]["retriever_calls"] != len(calls):
        raise ValueError("Missing retrieval trace")
    raw = []
    filtered = []
    packed = set()
    for n, c in enumerate(calls, 1):
        if (
            c["call"] != n
            or c.get("backend") != "chroma"
            or c["score_unit"] != "cosine_similarity"
        ):
            raise ValueError("Unknown search")
        if not c["raw"] and (
            row["status"] != "ok" or not mapping and c.get("eligible") == 0
        ):
            if c["returned"]:
                raise ValueError("Unranked result")
            continue
        if (
            c.get("cutoff") != CUTOFF
            or c["retriever_calls"] != 1
            or c["chroma_queries"] < 1
        ):
            raise ValueError("Wrong retriever")
        scores = [score for _, score in c["raw"]]
        if (
            any(not math.isfinite(x) or not -1.00001 <= x <= 1.00001 for x in scores)
            or sorted(scores, reverse=True) != scores
        ):
            raise ValueError("Invalid ranking")
        if [key for key, score in c["raw"] if score >= CUTOFF] != c["returned"]:
            raise ValueError("Inconsistent filtering")
        for window in c["windows"]:
            selected = window["packed"]
            if [key for key in c["returned"] if key in selected] != selected or [
                key for key in c["returned"] if key not in selected
            ] != window["dropped"]:
                raise ValueError("Inconsistent context")
        if c["windows"]:
            packed.update(c["windows"][-1]["packed"])
        raw.extend(key for key, _ in c["raw"])
        filtered.extend(c["returned"])
    if (set(raw) | set(row["visible"])) - mapping.keys():
        raise ValueError("Unknown source or version")
    if row["status"] == "ok" and (
        set(row["visible"]) != packed or not set(row["visible"]) <= set(filtered)
    ):
        raise ValueError("Final prompt contradicts retrieval")
    return {
        stage: [mapping[key] for key in ids]
        for stage, ids in zip(STAGES, (raw, filtered, row["visible"]), strict=True)
    }


def score(gold, ranked, k):
    top = ranked[:k]
    return dict(
        **retrieval(gold, ranked, k),
        slots=top,
        count=len(top),
        omitted=sorted(set(gold) - set(top)),
        extras=[x for x in top if x not in gold],
    )


def measure(case, row, mapping, arm):
    calls = row["calls"]
    record = dict(
        id=case["id"],
        arm=arm,
        positive=bool(case["gold"]),
        status=row["status"],
        ms=row["ms"],
        calls=calls,
        visible=row["visible"],
        routing=row["routing"],
        stages=None,
    )
    stages = check_calls(row, mapping)
    if row["status"] != "ok" or not calls:
        if not calls and row["status"] == "ok":
            record["status"] = "missing-search"
        return record
    query = case["question"].removeprefix("/ask ")
    for n, c in enumerate(calls):
        if c.get("automatic"):
            if (
                n != 0
                or arm != "unprefixed"
                or not c.get("allowed")
                or row["routing"].get("route") != "grounded"
            ):
                raise ValueError("Unexpected automatic search")
            expected = "automatic"
        else:
            expected = "explicit" if n == 0 and arm == "explicit" else "scripted-tool"
        if c["query"] != query or c["offset"] != n * TOP_K or c["caller"] != expected:
            raise ValueError("Unexpected caller, question or page")
        if (
            n
            and calls[n - 1]["raw"]
            and c["raw"]
            and calls[n - 1]["raw"][-1][1] < c["raw"][0][1]
        ):
            raise ValueError("Page ranking changed")
    record["stages"] = {
        key: score(case["gold"], order, TOP_K) for key, order in stages.items()
    }
    record["pages"] = [
        dict(
            offset=c["offset"],
            raw=[mapping[k] for k, _ in c["raw"]],
            returned=[mapping[k] for k in c["returned"]],
        )
        for c in calls
    ]
    record["beyond_k"] = {key: order[TOP_K:] for key, order in stages.items()}
    record["answer_graded"] = False
    return record


def aggregate(records):
    successful = [r for r in records if r["stages"] is not None]
    positive = [r for r in successful if r["positive"]]
    negative = [r for r in successful if not r["positive"]]
    summary = dict(
        planned=len(records),
        graded=len(successful),
        positive=len(positive),
        negative=len(negative),
        failures=[(r["id"], r["status"]) for r in records if r["stages"] is None],
        calls=sum(len(r["calls"]) for r in records),
        k=TOP_K,
    )
    for stage in STAGES:
        items = [r["stages"][stage] for r in positive]
        returned = sum(x["count"] for x in items)
        repeats = sum(x["duplicates"] for x in items)
        data = dict(
            returned=returned,
            duplicates=repeats,
            duplicate_rate=repeats / returned if returned else None,
            mean_count=returned / len(items) if items else None,
            misses={
                r["id"]: r["stages"][stage]["omitted"]
                for r in positive
                if r["stages"][stage]["omitted"]
            },
            false_returns=sum(r["stages"][stage]["false_retrieval"] for r in negative),
        )
        for key in (
            "recall",
            "precision",
            "hit",
            "complete",
            "rr",
            "ap",
            "ndcg",
            "returned_precision",
        ):
            values = [x[key] for x in items if x[key] is not None]
            data[key] = statistics.fmean(values) if values else None
        data["returned_precision_coverage"] = sum(
            x["returned_precision"] is not None for x in items
        )
        data["false_return_rate"] = (
            data["false_returns"] / len(negative) if negative else None
        )
        summary[stage] = data
    return summary


def calibration(records, cutoffs=(0.30, 0.42, 0.50, 0.60)):
    if not records or any(r["split"] != "calibration" for r in records):
        raise ValueError("Threshold comparison requires calibration data only")
    outcomes = {}
    for cutoff in cutoffs:
        rows = []
        for record in records:
            if not record["stages"]:
                continue
            first = record["calls"][0]
            slots = record["pages"][0]["raw"]
            kept = [
                label
                for label, (_, value) in zip(slots, first["raw"], strict=True)
                if value >= cutoff
            ]
            rows.append(retrieval(record["gold"], kept, TOP_K))
        outcomes[str(cutoff)] = dict(
            successful=len(rows),
            errors=len(records) - len(rows),
            complete=sum(r.get("complete", 0) for r in rows),
            false_returns=sum(r.get("false_retrieval", 0) for r in rows),
        )
    return outcomes


def run(split):
    if split not in ("development", "calibration"):
        raise ValueError("Only development and calibration diagnostics")
    stories = [s for s in retrieval_cases() if s["split"] == split]
    cases = [item for story in stories for item in story["turns"]]
    documents = ALLOWED[split]
    pairs = [(item, arm) for item in cases for arm in ARMS]
    questions = [
        ("/ask " if arm == "explicit" else "") + item["question"].removeprefix("/ask ")
        for item, arm in pairs
    ]
    payload = request(documents, questions, "stages")
    if split == "development":
        i = documents.index("permit")
        prompt = next(c["question"] for c in cases if c["id"] == "permit.0")
        payload["previous"][str(i)] = [OLD, "/ask " + prompt]
        payload["foreign"] = FOREIGN
    result = execute(payload)
    if not result["restarted"]:
        raise ValueError("Process was not restarted")
    files = result["files"]
    mapping = resolve(documents, files)
    records = [
        dict(measure(case, row, mapping, arm), split=split, gold=case["gold"])
        for (case, arm), row in zip(pairs, result["rows"], strict=True)
    ]
    reports = {arm: aggregate([r for r in records if r["arm"] == arm]) for arm in ARMS}
    details = dict(
        visibility="public-synthetic",
        split=split,
        summary=reports,
        records=records,
        documents=list(documents),
        document_digest=digest(files),
        corpus_digest=digest([documents, payload["files"]]),
        **{
            k: result[k]
            for k in (
                "engine",
                "embedding",
                "k",
                "cutoff",
                "context",
                "files",
                "restarted",
            )
        },
    )
    if split == "development":
        (prior,) = result["history"]
        before = prior["files"][-1]
        after = files[i]
        previous = resolve(
            documents,
            prior["files"],
            sources={**SOURCES, "permit": OLD},
            support={**SUPPORT, "permit": OLD},
        )
        if (
            before["source_id"] != after["source_id"]
            or before["version"] == after["version"]
            or "permit" not in check_calls(prior["observation"], previous)["used"]
            or not result["foreign"]
            or any(row["version"] == result["foreign"] for row in files)
        ):
            raise ValueError("Scope or correction control failed")
        details.update(before=prior, cross_owner_checked=True)
    else:
        details["thresholds"] = calibration(
            [r for r in records if r["arm"] == "explicit"]
        )
    return details
