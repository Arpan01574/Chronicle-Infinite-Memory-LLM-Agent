"""Evidence, turn and scenario metrics computed from complete planned records."""

import math
import statistics
import random
from collections import Counter, defaultdict
from src.evaluation.dataset import digest
from src.evaluation.grading import assess, grade

RULES = "strict-4"
STAGES = ("raw", "returned", "used")


def retrieval(gold, ranked, k):
    if k < 1:
        raise ValueError("Positive rank required")
    if gold is None or ranked is None:
        return None
    expected = set(gold)
    top = ranked[:k]
    if not expected:
        return {"false_retrieval": int(bool(top))}
    # A duplicate consumes a rank but never earns another hit.
    seen = set()
    ranks = []
    for rank, doc in enumerate(top, 1):
        if doc in expected and doc not in seen:
            ranks.append(rank)
        seen.add(doc)
    hits = len(ranks)
    unique = len(set(top))
    ideal = min(k, len(expected))
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    best = sum(1 / math.log2(rank + 1) for rank in range(1, ideal + 1))
    return dict(
        hit=int(hits > 0),
        complete=int(hits == len(expected)),
        recall=hits / len(expected),
        precision=hits / k,
        returned_precision=hits / unique if unique else None,
        context_f1=2 * hits / (unique + len(expected)),
        rr=1 / ranks[0] if ranks else 0,
        ap=sum(i / rank for i, rank in enumerate(ranks, 1)) / ideal,
        ndcg=dcg / best,
        duplicates=len(top) - len(set(top)),
    )


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    idx = (len(sorted_values) - 1) * p
    a = int(idx)
    return sorted_values[a] + (idx - a) * (
        sorted_values[math.ceil(idx)] - sorted_values[a]
    )


TERMINALS = (
    "unavailable",
    "timeout",
    "cancelled",
    "errors",
    "ungraded",
    "failed",
    "passed",
)


def counts(trials):
    tally = Counter(t["outcome"] for t in trials)
    if set(tally) - set(TERMINALS):
        raise ValueError("Unknown outcome")
    finished = sorted(
        t["ms"] for t in trials if t["outcome"] in {"passed", "failed", "ungraded"}
    )
    slow = [
        t["ms"] for t in trials if t["outcome"] in {"errors", "timeout", "cancelled"}
    ]
    planned = len(trials)
    return dict(
        planned=planned,
        attempted=planned - tally["unavailable"],
        finished=len(finished),
        graded=tally["passed"] + tally["failed"],
        **{k: tally[k] for k in TERMINALS},
        success_rate=tally["passed"] / planned
        if tally["passed"] + tally["failed"]
        else None,
        p50=percentile(finished, 0.50),
        p95=percentile(finished, 0.95),
        p99=percentile(finished, 0.99),
        mean_ms=statistics.fmean(finished) if finished else None,
        failed_ms=sum(slow),
        slowest_failure_ms=max(slow, default=None),
    )


def summarize(manifest, rows, data):
    from src.evaluation.dataset import inventory
    from src.retrieval.documents import TOP_K
    from src.evaluation.quality import answers, generation, ranking

    if inventory(data)["hash"] != manifest["dataset"]:
        raise ValueError("Dataset changed")
    ids = manifest["ids"]
    if not ids or len(set(ids)) != len(ids) or set(ids) - {s["id"] for s in data}:
        raise ValueError("Unknown or duplicate scenario")
    repeats = manifest.get("repeats", 1)
    if type(repeats) != int or repeats < 1 or repeats > len(rows):
        raise ValueError("Invalid repeats")
    cases = {
        (item["id"], n): (story, item)
        for story in data
        if story["id"] in ids
        for item in story["turns"]
        for n in range(1, repeats + 1)
    }
    by_id = {(r["id"], r.get("trial", 1)): r for r in rows}
    if (
        len(rows) != manifest["turns"]
        or len(rows) != len(by_id)
        or by_id.keys() != cases.keys()
        or any(type(r.get("trial", 1)) != int for r in rows)
    ):
        raise ValueError("Incomplete or duplicate result set")
    outcomes = Counter(dict(passed=0, failed=0, errors=0, ungraded=0))
    matrix = Counter(dict(tp=0, tn=0, fp=0, fn=0))
    groups = {}
    scenarios = defaultdict(list)
    checks = {}
    traces = {}
    all_turns = []
    by_category = defaultdict(list)
    totals = Counter()
    tool_trials = []
    effect_trials = []
    for (key, n), (story, case) in cases.items():
        row = by_id[key, n]
        if row["case_hash"] != digest(case) or row["rules"] != RULES:
            raise ValueError("Scorer or label mismatch")
        ms = row["ms"]
        if type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0:
            raise ValueError("Invalid duration")
        status = row["status"]
        outcome = grade(case, row)
        outcomes[outcome] += 1
        group = story["category"]
        groups.setdefault(group, Counter())[outcome] += 1
        category = (
            status if status in ("unavailable", "cancelled", "timeout") else outcome
        )
        observation = dict(ms=ms, outcome=category)
        scenarios[story["id"], n].append(observation)
        all_turns.append(observation)
        by_category[group].append(observation)
        identity = key if repeats == 1 else f"{key}/{n}"
        # A timeout with no recorded action gives no evidence about routing.
        # Every attempt still contributes to outcomes and reliability.
        if status == "ok":
            expected = bool(case["tool"])
            actual = bool(row["actions"])
            matrix[("t" if expected == actual else "f") + ("p" if actual else "n")] += 1
            decision = assess(case, row)
            checks[identity] = decision
            if expected or actual:
                tool_trials.append(decision)
            if case.get("state"):
                effect_trials.append(decision["effect"])
            for field in (
                "supported_claims",
                "assessed_claims",
                "citation_links",
                "required_citations",
                "unnecessary_refusal",
                "abstained",
            ):
                totals[field] += decision[field]
        if case["gold"] is not None:
            if status in {"ok", "retrieved"} and (
                not set(row.get("used") or []) <= set(row.get("returned") or [])
                or not set(row.get("returned") or []) <= set(row.get("raw") or [])
            ):
                raise ValueError("Inconsistent evidence stages")
            traces[identity] = {
                phase: retrieval(case["gold"], row.get(phase), TOP_K)
                if status in ("ok", "retrieved")
                else None
                for phase in STAGES
            }
    trials = []
    success = {}
    for story in data:
        if story["id"] not in ids:
            continue
        key = story["id"]
        results = []
        for n in range(1, repeats + 1):
            group = scenarios[key, n]
            state = next(k for k in TERMINALS if any(r["outcome"] == k for r in group))
            passed = int(state == "passed") if state in {"passed", "failed"} else None
            results.append(passed)
            trials.append(
                dict(
                    family=story["family"],
                    scenario=key,
                    trial=n,
                    outcome=state,
                    ms=sum(r["ms"] for r in group),
                    success=passed,
                )
            )
        success[key] = None if None in results else int(all(results))
    scenarios_summary = counts(trials)
    turns = counts(all_turns)
    tp, fp, fn = matrix["tp"], matrix["fp"], matrix["fn"]

    def ratio(num, den):
        return num / den if den else None

    return dict(
        counts=dict(outcomes, planned=len(rows)),
        categories=groups,
        routing=matrix,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        p50=turns["p50"],
        p95=turns["p95"],
        chats={k: len(scenarios[k, 1]) for k in ids},
        success=success,
        retrieval=traces,
        context_at_k=dict(
            k=TOP_K,
            **{phase: ranking([r[phase] for r in traces.values()]) for phase in STAGES},
        ),
        answers=answers(list(checks.values())),
        generation=generation(rows),
        scenario_counts=scenarios_summary,
        trials=trials,
        turn_counts=turns,
        slices={name: counts(values) for name, values in by_category.items()},
        repeat_reliability=dict(
            all_passed=sum(v == 1 for v in success.values()), planned=len(ids)
        ),
        checks=checks,
        tool_checks={
            key: [sum(d[key] for d in tool_trials), len(tool_trials)]
            for key in (
                "exact_tool",
                "route",
                "order",
                "arguments",
                "budget",
                "completed",
            )
        },
        effect_checks=[sum(effect_trials), len(effect_trials)],
        claim_counts=dict(totals),
        citation_precision=ratio(totals["supported_claims"], totals["citation_links"]),
        citation_coverage=ratio(
            totals["supported_claims"], totals["required_citations"]
        ),
        labeled_support=ratio(totals["supported_claims"], totals["assessed_claims"]),
        undefined="No eligible observations for this measure",
    )


def paired(report):
    summary = report["summary"]
    manifest = report["manifest"]
    if "trials" not in summary:
        if report["mode"] != "offline" or "rows" in report:
            raise ValueError("Trial identities missing")
        return {(k, k, 1): v for k, v in summary["success"].items()}
    results = {}
    for trial in summary["trials"]:
        key, n = trial["scenario"], trial["trial"]
        identity = (trial["family"], key, n)
        value = trial["success"]
        if report["mode"] == "retrieval":
            traces = summary["retrieval"]
            suffix = f"/{n}" if manifest.get("repeats", 1) > 1 else ""
            stages = [
                trace["returned"]
                for name, trace in traces.items()
                if name.startswith(key + ".") and name.endswith(suffix)
            ]
            if not stages or None in stages:
                raise ValueError("Missing retrieval evidence")
            value = int(
                all(
                    v.get("complete") == 1 or v.get("false_retrieval") == 0
                    for v in stages
                )
            )
        if identity in results or value not in (0, 1):
            raise ValueError("Missing or invalid pair")
        results[identity] = value
    return results


def compare(left, right, seed=42):
    if "rows" in left or "rows" in right:
        from src.evaluation.runner import verified

        left, right = verified(left), verified(right)
    if left["manifest"] != right["manifest"] or left["mode"] != right["mode"]:
        raise ValueError("Incompatible plans")
    if "arm" in left or "arm" in right:
        if {left.get("arm"), right.get("arm")} != set(left["manifest"]["arms"]):
            raise ValueError("Select both distinct comparison arms")
    a, b = paired(left), paired(right)
    manifest = left["manifest"]
    planned = {
        (key, n)
        for key in manifest["ids"]
        for n in range(1, manifest.get("repeats", 1) + 1)
    }
    if (
        not a
        or set(a) != set(b)
        or {(key, n) for _, key, n in a} != planned
        or len(a) != len(planned)
    ):
        raise ValueError("Unmatched scenarios")
    delta = []
    families = defaultdict(list)
    for identity in sorted(a):
        change = b[identity] - a[identity]
        delta.append(change)
        families[identity[0]].append(change)
    bounds = None
    if (
        len(families) >= 20
        and len(set(statistics.mean(group) for group in families.values())) > 1
    ):
        rng = random.Random(seed)
        groups = list(families.values())
        trials = sorted(
            statistics.mean(
                x for group in rng.choices(groups, k=len(groups)) for x in group
            )
            for _ in range(2000)
        )
        bounds = [percentile(trials, 0.025), percentile(trials, 0.975)]
    return dict(
        wins=delta.count(1),
        ties=delta.count(0),
        losses=delta.count(-1),
        delta=statistics.mean(delta),
        interval=bounds,
        seed=seed,
        pairs=len(delta),
        families=len(families),
        outcome="retrieval" if left["mode"] == "retrieval" else "scenario",
        inference="paired family bootstrap" if bounds else "inconclusive",
    )
