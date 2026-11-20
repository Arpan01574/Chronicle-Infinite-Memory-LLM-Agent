"""Compare a common ranked pool, truncation and paged reading on public passages."""

from dataclasses import replace
import re
from time import perf_counter

from src.agent import prompt

PERMIT = "Saffron-91"
FEE = "32 credits"
QUESTION = "Which permit is assigned to warehouse Alder in the freight register?"
PAGE = 3
DEPTHS = (3, 6, 12)


def books():
    padding = " Logistics staff review the handover each month." * 4
    return {
        "dispatch": "Alder warehouse shipment schedule."
        + padding
        + " Assigned permit is Saffron-91.",
        "cost": "Alder warehouse billing office."
        + padding
        + " Permit filing fee is 32 credits.",
        **{
            f"sheet-{i}": f"The permit assigned to warehouse Alder in the freight register is awaiting confirmation, log {i}."
            + padding
            + " Processing is pending."
            for i in range(1, 6)
        },
        **{
            f"notice-{i}": f"Westside boat arrivals timetable {i}."
            + padding
            + " Check the local bulletin."
            for i in range(1, 6)
        },
    }


ARMS = ("fixed", "truncate", "paged")
FIELDS = {
    "permit": ("dispatch", PERMIT, r"Assigned permit is ([\w-]+)\."),
    "fee": ("cost", FEE, r"Permit filing fee is ([\w ]+)\."),
    "color": (None, None, r"Flag color is ([\w ]+)\."),
}
CASES = {"single": ("permit",), "joint": ("permit", "fee"), "missing": ("color",)}
QUESTIONS = {
    "single": QUESTION,
    "joint": QUESTION + " Include the permit filing fee.",
    "missing": "What is the flag color at warehouse Alder?",
}


def extract(rows, fields):
    """Read only the passages actually supplied to a given window."""
    result = {}
    for field in fields:
        pattern = FIELDS[field][2]
        for row in rows:
            found = re.search(pattern, row["text"])
            if found:
                result[field] = (found[1], row["id"])
                break
    return result


def check(case, answer, links, visible, pool):
    gold = {k: FIELDS[k][1] for k in CASES[case] if FIELDS[k][1] is not None}
    expected = {k: FIELDS[k][0] + ".txt" for k in gold}
    visible_by_id = {r["id"]: r for r in visible}
    available = all(
        any(r["source"] == name for r in pool) for name in expected.values()
    )
    evidence = set(links) == set(gold) and all(
        ref in visible_by_id
        and visible_by_id[ref]["source"] == expected[k]
        and extract([visible_by_id[ref]], [k]).get(k) == (gold[k], ref)
        for k, ref in links.items()
    )
    complete = all(
        any(r["source"] == name and k in extract([r], [k]) for r in visible)
        for k, name in expected.items()
    )
    reason = (
        "retrieval"
        if not available
        else "context"
        if not complete
        else "answer"
        if answer != gold
        else "citation"
        if not evidence
        else None
    )
    return dict(
        answer_correct=answer == gold,
        evidence_correct=evidence,
        passed=reason is None,
        miss=reason,
    )


def pack(cfg, rows, question):
    return prompt.plan(
        cfg, "Use only the supplied library.", {}, [], question, rows, []
    )


def shortened(cfg, rows, question):
    lo, hi = 0, max(len(r["text"]) for r in rows)
    while lo < hi:
        n = (lo + hi + 1) // 2
        cut = [dict(r, text=r["text"][:n]) for r in rows]
        if len(pack(cfg, cut, question).used) == len(rows):
            lo = n
        else:
            hi = n - 1
    return [dict(r, text=r["text"][:lo]) for r in rows]


def read(cfg, rows, arm, case):
    if arm not in ARMS:
        raise ValueError("Unknown reader")
    start = perf_counter()
    question = QUESTIONS[case]
    fields = CASES[case]
    units = PAGE if arm == "paged" else len(rows)
    visible = []
    found = {}
    windows = []
    clipped = 0
    for i in range(0, len(rows), units):
        chunk = rows[i : i + units]
        if arm == "truncate":
            shorter = shortened(cfg, chunk, question)
            clipped = sum(
                len(a["text"]) - len(b["text"])
                for a, b in zip(chunk, shorter, strict=True)
            )
            chunk = shorter
        window = pack(cfg, chunk, question)
        visible.extend(window.used)
        # The reader carries one extracted value and its citation per field.
        # The full trace is retained separately for independent scoring.
        for key, claim in extract(window.used, fields).items():
            found.setdefault(key, claim)
        windows.append(window.diagnostics["predicted_input"])
        if len(found) == len(fields):
            break
    answer = {k: v for k, (v, _) in found.items()}
    links = {k: ref for k, (_, ref) in found.items()}
    visited = [r["id"] for r in visible]
    return dict(
        arm=arm,
        k=len(rows),
        case=case,
        pages=len(windows),
        visited=[i for i, r in enumerate(rows, 1) if r["id"] in visited],
        omitted=len(rows) - len(visible),
        coverage=len(visible) / len(rows),
        truncated_chars=clipped,
        citations=links,
        estimated_input=windows,
        reserve=prompt.RESERVE,
        ms=round((perf_counter() - start) * 1000, 3),
        **check(case, answer, links, visible, rows),
    )


def positions(pool, k):
    """Position is an intervention after ranking. Natural ranks are kept separately."""
    target = next(r for r in pool if r["source"] == "dispatch.txt")
    others = [r for r in pool if r != target][: k - 1]
    if len(others) != k - 1:
        raise ValueError("Incomplete pool")
    for tag, rank in [
        ("first", 1),
        ("middle", (k + 1) // 2),
        ("last", k),
        ("later", PAGE + 1),
    ]:
        if rank <= k:
            yield tag, rank, others[: rank - 1] + [target] + others[rank - 1 :]


def sweep(cfg, orders):
    cfg = replace(cfg, context=4096)
    results = []
    for k in DEPTHS:
        for arm in ARMS:
            for case, order in orders.items():
                rows = order[:k]
                results.append(
                    dict(
                        read(cfg, rows, arm, case),
                        layout="natural",
                        support_ranks=[
                            i
                            for i, r in enumerate(rows, 1)
                            if extract([r], CASES[case])
                        ],
                    )
                )
            for tag, rank, rows in positions(orders["single"], k):
                results.append(
                    dict(
                        read(cfg, rows, arm, "single"), layout=tag, support_ranks=[rank]
                    )
                )
    return results
