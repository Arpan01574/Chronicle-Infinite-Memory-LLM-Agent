"""Development-only cosine vs cross-encoder ordering, without LLM generation.

Run with python -B -m src.evaluation.rerank_study after app.py prepare.
These synthetic cases, including paraphrases of existing development questions,
are ineligible for independent test claims. Every positive has one reference.
"""

import json
import numpy as np
from langchain_core.documents import Document

from src.core.config import CACHE
from src.retrieval.documents import encoder
from src.retrieval.reranking import POOL, PAGE, rank_page, REVISION


EXAMPLES = [
    ("The Lark ferry leaves from dock eight.", "Where can I board the Lark ferry?"),
    ("The Lark ferry runs at 9 a.m.", "What time does Lark ferry depart?"),
    ("Lark ferry tickets cost twelve credits.", "How much is the Lark ferry fare?"),
    (
        "To book a Lark ferry crossing, visit counter three.",
        "Where are Lark ferry reservations made?",
    ),
    ("Harbor library opens at noon.", "When does the harbor library open?"),
    (
        "Harbor library charges three credits for replacement cards.",
        "How much is a replacement card at Harbor library?",
    ),
    (
        "Harbor library accepts returned books in a blue bin.",
        "Where should I drop off books at the harbor library?",
    ),
    (
        "The Orchid greenhouse opens at sunrise on Friday.",
        "When does the Orchid greenhouse open?",
    ),
    (
        "Orchid greenhouse admission is seven dollars.",
        "What is the Orchid greenhouse admission price?",
    ),
    (
        "Westbrook pottery courses last six weeks.",
        "How long are Westbrook pottery courses?",
    ),
    (
        "Lake Quill boat trips leave at ten each morning.",
        "When is the Lake Quill boat tour?",
    ),
    ("Sycamore buses stop beside the north gate.", "Where do Sycamore buses stop?"),
    (
        "The Juniper trail pass is valid for five days.",
        "How long can I use my Juniper hiking permit?",
    ),
    (
        "The Silver quay accepts freight until sunset.",
        "When does the Silver quay stop accepting cargo?",
    ),
    (
        "The receipt must be returned within 30 days for a refund.",
        "What is the deadline for getting my money back?",
    ),
    (
        "Parking permits expire after 90 minutes.",
        "How long can I leave my car in the lot with a permit?",
    ),
    (
        "The building is closed for repairs on Tuesday.",
        "What day is the building shut for maintenance?",
    ),
    (
        "The onboarding team sends access codes by post.",
        "How do new employees receive their login codes?",
    ),
    (
        "The telescope is stored in the locked east cabinet.",
        "Where is our telescope kept?",
    ),
    (
        "The Harbor ferry allows bicycles on weekends only.",
        "When can I bring a bike on Harbor ferry?",
    ),
    (
        "Atlas bakery sells bread for three dollars.",
        "How much does a loaf cost at Atlas bakery?",
    ),
    (
        "Volunteers must wear green badges at the fair.",
        "Which badge color is required for fair volunteers?",
    ),
    (
        "Visitors can bring pets to the open garden.",
        "Are animals allowed in the open garden?",
    ),
    (
        "Group lessons are limited to six swimmers.",
        "How many people can attend one group swimming class?",
    ),
]
EXAMPLES += [
    (
        "The employee handbook lists a ninety-day probationary period.",
        "How long do new hires spend on trial?",
    ),
    (
        "Baggage up to 23 kilograms is included in each ticket.",
        "How heavy can my suitcase be for free?",
    ),
    (
        "Expense claims require an original receipt.",
        "What proof of purchase do I need for reimbursement?",
    ),
    (
        "Local residents enter the municipal museum free of charge.",
        "Who can see the exhibits without buying a ticket?",
    ),
    (
        "The customer support desk operates exclusively on weekdays.",
        "Can I reach customer service on Saturday?",
    ),
    (
        "New site credentials require a minimum of twelve characters.",
        "What is the shortest permitted password?",
    ),
    (
        "All borrowed cameras must be returned before dusk.",
        "When do I have to bring the photography gear back?",
    ),
    (
        "A late return incurs a fee of $2 per day.",
        "What daily penalty applies if I miss my due date?",
    ),
    ("Bicycles are kept in the basement.", "Where can I store my bike?"),
    (
        "Weekend delivery is restricted to members.",
        "Who can get packages brought on Sundays?",
    ),
    (
        "Staff receive twenty days of paid annual leave.",
        "How much holiday can an employee take each year?",
    ),
    (
        "The lab evacuates to the courtyard during a fire alarm.",
        "Where do researchers assemble in a fire drill?",
    ),
]
ABSENT = [
    "Which cinema has parking?",
    "What is the nearest railway station?",
    "How do I learn chess?",
    "How much does an iPhone cost?",
    "Who wrote Hamlet?",
    "Which country grows tea?",
    "What is a vacuum cleaner?",
    "How does a motor work?",
    "When does the Lark ferry stop accepting pets?",
    "Who manages the Harbor library?",
    "What is the greenhouse phone number?",
    "How many staff work at the Atlas bakery?",
]


def measure():
    model = encoder(CACHE)
    docs, queries = map(list, zip(*EXAMPLES))
    passages = np.array(model(docs))
    prompts = queries + ABSENT
    scores = np.array(model(prompts)) @ passages.T
    results = []
    for query, row in zip(prompts, scores, strict=True):
        ids = np.argsort(-row, kind="stable")[:POOL]
        pool = [Document(id=str(i), page_content=docs[i]) for i in ids]
        trace = {}
        rank_page(query, pool, 0, PAGE, trace)
        logits = dict(trace["ranked"])
        results.append([(int(i), float(row[i]), logits[str(i)]) for i in ids])

    report = []
    for cutoff in (0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.60):
        for k, rerank in ((3, False), (PAGE, False), (PAGE, True)):
            groups = []
            for pool in results:
                kept = [pair for pair in pool if pair[1] >= cutoff]
                if rerank:
                    kept.sort(key=lambda pair: -pair[2])
                groups.append([i for i, _, _ in kept[:k]])
            ranks = [
                group.index(i) + 1 if i in group else 0
                for i, group in enumerate(groups[: len(queries)])
            ]
            report.append(
                dict(
                    cutoff=cutoff,
                    k=k,
                    rerank=rerank,
                    hits=sum(bool(r) for r in ranks),
                    first=ranks.count(1),
                    mrr=sum(1 / r for r in ranks if r) / len(ranks),
                    negative_hits=sum(bool(x) for x in groups[len(queries) :]),
                    returned=sum(map(len, groups)),
                )
            )
    return dict(
        revision=REVISION, positives=len(queries), negatives=len(ABSENT), results=report
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
