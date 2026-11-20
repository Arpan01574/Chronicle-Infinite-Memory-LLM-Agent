"""Aggregate ranking, abstention and measured inference costs without response text."""

from statistics import fmean


def fraction(num, den):
    return num / den if den else None


def ranking(stages):
    scored = [s for s in stages if s is not None]
    positive = [s for s in scored if "recall" in s]
    negative = [s for s in scored if "false_retrieval" in s]

    def mean(key):
        values = [s[key] for s in positive if s[key] is not None]
        return fmean(values) if values else None

    return dict(
        planned=len(stages),
        missing=len(stages) - len(scored),
        answerable=len(positive),
        unanswerable=len(negative),
        context_precision=mean("returned_precision"),
        precision_queries=sum(s["returned_precision"] is not None for s in positive),
        context_recall=mean("recall"),
        context_f1=mean("context_f1"),
        precision_at_k=mean("precision"),
        hit_rate=mean("hit"),
        complete_rate=mean("complete"),
        mrr=mean("rr"),
        map=mean("ap"),
        ndcg=mean("ndcg"),
        duplicate_slots=sum(s["duplicates"] for s in positive),
        false_retrieval_rate=fraction(
            sum(s["false_retrieval"] for s in negative), len(negative)
        ),
    )


def answers(checks):
    positive = [c for c in checks if c["document"] and c["answerable"]]
    negative = [c for c in checks if not c["answerable"]]
    assertions = [c for c in negative if c["nonempty"] and not c["refused"]]
    claims = sum(c["quote_claims"] for c in checks)
    faithful = sum(c["faithful_quotes"] for c in checks)
    return dict(
        quote_claims=claims,
        faithful_quotes=faithful,
        extractive_faithfulness=fraction(faithful, claims),
        unsupported_quote_rate=fraction(claims - faithful, claims),
        graded=len(checks),
        answer_accuracy=fraction(sum(c["answer"] for c in checks), len(checks)),
        contradictions=sum(c["contradiction"] for c in checks),
        answerable_documents=len(positive),
        correct_documents=sum(c["answer"] for c in positive),
        document_accuracy=fraction(sum(c["answer"] for c in positive), len(positive)),
        over_refusal_rate=fraction(sum(c["refused"] for c in positive), len(positive)),
        unanswerable_documents=len(negative),
        correct_abstentions=sum(c["abstained"] for c in negative),
        abstention_accuracy=fraction(
            sum(c["abstained"] for c in negative), len(negative)
        ),
        false_answers=len(assertions),
        false_answer_rate=fraction(len(assertions), len(negative)),
    )


def generation(rows):
    """Only count requests with matching output counts and positive decode time."""
    requests = [
        call
        for r in rows
        for call in r.get("diagnostics", {}).get("requests", [])
        if call.get("reason") != "fixture"
    ]
    inputs, outputs, paired, durations = [], [], [], []
    for call in requests:
        duration = call.get("duration_ns", {}).get("eval")
        for value in (duration, call.get("input"), call.get("output")):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid provider measurement")
        if call.get("input") is not None:
            inputs.append(call["input"])
        if call.get("output") is not None:
            outputs.append(call["output"])
            if duration:
                paired.append(call["output"])
                durations.append(duration)
    return dict(
        observed_requests=len(requests),
        input_tokens=sum(inputs) if inputs else None,
        output_tokens=sum(outputs) if outputs else None,
        input_samples=len(inputs),
        output_samples=len(outputs),
        timed_samples=len(paired),
        decode_tokens_per_second=fraction(sum(paired) * 1e9, sum(durations)),
        truncations=sum(bool(c.get("truncated")) for c in requests),
    )
