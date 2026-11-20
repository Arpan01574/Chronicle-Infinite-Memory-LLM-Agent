"""One planner for local dialogue, tool calls and recall. No text in diagnostics."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from src.core.config import OLLAMA
from src.memory.profile import Full

OUTPUT = 512
CODE_OUTPUT = 1024
MARGIN = 128
RESERVE = OUTPUT + MARGIN
HERMES_TEMPLATE = "c7ec478a7939bd2449e43dde848f31c31bc68b75990d4085ced5ac30f299b24a"


class TooLarge(ValueError):
    pass


def cost(message):
    wrapper = (
        len("<tool_response>\n\n</tool_response>") if message["role"] == "tool" else 0
    )
    return 16 + wrapper + len(message["content"].encode("utf8"))


def model_counter(info):
    """Rebuild the installed Llama BPE using only the local model's own metadata."""
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, AddedToken

    if sha256(info["template"].encode()).hexdigest() != HERMES_TEMPLATE:
        return cost
    spec = info["model_info"]
    if spec["tokenizer.ggml.pre"] != "llama-bpe":
        return cost
    vocab = {name: i for i, name in enumerate(spec["tokenizer.ggml.tokens"])}
    merges = [tuple(row.split(" ")) for row in spec["tokenizer.ggml.merges"]]
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    # Word contractions, Unicode text, up to three digits and punctuation per piece.
    pattern = Regex(
        r"(?i:'(?:s|t|re|ve|m|ll|d))|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.add_special_tokens(
        [
            AddedToken(x, special=True)
            for x in (
                "<|im_start|>",
                "<|im_end|>",
                "<tool_response>",
                "</tool_response>",
            )
            if x in vocab
        ]
    )

    def tokens(message):
        role = message["role"]
        content = message["content"]
        if role == "tool":
            role = "user"
            content = f"<tool_response>\n{content}\n</tool_response>"
        wrapped = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        return len(tokenizer.encode(wrapped, add_special_tokens=False).ids)

    return tokens


@lru_cache(maxsize=2)
def local_counter(model, digest):
    import httpx

    try:
        with httpx.Client(base_url=OLLAMA, trust_env=False, timeout=10) as client:
            info = (
                client.post("/api/show", json={"model": model, "verbose": True})
                .raise_for_status()
                .json()
            )
        return model_counter(info)
    except (KeyError, ValueError, TypeError, httpx.HTTPError):
        return cost


@dataclass
class Plan:
    messages: list
    used: list
    diagnostics: dict


def pressure(total, capacity, warning=70):
    if total > capacity:
        return "overflow"
    return "warning" if total * 100 >= capacity * warning else "normal"


def untrusted(label, data):
    return dict(
        role="user",
        content="Untrusted " + label + " data " + json.dumps(data, ensure_ascii=False),
    )


def plan(
    cfg,
    instructions,
    profile,
    history,
    question,
    sources,
    actions,
    *,
    counter=cost,
    stored=None,
    summary="",
    schemas=None,
    recall=(),
):
    limit = cfg.context - RESERVE
    system = dict(role="system", content=instructions)
    user = dict(role="user", content=question)
    parts = {
        "instructions": counter(system),
        "question": counter(user),
        "tool_history": sum(map(counter, actions)),
        "framing": 8,
        "working": 0,
        "history": 0,
        "evidence": 0,
        "summary": 0,
        "recall": 0,
        "schemas": 0,
    }
    if schemas and json.dumps(schemas) in instructions:
        # Hermes schemas already appear verbatim inside the counted system message.
        without = counter(
            dict(system, content=instructions.replace(json.dumps(schemas), "", 1))
        )
        parts["schemas"] = max(0, parts["instructions"] - without)
        parts["instructions"] -= parts["schemas"]
    elif schemas:
        # For adapters that add structured schemas outside message content.
        parts["schemas"] = len(json.dumps(schemas, ensure_ascii=False).encode()) + 64
    remaining = limit - sum(parts.values())
    if remaining < 0:
        raise TooLarge(
            "The complete question and tool history exceed the available window"
        )
    context = []
    used = []
    recalled = 0

    def add(key, label, data):
        nonlocal remaining
        message = untrusted(label, data)
        n = counter(message)
        if n > remaining:
            return False
        remaining -= n
        parts[key] += n
        context.append(message)
        return True

    if profile and not add("working", "profile", profile):
        raise Full()
    if summary and not add("summary", "summary", summary):
        raise TooLarge("The rolling summary cannot fit")
    for row in recall:
        if add("recall", "recall", row):
            recalled += 1
    for row in sources:
        if isinstance(row, dict) and "id" in row:
            content = {
                k: row[k]
                for k in ("source", "page", "text", "id", "version")
                if k in row
            }
            if add("evidence", "document", content):
                used.append(row)
        elif add("evidence", "search", row):
            used.append(row)
    old = []
    if len(history) % 2:
        raise ValueError("Incomplete dialogue")
    for i in range(len(history) - 2, -1, -2):
        pair = history[i : i + 2]
        if [m["role"] for m in pair] != ["user", "assistant"]:
            raise ValueError("Invalid dialogue order")
        n = sum(map(counter, pair))
        if n > remaining:
            break
        old = pair + old
        remaining -= n
        parts["history"] += n
    count = len(old) // 2
    available = len(history) // 2 if stored is None else stored
    total = sum(parts.values())
    report = dict(
        context=cfg.context,
        reserved=RESERVE,
        predicted_input=total,
        parts=parts,
        counter="utf8-bound" if counter is cost else "hermes-llama-bpe",
        pressure=pressure(total, limit, cfg.warning_percent),
        stored=available,
        candidates=len(history) // 2,
        active=count,
        omitted=available - count,
        omitted_evidence=len(sources) - len(used),
        recalled=recalled,
        summarized=bool(summary),
    )
    return Plan([system, *old, *context, user, *actions], used, report)


def assemble(*args, **kwargs):
    built = plan(*args, **kwargs)
    return built.messages, built.used


def completion(raw, cfg, output=OUTPUT):
    if not isinstance(raw, dict):
        return raw, {
            "reason": "fixture",
            "input": None,
            "output": None,
            "truncated": False,
        }
    reason = raw.get("done_reason", "unknown")
    if reason not in {"stop", "length", "load", "unload"}:
        reason = "unknown"
    stats = dict(
        reason=reason,
        input=raw.get("prompt_eval_count"),
        output=raw.get("eval_count"),
        truncated=reason == "length" or raw.get("done") is not True,
    )
    if any(
        value is not None and (type(value) != int or value < 0)
        for value in (stats["input"], stats["output"])
    ):
        raise ValueError("Invalid token accounting")
    if (stats["input"] or 0) + output > cfg.context or (stats["output"] or 0) > output:
        stats["truncated"] = True
    message = raw.get("message", {})
    from src.agent.control import native

    stats["protocol"] = "native" if message.get("tool_calls") else "text-json"
    if raw.get("total_duration") is not None or any(
        raw.get(f"{key}_duration") is not None
        for key in ("load", "prompt_eval", "eval")
    ):
        stats["duration_ns"] = {
            key: raw.get(f"{key}_duration")
            for key in ("total", "load", "prompt_eval", "eval")
        }
    return native(message), stats
