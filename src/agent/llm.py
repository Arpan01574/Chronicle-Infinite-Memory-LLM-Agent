"""One local, non-streaming ChatOllama invocation per controller decision."""

import asyncio
import json
import os
import re
from uuid import uuid4

import httpx

from src.agent import control, prompt
from src.core.config import HOST, OLLAMA
from src.agent.tools import PAGE_OFFSET, unique


class ProviderError(Exception):
    """Never expose provider response text or request data in an error."""


def local_process():
    # Remove legacy tracer switches before starting any service threads. Modern
    # tracing is also explicitly disabled within each inference context.
    for key in (
        "LANGCHAIN_HANDLER",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING",
        "OLLAMA_API_KEY",
    ):
        os.environ.pop(key, None)


def convert(messages):
    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )

    roles = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    result = []
    for row in messages:
        text = row["content"]
        role = row["role"]
        if not isinstance(text, str):
            raise ProviderError
        if role == "tool":
            result.append(
                ToolMessage(
                    content=text, tool_call_id=row.get("tool_call_id") or uuid4().hex
                )
            )
        else:
            result.append(roles[role](content=text))
    return result


DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")


def validate(data):
    """Check original JSON types before SDK coercion or tool argument parsing."""
    if not isinstance(data, dict) or type(data.get("done")) is not bool:
        raise ProviderError
    if data["done"] and data.get("done_reason") not in ("stop", "length"):
        raise ProviderError
    for key in ("prompt_eval_count", "eval_count", *DURATIONS):
        if key in data and (type(data[key]) is not int or data[key] < 0):
            raise ProviderError
    msg = data.get("message")
    if (
        not isinstance(msg, dict)
        or msg.get("role") != "assistant"
        or not isinstance(msg.get("content", ""), str)
    ):
        raise ProviderError
    calls = msg.get("tool_calls")
    if calls is None or calls == []:
        return None
    if (
        not isinstance(calls, list)
        or len(calls) != 1
        or not isinstance(calls[0], dict)
        or msg.get("content", "").strip()
    ):
        raise ProviderError
    call = calls[0]
    if "id" in call and (
        not isinstance(call["id"], str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call["id"])
    ):
        raise ProviderError
    fn = call.get("function")
    if (
        not isinstance(fn, dict)
        or not isinstance(fn.get("name"), str)
        or not isinstance(fn.get("arguments"), dict)
    ):
        raise ProviderError


def normalize(answer, source):
    # ChatOllama omits final metadata on an incomplete reply. Preserve the
    # validated partial counts for diagnostics while the controller discards it.
    meta = answer.response_metadata if source["done"] else source
    if answer.invalid_tool_calls or not isinstance(answer.content, str):
        raise ProviderError
    if answer.content != source["message"].get("content", ""):
        raise ProviderError
    message = {"content": answer.content}
    if answer.tool_calls or source["message"].get("tool_calls"):
        if len(answer.tool_calls) != 1:
            raise ProviderError
        raw = source["message"]["tool_calls"][0]
        call = answer.tool_calls[0]
        fn = raw["function"]
        if fn["name"] != call["name"] or fn["arguments"] != call["args"]:
            raise ProviderError
        message["tool_calls"] = [
            {
                "id": raw.get("id") or call["id"],
                "function": {"name": call["name"], "arguments": call["args"]},
            }
        ]
    result = {
        "message": message,
        "done": source["done"],
        "done_reason": meta.get("done_reason", "unknown"),
    }
    for key in ("prompt_eval_count", "eval_count", *DURATIONS):
        if meta.get(key) is not None:
            result[key] = meta[key]
    usage = answer.usage_metadata
    if usage and (
        usage["input_tokens"] != result.get("prompt_eval_count")
        or usage["output_tokens"] != result.get("eval_count")
    ):
        raise ProviderError
    return result


def document_format(passages, allowed, *, sentences=()):
    """Guide decoding with the visible passage IDs and this turn's tool grants."""
    ids = [p["id"] for p in passages if "id" in p]
    if not ids:
        raise ValueError("A document answer needs visible evidence")

    def shape(properties, required=None):
        return dict(
            type="object",
            properties=properties,
            additionalProperties=False,
            required=list(properties) if required is None else required,
        )

    string = {"type": "string"}
    quote = {"type": "string", "enum": sentences} if sentences else string
    item = shape({"id": {"type": "string", "enum": ids}, "quote": quote})
    answer = shape({"claims": {"type": "array", "items": item, "maxItems": 12}})
    if not allowed:
        return answer
    choices = [answer]
    for name, required in allowed.items():
        args = {key: string for key in required}
        if name == "search_knowledge_base":
            args["offset"] = {"type": "string", "pattern": PAGE_OFFSET}
        choices.append(
            shape(
                {
                    "tool": {"type": "string", "const": name},
                    "args": shape(args, list(required)),
                }
            )
        )
    return {"anyOf": choices}


async def invoke(cfg, messages, response_format=None, *, output=None):
    from langchain_ollama import ChatOllama
    from langsmith import tracing_context
    from ollama import ResponseError

    endpoint = httpx.URL(OLLAMA)
    if (
        endpoint.scheme != "http"
        or endpoint.host != HOST
        or endpoint.path != "/"
        or endpoint.userinfo
        or endpoint.query
        or endpoint.fragment
    ):
        raise ProviderError
    source = {}

    async def sending(request):
        if request.method != "POST" or request.url != endpoint.join("/api/chat"):
            raise ProviderError
        request.headers.pop("Authorization", None)

    async def received(response):
        if response.status_code == 404:
            raise LookupError("missing_model")
        if response.status_code != 200:
            raise ProviderError
        limit = 2**20
        if int(response.headers.get("Content-Length", "0")) > limit:
            raise ProviderError
        raw = await response.aread()
        if len(raw) > limit:
            raise ProviderError
        data = json.loads(raw, object_pairs_hook=unique)
        validate(data)
        source.update(data)

    # Ollama constrains document decisions during decoding. Runtime validation
    # and the evidence checks remain authoritative even for malformed replies.
    with tracing_context(enabled=False):
        model = ChatOllama(
            model=cfg.model,
            base_url=OLLAMA,
            validate_model_on_init=False,
            temperature=0,
            num_ctx=cfg.context,
            num_predict=prompt.OUTPUT if output is None else output,
            cache=False,
            disable_streaming=True,
            format=response_format,
            client_kwargs={
                "trust_env": False,
                "follow_redirects": False,
                "timeout": control.remaining(90),
            },
            async_client_kwargs={
                "event_hooks": {"request": [sending], "response": [received]}
            },
        )
        try:
            answer = await model.ainvoke(
                convert(messages), stream=False, config={"callbacks": []}
            )
            return normalize(answer, source)
        except ResponseError:
            raise ProviderError from None
        except ConnectionError:
            raise httpx.ConnectError("Local model unavailable") from None
        finally:
            # The pinned integration creates both clients, even for async use.
            await model._async_client.close()
            model._client.close()


def generate(cfg, messages, response_format=None, *, output=None):
    try:
        return asyncio.run(
            control.interruptible(invoke(cfg, messages, response_format, output=output))
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ValueError,
        RecursionError,
    ):
        raise ProviderError from None
