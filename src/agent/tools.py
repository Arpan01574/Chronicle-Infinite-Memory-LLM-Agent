"""Only explicitly granted capabilities reach a tool."""

from __future__ import annotations
import ast
import json
import math
import operator
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from src.memory.profile import MEMORY_TOOLS
from src.core.session import Session
from src.storage.store import Store
from src.agent import control
from src.memory import recall
from src.agent.control import CONTROLS

PAGE_OFFSET = r"^(0|[1-9][0-9]{0,3}|10000)$"
GUIDES = {
    "python": (
        "Python · Use four spaces per indentation level, snake_case for functions "
        "and CapWords for classes. Document public APIs and catch specific exceptions. "
        "Type hints can clarify interfaces."
    ),
    "javascript": (
        "JavaScript · Prefer const, strict equality and explicit error handling. "
        "Use let when a binding must change."
    ),
    "typescript": (
        "TypeScript · Prefer const and strict equality. Enable strict checking, "
        "narrow unknown values before use and type public interfaces."
    ),
}


def guide_language(language):
    key = language.casefold()
    return {"py": "python", "js": "javascript", "ts": "typescript"}.get(key, key)


REGISTRY = {
    "evaluate_math_expression": ("expression",),
    "get_current_datetime": (),
    "perform_web_search": ("query",),
    "search_knowledge_base": ("query",),
    "update_core_memory": ("statement",),
    "save_summary_to_pdf": ("filename", "content"),
    "fetch_coding_guidelines": ("language",),
    "activate_teacher_mode": ("topic",),
}


def model_tools(
    agent,
    settings,
    *,
    remaining,
    pending_write,
    selected,
    grounded,
    web,
    direct_user,
    completed,
):
    """Calculate the exact model capabilities available at this decision point."""
    if remaining <= 0 or pending_write:
        return {}
    # Grounded replies can only quote passages. A clock reading, computation
    # or coding guideline cannot substantiate a claim about a file.
    names = []
    if not (grounded or selected):
        names = [
            "evaluate_math_expression",
            "get_current_datetime",
            "fetch_coding_guidelines",
        ]
    if settings["retrieval"] and not selected and not web:
        names.append("search_knowledge_base")
    enabled = {name: REGISTRY[name] for name in names}
    if agent.research:
        enabled.update(CONTROLS)
    if selected or grounded or web:
        return enabled

    if agent.recall_enabled:
        enabled["recall_search"] = recall.READS["recall_search"]
    if agent.archive_enabled and settings["retrieval"] and settings["memory"]:
        enabled["archive_search"] = recall.READS["archive_search"]
    if direct_user and settings["memory"] and not completed:
        if agent.allow_memory_writes:
            enabled.update(MEMORY_TOOLS)
        if agent.archive_enabled and agent.allow_archive_writes:
            enabled.update(recall.WRITES)
    return enabled


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def validate(name, args):
    registry = REGISTRY | MEMORY_TOOLS | recall.READS | recall.WRITES | CONTROLS
    if isinstance(name, str) and name in recall.READS and isinstance(args, dict):
        registry[name] = ("query", *sorted(set(args) & recall.EXTRA))
    if name == "search_knowledge_base" and isinstance(args, dict) and "offset" in args:
        registry[name] = ("query", "offset")
    if (
        not isinstance(name, str)
        or name not in registry
        or not isinstance(args, dict)
        or set(args) != set(registry[name])
    ):
        raise ValueError("Invalid tool request")
    for key, value in args.items():
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > (16000 if key == "content" else 500)
        ):
            raise ValueError("Invalid tool argument")
    if "offset" in args and not re.fullmatch(PAGE_OFFSET, args["offset"]):
        raise ValueError("Invalid document page offset")
    return name, args


def parse(text):
    if not text.lstrip().startswith("{"):
        return None
    try:
        data = json.loads(text, object_pairs_hook=unique)
    except json.JSONDecodeError:
        if '"tool"' in text:
            raise ValueError("Incomplete tool call") from None
        return None
    if "tool" not in data:
        return None
    if set(data) != {"tool", "args"}:
        raise ValueError("Invalid call")
    return validate(data["tool"], data["args"])


MAX_MAGNITUDE = 10**50


def bounded_power(base, exponent):
    """Check each integer product before allocation, including nested powers."""
    if type(base) is int and type(exponent) is int and exponent >= 0:
        if exponent > 64:
            raise ValueError("Exponent too large")
        result = 1
        if not base:
            return 1 if exponent == 0 else 0
        limit = MAX_MAGNITUDE // abs(base)
        for _ in range(exponent):
            if abs(result) > limit:
                raise ValueError("Result too large")
            result *= base
        return result
    if abs(exponent) > 10:
        raise ValueError("Exponent too large")
    return operator.pow(base, exponent)


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: bounded_power,
}
FUNCTIONS = {
    k: getattr(math, k)
    for k in ("sqrt", "sin", "cos", "tan", "log", "log10", "floor", "ceil", "exp")
}
FUNCTIONS.update(abs=abs, round=round, min=min, max=max)


def calculate(expression):
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            n = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            n = OPS[type(node.op)](a, b)
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd)
        ):
            n = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.Name) and node.id in ("pi", "e", "tau"):
            n = getattr(math, node.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            n = FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args))
        else:
            raise ValueError("Unsupported math")
        if (
            type(n) not in (int, float)
            or abs(n) > MAX_MAGNITUDE
            or not math.isfinite(n)
        ):
            raise ValueError("Invalid result")
        return n

    if len(expression) > 200:
        raise ValueError("Expression too long")
    return visit(ast.parse(expression.strip(), mode="eval").body)


@dataclass(frozen=True)
class Approval:
    """One user command in one live operation, consumed even on mismatch."""

    session: Session
    prompt: str
    guard: object
    work: object = field(default_factory=control.CURRENT.get)
    used: object = field(default_factory=threading.Lock, init=False)

    def consume(self, session, name, args):
        if (
            not self.used.acquire(blocking=False)
            or session != self.session
            or self.work is None
            or self.work is not control.CURRENT.get()
        ):
            raise PermissionError("Approval expired")
        session.check()
        self.guard()
        if name == "perform_web_search" and session.cfg.online:
            if self.prompt == "/search " + args["query"]:
                return
        elif name == "save_summary_to_pdf" and self.prompt.startswith("/pdf "):
            content = self.prompt[5:].strip()
            if content == "last":
                tail = Store(session).tail(1)
                if not tail:
                    raise PermissionError("Missing source")
                content = tail[-1]["content"]
            if args == dict(filename="report.pdf", content=content):
                return
        raise PermissionError("Approval mismatch")


@dataclass
class Tools:
    session: Session
    documents: object = None
    provider: object = None

    def __post_init__(self):
        if self.documents is not None:
            self.session.library(self.documents)

    def search_knowledge_base(self, query, offset="0"):
        from src.retrieval.evidence import intent

        library = self.session.library(self.documents)
        query = intent(query).query
        return (
            library.search(query, offset=int(offset))
            if offset != "0"
            else library.search(query)
        )

    def perform_web_search(self, query, *, approval=None):
        if approval is None:
            raise PermissionError("Use an approved online search")
        approval.consume(self.session, "perform_web_search", dict(query=query))
        control.check()
        if self.provider is not None:
            return self.provider(query)
        from src.retrieval.search import search

        return search(query)

    def run_tool(self, name, args, *, approval=None, user_text=""):
        validate(name, args)
        if (
            name in MEMORY_TOOLS
            or name in recall.WRITES
            or name in recall.READS
            or name in {"update_core_memory", "activate_teacher_mode"}
        ):
            raise PermissionError("Use the scoped conversation executor")
        if name == "evaluate_math_expression":
            return calculate(args["expression"])
        if name == "get_current_datetime":
            return datetime.now().astimezone().isoformat()
        if name == "search_knowledge_base":
            return self.search_knowledge_base(**args)
        if name == "perform_web_search":
            return self.perform_web_search(**args, approval=approval)
        if name == "save_summary_to_pdf":
            if approval is None:
                raise PermissionError("Use /pdf to export")
            approval.consume(self.session, name, args)
            from src.files.pdf import render

            return render(**args)
        if name == "fetch_coding_guidelines":
            language = guide_language(args["language"])
            if language not in GUIDES:
                raise ValueError("Unsupported language")
            return GUIDES[language]
