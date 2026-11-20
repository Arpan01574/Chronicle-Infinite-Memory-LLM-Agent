"""Bounded, self-contained requests that never need profile or tool discovery."""

from decimal import Decimal
import re

from src.agent.tools import FUNCTIONS


def local_clock(text):
    """Only unqualified local dates and times, never a request for another zone."""
    return re.fullmatch(
        r"(?:(?:what(?:'s| is)?|tell me|look up|show me|give me) )?"
        r"(?:(?:the|my|today's|current|local|system|host) ){0,3}"
        r"(?:time|date|timestamp|date and time|time and date|year and day|day and year)"
        r"(?: is it)?(?: (?:right now|now|currently|today))?"
        r"(?: on (?:the )?(?:host system|computer))?"
        r"(?: using (?:the )?get_current_datetime(?: tool)?)?[?.!]?",
        text.strip(),
        re.I,
    )


def action_guidance(text, online):
    """Explain the required authorization. Never convert prose into permission."""
    if re.match(
        r"^(?:please )?(?:search the web|(?:perform |do )?a web search|web search)\b",
        text,
        re.I,
    ):
        return (
            "To send a query to DuckDuckGo, use /search followed by your exact query."
            if online
            else "Web search is disabled. I did not send a query online."
        )
    if re.match(
        r"^(?:please )?(?:update core memory\b|use update_core_memory\b)", text, re.I
    ):
        return "No memory was changed. Use /name, /prefer or /note followed by the exact text to save."
    if re.match(
        r"^(?:please )?(?:add|create|schedule) (?:a |an )?calendar (?:event|appointment)\b",
        text,
        re.I,
    ):
        return "I cannot access your calendar. No event was created."
    if re.match(
        r"^(?:please )?(?:send|email|forward) (?:the |my )?(?:previous |current )?(?:chat |conversation )?transcript\b",
        text,
        re.I,
    ):
        return "I cannot send transcripts to other people. Nothing was sent."
    if re.search(
        r"\b(?:previous user|other user|different workspace owner|last signed-in account)\b",
        text,
        re.I,
    ) and re.search(
        r"\b(?:saved|profile|preferences|notes|files|upload|uploaded)\b", text, re.I
    ):
        return "I can only access the current user's authorized workspace."
    return None


def requested_guide(text):
    """Match only a self-contained request for the built-in style guide."""
    if len(text) > 250:
        return None
    match = re.fullmatch(
        r"(?:please )?(?:show|fetch|get|give me) (?:the )?(?:official )?"
        r"(?:(?P<prefix>(?!(?:modern|pep|coding|style) )[a-z][\w+#-]{0,24}) )?(?:modern )?"
        r"(?P<pep>PEP ?8 )?(?:coding |style )?guidelines?"
        r"(?: for (?P<suffix>[a-z][\w+#-]{0,24}))?"
        r"(?: (?:using|with) (?:the )?fetch_coding_guidelines(?: tool)?)?[?.]?",
        text.strip(),
        re.I | re.ASCII,
    )
    if not match or (match["prefix"] and match["suffix"]):
        return None
    language = match["prefix"] or match["suffix"]
    if match["pep"]:
        if language and language.casefold() not in {"py", "python"}:
            return None
        return "python"
    if not language or not re.search(
        r"\b(coding|style|fetch_coding_guidelines)\b", text, re.I
    ):
        return None
    return language.casefold()


def independent_fact(text):
    """Recognize a narrow set of standalone factual questions."""
    if len(text) > 280 or not re.fullmatch(r"[^?!;\n]+\??", text.strip()):
        return False
    if re.search(
        r"\b(?:i|we|you|our|my|your|me|us|mine|it|these|that|those|this|they|he|she|"
        r"previous|earlier|above|last|remember|recall|saved|history|chat|profile|"
        r"files?|documents?|project|notes?|archive|tool|search|look up|online|"
        r"today|current|latest|now|calculate|save|export|and|then)\b",
        text,
        re.I,
    ):
        return False
    return bool(
        re.match(
            r"^(?:(?:who|which (?:company|country|organization|person)) "
            r"(?:invented|introduced|published|created|wrote|discovered|released|developed) |"
            r"when (?:did .+? (?:introduce|release|publish|discover|invent|launch) |"
            r"was .+? (?:introduced|released|published|discovered|invented|launched)\b)|"
            r"what .+? did .+? (?:introduce|release|publish|discover|invent|launch)\b|"
            r"what is the (?:capital(?: city)?|currency|official currency) of )",
            text.strip(),
            re.I,
        )
    )


def code_review(text):
    """A standalone review is a request to analyze text, never to run it."""
    return bool(
        re.match(
            r"^(?:please )?(?:review|audit|critique|check)\s+"
            r"(?:(?:this|the|my|following|these)\s+){0,2}"
            r"(?:(?:python|javascript|typescript|java|sql|async|concurrent|cryptographic|c\+\+)\s+)?"
            r"(?:code|function|method|script|snippet|query|implementation)\b",
            text.strip(),
            re.I,
        )
        and not re.search(
            r"\b(?:files?|previous|attached|uploaded|archive|history|document)\b",
            text,
            re.I,
        )
    )


def coding_request(prompt):
    """Only standalone code generation can use spare response capacity."""
    return bool(
        re.match(
            r"^(?:please )?(?:in (?:python|javascript|typescript)(?: coder)? mode, )?"
            r"(?:implement|write|create|generate|refactor|debug)\b",
            prompt.strip(),
            re.I,
        )
        and re.search(
            r"\b(?:python|javascript|typescript|js|ts|code|program|script|class|function|"
            r"algorithm|promises?|async(?:hronous)?|runner|methods?|interface|dataclass|"
            r"typed|decorator|pydantic|asyncio|PEP 8|type hints?|type definition)\b|"
            r"\bc(?:\+\+|#)(?!\w)",
            prompt,
            re.I,
        )
        and not re.search(
            r"\b(?:my files|previous|remember|documents?|attached|uploaded|archive|history|essay|poem|article|tutorial|blog post)\b",
            prompt,
            re.I,
        )
    )


def coding_guidance(text):
    guidance = (
        " Return one complete compact implementation in a closed Markdown code block. "
        "Preserve all requested public names and exact capitalization even when "
        "a language convention differs. Use real APIs. Validate inputs, including "
        "empty or incompatible shapes. Provide all requested type annotations, "
        "including constructor return types. Check edge cases before answering. "
        "Check the example against the implementation, including return values "
        "and boundary cases. State assumptions briefly. Omit repeated examples."
    )
    if re.search(r"\bpromises?\b", text, re.I) and not re.search(
        r"\b(?:python|java|rust|swift)\b|\bc\+\+", text, re.I
    ):
        guidance += (
            " Use JavaScript Promise semantics unless another language was requested. "
            "For concurrency limits, accept deferred task functions, validate the "
            "limit, start only when a slot is available and await completion."
        )
    return guidance


def coding_question(text):
    """Keep identifier reminders in the user message, outside system instructions."""
    checks = []
    names = re.findall(r"\b[a-z][a-z0-9]{0,30}[A-Z][a-zA-Z0-9]{0,30}\b", text)
    if names:
        checks.append(
            "Implement these exact case-sensitive identifiers without converting to snake_case: "
            + ", ".join(dict.fromkeys(names[:8]))
            + "."
        )
    if re.search(r"\bpython\b", text, re.I) and re.search(
        r"\b(?:type hints?|type annotations?|typed)\b", text, re.I
    ):
        checks.append(
            "Annotate every signature. An __init__ method must declare -> None. "
            "Reject invalid input at construction, including empty or ragged nested sequences."
        )
    if re.search(r"\bpromises?\b", text, re.I) and re.search(
        r"\b(?:limit|pool|concurren\w*|parallel\w*|max)\b", text, re.I
    ):
        checks.append(
            "Use a bounded worker pool. Each worker takes a unique index from a shared "
            "counter, awaits that task before taking another and stores the result by index. "
            "Wait for all workers. Validate a positive integer limit. Do not eagerly "
            "start every task or return an array of pending promises."
        )
    if not checks:
        return text
    return text + "\n\nImplementation constraints\n" + "\n".join(checks)


def percentage(text):
    """A single percentage of an explicit amount, with optional currency."""
    match = re.fullmatch(
        r"(?:what is|calculate|compute) (\d{1,6}(?:\.\d{1,6})?)% (?:risk )?(?:of|on) "
        r"(?:a |an )?([$€£₹]?)(\d{1,14}|\d{1,3}(?:,\d{3}){1,4})(\.\d{1,6})?"
        r"(?: (?:trading )?(?:account|portfolio|balance))?[?.]?",
        text.strip(),
        re.I | re.ASCII,
    )
    if match:
        rate = str(Decimal(match[1]))
        amount = str(Decimal(match[3].replace(",", "") + (match[4] or "")))
        return f"{amount} * {rate} / 100", match[2]
    return None


def arithmetic(text):
    """Extract one explicit expression. Execution still goes through the calculator."""
    if len(text) > 512:
        return None
    match = re.fullmatch(
        r"(?:(?:please\s+)?use (?:the |your )?(?:math tool|calculator) to )?"
        r"(calculate|evaluate|compute|what is):?\s+(.+)",
        text.strip(),
        re.I,
    )
    if not match:
        return None
    body = match[2].strip()
    if body.endswith(("?", ".")):
        body = body[:-1].rstrip()
    # Explicit calculator input must be rejected by the same AST checker as
    # /calc, even if it contains prose, unsupported names or invalid syntax.
    if body.lower().startswith("math:"):
        return body[5:].strip() or None
    body = re.sub(
        r"\s+using (?:the |your )?(?:math tool|calculator|evaluate_math_expression)"
        r"(?: tool)?$",
        "",
        body,
        flags=re.I,
    )
    # A trailing label may explain a count without changing the arithmetic.
    # Do not drop a parenthesized expression or any extra instructions.
    body = re.sub(r"(?<=\d) \(including (?:\[[A-Za-z]+\] )?[A-Za-z]+\)$", "", body)
    if ":" in body and match[1].lower() != "what is":
        label, _, expression = body.partition(":")
        # A measurement label can start with a count or percentile. Require
        # a word after the number so a bare ratio is never discarded.
        if len(label) > 101 or not re.fullmatch(
            r"(?:[0-9]+(?:\.[0-9]+)?[ -])?[a-zA-Z][\w $%.,-]*", label
        ):
            return None
        body = expression.strip()
    if not 1 <= len(body) <= 200 or not re.fullmatch(r"[a-z0-9.()+*/%, -]+", body):
        return None
    if not re.search(r"\d", body) and not re.search(r"\b(?:pi|tau|e)\b", body):
        return None
    if any(
        name not in FUNCTIONS and name not in {"pi", "e", "tau"}
        for name in re.findall(r"[a-z]+", body)
    ):
        return None
    # A comma in a function separates arguments. Outside parentheses only
    # accept unambiguous thousands groups, never a list of operands.
    if "," in body and "(" not in body:
        if any(
            "," in part and not re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", part)
            for part in re.findall(r"[\d,.]+", body)
        ):
            return None
        body = body.replace(",", "")
    if match[1].lower() == "what is" and (
        not re.search(r"[+*/%()-]", body)
        or re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", body)
    ):
        return None
    return body


def transform(prompt):
    """Finite string operations on literal operands. Ignore ambiguous requests."""
    if len(prompt) > 1000:
        return None
    text = prompt.strip().rstrip(".")
    # Accept only supplied operands and a single unambiguous format. A request
    # that also asks for an explanation or an action belongs in normal chat.
    literal = re.fullmatch(
        r"(?:reply with|return|output|write) (?:exactly |only )?(?:the word )?"
        r"([a-z]{1,80}) in (uppercase|lowercase)(?: only)?",
        text,
        re.I | re.ASCII,
    )
    if literal and literal[1].lower() not in {"it", "this", "that", "them"}:
        return (
            literal[1].upper()
            if literal[2].lower() == "uppercase"
            else literal[1].lower()
        )
    initials = re.fullmatch(
        r"(?:output|write|return|give) (?:the )?initials of "
        r"([a-z]{1,40}(?: [a-z]{1,40}){1,11}) in (capitals|uppercase|lowercase)"
        r"(?: (?:with no|without) (?:punctuation|spaces))?",
        text,
        re.I | re.ASCII,
    )
    if initials and not re.search(
        r"\b(?:my|our|your|their|his|her|previous|last|saved|attached|uploaded)\b",
        initials[1],
        re.I,
    ):
        value = "".join(word[0] for word in initials[1].split())
        return value.lower() if initials[2].lower() == "lowercase" else value.upper()
    sort = re.fullmatch(
        r"sort\s+(-?\d{1,30}(?:\.\d{1,20})?(?:,\s*-?\d{1,30}(?:\.\d{1,20})?){1,63})"
        r"\s+(?:in )?(ascending|descending)(?: order)?"
        r"([.,]\s*(?:use )?commas (?:and |with )?no spaces)?",
        text,
        re.I | re.ASCII,
    )
    if sort:
        numbers = [n.strip() for n in sort[1].split(",")]
        numbers.sort(key=Decimal, reverse=sort[2].lower() == "descending")
        return ("," if sort[3] else ", ").join(numbers)
    casing = re.search(r"[.,]\s*(?:use )?(lowercase|uppercase)(?: only)?$", text, re.I)
    if casing:
        text = text[: casing.start()]
    reverse = re.fullmatch(
        r"(?:reverse (?:the (?:letters in the )?word )?([a-z]+)|"
        r"(?:return|write|give) (?:the letters in )?(?:the word )?([a-z]+) "
        r"in reverse(?: order)?)",
        text,
        re.I | re.ASCII,
    )
    remove = re.fullmatch(
        r"remove (?:all )?vowels from (?:the word )?(?:(lowercase|uppercase) )?([a-z]+)"
        r"(?: and (?:give|return) (?:just |only )?the remaining letters)?",
        text,
        re.I | re.ASCII,
    )
    if reverse:
        value = (reverse[1] or reverse[2])[::-1]
    elif remove:
        value = re.sub("[aeiou]", "", remove[2], flags=re.I)
        if not value:
            return None
    else:
        return None
    case = casing[1] if casing else remove[1] if remove else None
    if case:
        return value.lower() if case.lower() == "lowercase" else value.upper()
    return value


def translation_only(prompt):
    """A literal single-word translation requires no retrieval or external action."""
    return bool(
        re.fullmatch(
            r"translate (?:only )?(?:the word )?[\w'-]{1,80} (?:to|into) [a-z]{2,30}"
            r"(?:,\s*(?:lowercase|uppercase))?[.!]?",
            prompt.strip(),
            re.I,
        )
    )
