"""Public demo storyboard and fail-closed checks on private rehearsal events."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import re

from src.evaluation.dataset import corpus, digest, plan, scenario, turn
from src.evaluation.provenance import revision
from src.core.config import PROJECT

PDF = "project-aurora.pdf"
UPDATE = "project-aurora-update.md"
INTRO = "What is Project Aurora, which technologies does it use and what is its budget?"
BUDGET = "What is the budget for Project Aurora?"
ALLOCATION = "Calculate the monthly allocation across three equal monthly payments."
PICK = "Look in my documents for the Aurora budget and quote the current amount."
TECH = "Summarize the technical requirements for document versions, the FastAPI service and PostgreSQL."
CALC = "round(250000/3, 2)"
CODE = "Show a short Python example of splitting a project budget."
TEACH = "Explain why rounding equal payments leaves a remainder."


@dataclass(frozen=True)
class Step:
    key: str
    shot: str
    prompt: str
    marker: str
    role: str = "demo"
    upload: str = ""


STEPS = (
    Step("prefer", "P03", "/prefer concise answers", "Profile updated.", "scored"),
    Step("remember", "P03", "/memory", "concise answers"),
    Step("brief", "P05", INTRO, "INR 250,000", upload=PDF),
    Step("direct", "T04", "/search-docs Project Aurora budget", "Matching passages"),
    Step("choice", "T04", PICK, "INR 250,000"),
    Step("allocation", "P06", ALLOCATION, "83,333.33"),
    Step("calc", "P06", "/calc " + CALC, "83333.33", "scored"),
    Step("vendor", "P07", "/ask Who is the vendor?", "No relevant evidence found"),
    Step("denial", "T07", "/search local test", "permission denied"),
    Step("coder", "P08", "/mode Python Coder", "Python Coder"),
    Step("code", "P08", CODE, "monthly_share"),
    Step("teacher", "P08", "/mode Teacher Mode", "Teacher Mode"),
    Step("explain", "P08", TEACH, "one paisa"),
    Step("general", "P08", "/mode General Assistant", "General Assistant"),
    Step("replace", "P09", "/replace " + PDF, "indexed", upload=UPDATE),
    Step("revision", "P09", "/ask " + BUDGET, "INR 300,000"),
    Step("technical", "P10", "/ask " + TECH, "PDF and Markdown files"),
    Step("export", "P10", "/pdf last", "Report prepared."),
    Step(
        "edit",
        "P11",
        "/replace-memory preferences concise answers => short bullet points",
        "Profile updated.",
    ),
    Step("forget", "P11", "/forget preferences", "Profile field forgotten."),
    Step("inspect", "P11", "/memory", "limit_bytes"),
    Step("remove", "P11", "/remove CONFIRM " + PDF, "Source removed from search"),
    Step("status", "P11", "/status", "0 documents"),
)
BY_KEY = {s.key: s for s in STEPS}


def samples():
    from pypdf import PdfReader

    folder = PROJECT / "samples"
    result = {}
    for file in (PDF, "project-aurora.md", UPDATE):
        path = folder / file
        if path.resolve() != path or path.is_symlink():
            raise ValueError("Unexpected sample path")
        if file == PDF:
            pdf = PdfReader(path, strict=True)
            if len(pdf.pages) != 1:
                raise ValueError("Changed sample page count")
            text = pdf.pages[0].extract_text()
        else:
            text = path.read_text(encoding="utf8").replace("#", "")
        text = " ".join(text.split())
        spans = {}
        for tag, value in (
            ("product", "Project Aurora processes documents locally."),
            ("stack", "Python, FastAPI, PostgreSQL and a local language model"),
            ("budget", "INR 300,000" if file == UPDATE else "INR 250,000"),
            ("currency", "₹3,00,000" if file == UPDATE else "₹2,50,000"),
            ("format", "Accept selectable PDF and Markdown files."),
        ):
            start = text.index(value)
            spans[tag] = [start, start + len(value)]
        if "vendor" in text.casefold():
            raise ValueError("Negative control leaked")
        result[file] = dict(
            version="AUR-02" if file == UPDATE else "AUR-01",
            page=1,
            sha256=sha256(path.read_bytes()).hexdigest(),
            normalized=digest(text),
            spans=spans,
        )
    if result[PDF]["normalized"] != result["project-aurora.md"]["normalized"]:
        raise ValueError("Markdown and PDF disagree")
    return result


def diagnostic_cases():
    return [
        scenario(
            "aurora-prefer",
            "development",
            "Memory",
            turn(
                STEPS[0].prompt,
                "Profile updated.",
                "update_core_memory",
                state={"preferences": ["concise answers"]},
            ),
        ),
        scenario(
            "aurora-calc",
            "development",
            "Math",
            turn(BY_KEY["calc"].prompt, "83333.33", "evaluate_math_expression"),
        ),
        *[s for s in corpus() if s["split"] != "development"],
    ]


def design():
    from src.evaluation import dialogue, doc_study
    from src.evaluation.provenance import runtime
    from src.core.config import Settings

    cfg = Settings()
    return dict(
        version="browser-1",
        mode="scripted-rehearsal",
        model=cfg.model,
        runtime=dict(
            runtime(cfg.model, "browser"), context=8192, provider="scripted-http"
        ),
        source=revision(PROJECT),
        samples=samples(),
        manifest=plan(diagnostic_cases()),
        steps=[asdict(s) for s in STEPS],
        clock="synthetic-ms",
        context=8192,
        window_seconds=dict(
            ui=480,
            ingestion=180,
            restart=180,
            generation=600,
            update=120,
            export=90,
            dialogue=300,
            documents=420,
        ),
        dialogue=digest(dialogue.planned(cfg.model)),
        documents=digest(doc_study.plan()),
    )


def opaque(*parts):
    return digest(parts)[:32]


def validate_id(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{32}", value):
        raise ValueError("Malformed event identifier")


def bind(run, step, mid, work, decision, opened, closed):
    return opaque(run, step, mid, work, decision, opened, closed)


def expected_action(key):
    if key == "prefer":
        return (
            "update_core_memory",
            dict(field="preferences", value="concise answers", operation="append"),
        )
    if key == "edit":
        return (
            "update_core_memory",
            dict(
                field="preferences",
                value=["concise answers", "short bullet points"],
                operation="correct",
            ),
        )
    if key == "choice":
        return ("search_knowledge_base", dict(query=BUDGET))
    if key in ("allocation", "calc"):
        return ("evaluate_math_expression", dict(expression=CALC))
    if key == "export":
        return ("save_summary_to_pdf", dict(filename="report.pdf"))
    return None


def offsets(index):
    # Deterministic recording-clock substitute. Never use for latency.
    return (index * 10000 + 1000, index * 10000 + 9000)


def check_steps(run, events):
    validate_id(run)
    if len(events) != len(STEPS):
        raise ValueError("Missing browser event")
    latest = -1
    source = version = None
    mode = "General Assistant"
    seen = set()
    phases = {}
    threads = {}
    for index, (step, event) in enumerate(zip(STEPS, events, strict=True)):
        expected = {
            "key",
            "shot",
            "mode",
            "role",
            "run",
            "id",
            "mid",
            "work",
            "policy",
            "decision",
            "process",
            "opened",
            "closed",
            "status",
            "visible",
            "profile",
            "actions",
            "source",
            "version",
            "citations",
            "retrieval",
            "generation",
            "chroma",
            "reply",
            "outcome",
            "arguments",
            "upload",
            "download",
            "attachment",
            "thread",
        }
        if set(event) != expected:
            raise ValueError("Unexpected capture fields")
        phase = int(step.key != "prefer")
        if step.key in ("coder", "teacher", "general"):
            mode = step.marker
        if (
            event["run"] != run
            or event["mode"] != mode
            or event["key"] != step.key
            or event["shot"] != step.shot
            or event["role"] != step.role
            or event["visible"] is not True
        ):
            raise ValueError("Wrong capture identity or terminal state")
        for item in (
            event["mid"],
            event["work"],
            event["policy"],
            event["id"],
            event["process"],
        ):
            validate_id(item)
        validate_id(event["thread"])
        if threads.setdefault(phase, event["thread"]) != event["thread"]:
            raise ValueError("Mixed recording threads")
        if step.upload:
            upload = event["attachment"]
            if set(upload) != {"policy", "work", "id"} or upload["id"] != opaque(
                run,
                step.key,
                event["mid"],
                upload["policy"],
                upload["work"],
                event["version"],
            ):
                raise ValueError("Wrong attachment")
            for key in upload.values():
                validate_id(key)
        elif event["attachment"] is not None:
            raise ValueError("Unexpected attachment")
        if phases.setdefault(phase, event["process"]) != event["process"]:
            raise ValueError("Mixed recording processes")
        for name in ("mid", "work", "policy", "id"):
            if event[name] in seen:
                raise ValueError("Duplicate operation")
            seen.add(event[name])
        opened, closed = event["opened"], event["closed"]
        if (
            type(opened) != int
            or type(closed) != int
            or not latest < opened < closed
            or (opened, closed) != offsets(index)
        ):
            raise ValueError("Invalid recording time")
        latest = closed
        if event["id"] != bind(
            run, step.key, event["mid"], event["work"], event["policy"], opened, closed
        ):
            raise ValueError("Unbound operation")
        denied = step.key == "denial"
        if event["status"] != (
            "denied" if denied else "indexed" if step.key == "replace" else "ok"
        ) or event["decision"] != ("denied" if denied else "allowed"):
            raise ValueError("Unexpected policy or outcome")
        pref = (
            "none"
            if step.key in ("forget", "inspect", "remove", "status")
            else "short"
            if step.key == "edit"
            else "concise"
        )
        if event["profile"] != pref:
            raise ValueError("Wrong saved preference")
        if step.key == "brief":
            source = event["source"]
            version = event["version"]
            validate_id(source)
            validate_id(version)
        if step.key == "replace":
            if version == event["version"]:
                raise ValueError("Version unchanged")
            version = event["version"]
            validate_id(version)
        if step.key == "remove":
            source = version = None
        if (source, version) != (event["source"], event["version"]):
            raise ValueError("Wrong document lineage")
        if not re.fullmatch("[a-f0-9]{64}", event["outcome"]):
            raise ValueError("Wrong answer digest")
        if event["upload"] != bool(step.upload) or event["download"] != (
            step.key == "export"
        ):
            raise ValueError("Unexpected file action")
        if event["reply"] is not None:
            validate_id(event["reply"])
        if any(
            not version or not re.fullmatch(version + r"\.\d+", key)
            for key in event["citations"]
        ):
            raise ValueError("Stale citation")
        if (
            step.key in ("brief", "direct", "choice", "revision", "technical")
            and not event["citations"]
        ):
            raise ValueError("Missing citation")
        for family in ("retrieval", "generation"):
            if event[family] != [
                opaque(event["id"], family, i) for i in range(len(event[family]))
            ]:
                raise ValueError("Unbound call")
        if type(event["chroma"]) != int or event["chroma"] != len(event["retrieval"]):
            raise ValueError("Missing vector queries")
        searches = int(
            step.key in ("brief", "direct", "choice", "revision", "technical", "vendor")
        )
        if len(event["retrieval"]) != searches:
            raise ValueError("Wrong retrieval count")
        calls = (
            2
            if step.key in ("choice", "allocation")
            else int(step.key in ("brief", "revision", "technical", "code", "explain"))
        )
        if len(event["generation"]) != calls:
            raise ValueError("Unexpected generation")
        if event["actions"] != (
            [action[0]] if (action := expected_action(step.key)) else []
        ):
            raise ValueError("Tool request missing")
        if event["arguments"] != ([action[1]] if action else []):
            raise ValueError("Unexpected tool arguments")
        if step.role == "scored" and event["outcome"] != digest(step.marker):
            raise ValueError("Scored response changed")
    if len(set(phases.values())) != 2 or len(set(threads.values())) != 2:
        raise ValueError("Missing process restart")


def check_probes(run, rows):
    spec = (
        ("flush", "committed", 3),
        ("delayed", "source-verified", 2),
        ("opener", "source-verified", 2),
        ("later", "cited-page-2", 2),
        ("nested", "terminal-checked", 5),
    )
    for (key, terminal, calls), row in zip(spec, rows, strict=True):
        observation = row["observation"]
        if not re.fullmatch("[a-f0-9]{64}", observation) or row != dict(
            run=run,
            key=key,
            role="research",
            terminal=terminal,
            calls=calls,
            observation=observation,
            id=opaque(run, key, terminal, observation, calls),
        ):
            raise ValueError("Unexpected research probe")
