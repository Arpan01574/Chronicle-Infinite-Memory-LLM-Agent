"""Check the review inventory, dependency declarations and local documentation."""

import ast
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path
import re
import sys
import tempfile
import tomllib
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from markdown_it import MarkdownIt
from PIL import Image

from src.evaluation.provenance import files
from src.core.config import PROJECT

GROUPS = ("requirements.txt", "pyproject.toml")
ALIASES = {"PIL": "pillow", "markdown_it": "markdown-it-py"}


def pins(paths):
    declared = set()
    groups = []

    def verify(lines, name):
        for line in lines:
            if not isinstance(line, str):
                raise ValueError(f"Unexpected dependency entry in {name}")
            if not line.strip() or line.startswith("#"):
                continue
            package, separator, expected = line.partition("==")
            key = package.lower()
            if not separator or key in declared or version(package) != expected:
                raise ValueError(f"Check dependency {package} in {name}")
            declared.add(key)
        groups.append(declared.copy())

    verify(paths["requirements.txt"].read_text(encoding="utf8").splitlines(), "runtime")
    extras = tomllib.loads(paths["pyproject.toml"].read_text(encoding="utf8"))[
        "dependency-groups"
    ]
    if extras["dev"][0] != {"include-group": "evaluation"}:
        raise ValueError("Development checks require the evaluation dependencies")
    verify(extras["evaluation"], "evaluation")
    verify(extras["dev"][1:], "dev")
    return groups


def check_imports(name, path, groups):
    source = path.read_bytes()
    compile(source, name, "exec")
    imports = set()
    for node in ast.walk(ast.parse(source, filename=name)):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom) and not node.level:
            imports.add(node.module.split(".")[0])
    needed = {
        ALIASES.get(k, k.replace("_", "-").lower())
        for k in imports - sys.stdlib_module_names - {"src", "app"}
    }
    # Runtime, evaluation and development dependencies are checked separately.
    if name.startswith("src/tests/") or name == "src/evaluation/rehearse.py":
        group = 2
    elif name.startswith("src/evaluation/"):
        group = 1
    else:
        group = 0
    # The isolated worker runs under -I with its own verified dependency group.
    missing = needed - (
        {"ragas"} if name == "src/evaluation/ragas_worker.py" else groups[group]
    )
    if missing:
        raise ValueError(f"Undeclared imports in {name}: {sorted(missing)}")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.destinations = []
        self.ids = set()
        self.heading = None

    def handle_starttag(self, tag, attrs):
        if re.fullmatch(r"h[1-6]", tag):
            self.heading = ""
        for key, value in attrs:
            if value and key in ("src", "href", "poster"):
                self.destinations.append(value)
            if value and key == "id":
                self.ids.add(value)

    def handle_data(self, text):
        if self.heading is not None:
            self.heading += text

    def handle_endtag(self, tag):
        if re.fullmatch(r"h[1-6]", tag) and self.heading is not None:
            base = re.sub(r"[^\w -]", "", self.heading.lower()).replace(" ", "-")
            slug = base
            i = 0
            while slug in self.ids:
                i += 1
                slug = f"{base}-{i}"
            self.ids.add(slug)
            self.heading = None


def check_links(paths):
    render = MarkdownIt("commonmark", {"html": True}).enable("table").render
    pages = {}
    for path in paths.values():
        if path.suffix in {".md", ".html"}:
            page = Links()
            source = path.read_text(encoding="utf8")
            page.feed(render(source) if path.suffix == ".md" else source)
            page.close()
            pages[path] = page
    allowed = set(paths.values())
    for path, page in pages.items():
        for href in page.destinations:
            url = urlsplit(href)
            if url.scheme in {"https", "http"} and url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if (
                url.scheme
                or url.netloc
                or target not in allowed
                or (
                    url.fragment
                    and target in pages
                    and unquote(url.fragment) not in pages[target].ids
                )
            ):
                raise ValueError(f"Unresolved reference in {path.name}: {href}")
    return len(pages)


def check_report():
    from src.evaluation.dataset import corpus, plan
    from src.evaluation.publication import approved
    from src.evaluation.runner import execute, rebuild

    items = corpus()
    manifest = plan(items)
    with tempfile.TemporaryDirectory() as d:
        run, report = execute(items, manifest, "offline", Path(d), "fixture")
        if rebuild(run) != report or report["mode"] != "offline":
            raise ValueError("Inconsistent fixture report")
        result = approved(report)
        if (
            result["counts"]["passed"] != manifest["turns"]
            or result["kind"] != "synthetic fixture replay only"
        ):
            raise ValueError("Check fixture coverage and label")
    return manifest["turns"]


def main():
    paths = dict(files(PROJECT))
    for path in (PROJECT / "src").rglob("*.py"):
        name = path.relative_to(PROJECT).as_posix()
        if name != "src/evaluation/prompt.py" and name not in paths:
            raise ValueError(f"Unlisted Python module: {name}")
    groups = pins(paths)
    for name, path in paths.items():
        if path.suffix == ".py":
            check_imports(name, path, groups)
        elif path.suffix == ".svg":
            if (
                ElementTree.parse(path).getroot().tag
                != "{http://www.w3.org/2000/svg}svg"
            ):
                raise ValueError(f"Invalid SVG {name}")
        elif path.suffix in {".png", ".jpg", ".webp"}:
            with Image.open(path) as image:
                image.verify()
    for required in (
        "src/storage/schema.sql",
        "src/storage/upgrades.py",
        "src/tests/__main__.py",
        "src/ui/assets/chronicle.js",
        "app.py",
        "src/ui/chainlit.md",
    ):
        if paths[required].stat().st_size == 0:
            raise ValueError(f"Empty resource {required}")
    ui = tomllib.loads(paths["src/ui/ui.toml"].read_text(encoding="utf8"))
    if ui["project"]["enable_telemetry"] or ui["features"]["unsafe_allow_html"]:
        raise ValueError("Unsafe UI defaults")
    for key in ("custom_css", "custom_meta_image_url"):
        url = ui["UI"][key]
        if (
            not url.startswith("/public/")
            or "src/ui/assets/" + url.removeprefix("/public/") not in paths
        ):
            raise ValueError(f"Missing asset {key}")
    pages = check_links(paths)
    count = check_report()
    print(
        f"Verified {len(paths)} files, {len(groups[-1])} dependencies, {pages} pages and {count} offline fixture turns."
    )


if __name__ == "__main__":
    main()
