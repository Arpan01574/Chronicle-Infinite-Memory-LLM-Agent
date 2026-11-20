"""Generate a local Chainlit build without changing the package or operator files."""

from importlib.util import find_spec
import json
from pathlib import Path
import re
import shutil
import tomllib

from src.core.config import PROJECT


def local_shell(template):
    # Remove third-party includes before the browser can preconnect or fetch them.
    template = re.sub(
        r"""<link\b[^>]*\bhref\s*=\s*["'](?:https?:)?//[^>]*>""",
        "",
        template,
        flags=re.IGNORECASE,
    )
    if re.search(r"""(?:src|href)\s*=\s*["'](?:https?:)?//""", template, re.I):
        raise RuntimeError("Review the packaged frontend before using it offline")
    return template


def operator_config(cfg):
    settings = (
        (PROJECT / "src/ui/ui.toml")
        .read_text(encoding="utf8")
        .replace("PORT_NUMBER", str(cfg.port))
    )
    path = cfg.root / "ui/.chainlit/config.toml"
    if path.is_file():
        ui = tomllib.loads(path.read_text(encoding="utf-8-sig")).get("UI", {})
        if not isinstance(ui, dict):
            raise ValueError("Check the [UI] section in the operator configuration")
        for field in ("name", "description"):
            if field in ui:
                value = ui[field]
                if not isinstance(value, str) or not re.fullmatch(
                    r'[^<>"&\x00-\x1f]{1,150}', value
                ):
                    raise ValueError(f"Invalid UI {field}")
                settings = re.sub(
                    f"^{field} = .*$",
                    lambda _: f"{field} = " + json.dumps(value, ensure_ascii=False),
                    settings,
                    flags=re.M,
                )
    tomllib.loads(settings)
    return settings


def prepare_ui(cfg, *, desktop=False):
    directory = cfg.ui_root
    if not directory.resolve().is_relative_to(cfg.root.resolve()):
        raise ValueError("Choose a private local UI directory")
    config = operator_config(cfg)
    package = find_spec("chainlit")
    if not package or not package.origin:
        raise RuntimeError("Install the pinned Chainlit dependency")
    frontend = Path(package.origin).parent / "frontend/dist"
    html = local_shell((frontend / "index.html").read_text(encoding="utf8"))
    web = "enabled" if cfg.online else "disabled"
    launch_mode = ' data-desktop="true"' if desktop else ""
    html = html.replace(
        "</head>",
        f'<script defer src="/public/chronicle.js" data-web="{web}"{launch_mode}></script></head>',
        1,
    )
    # Chainlit serves /public from the private runtime directory.
    assets = PROJECT / "src/ui/assets"
    public = directory / "public"
    public.mkdir(parents=True, exist_ok=True)
    for name in (
        "code.svg",
        "document.svg",
        "search.svg",
        "teacher.svg",
        "favicon.svg",
        "custom.css",
        "chronicle.js",
        "desktop.js",
    ):
        shutil.copyfile(assets / name, public / name)
    for theme in ("light", "dark"):
        shutil.copyfile(assets / "favicon.svg", public / f"logo_{theme}.svg")
    shutil.copyfile(PROJECT / "src/ui/chainlit.md", directory / "chainlit.md")
    build = directory / "frontend"
    shutil.copytree(frontend / "assets", build / "assets", dirs_exist_ok=True)
    (build / "index.html").write_text(html, encoding="utf8")
    target = directory / ".chainlit/config.toml"
    target.parent.mkdir(exist_ok=True)
    target.write_text(config, encoding="utf8")
    return directory
