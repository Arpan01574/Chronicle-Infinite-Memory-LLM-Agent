"""Run Chronicle's local Django API and Chainlit chat, or open the demo player."""

import argparse
from http.client import HTTPConnection, HTTPException
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import subprocess
import sys
from threading import Event

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from src.core.config import Settings, PROJECT, HOST
from src.core.health import doctor, owner, database


def project_python():
    """Use the project's interpreter when Run File inherits another project's venv."""
    for name in (".venv-local", ".venv"):
        folder = PROJECT / name
        python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if python.is_file():
            if (
                Path(sys.executable) != python
                and Path(sys.prefix).resolve() != folder.resolve()
            ):
                return python
            break
    return None


def setup_desktop(cfg):
    """Keep a stable local identity without prompting for credentials."""
    from src.core.identity import initialize_desktop
    from src.core.service import exclusive

    with exclusive(cfg.root):
        if (cfg.root / "owner.json").is_file():
            return
        if any(item.name != ".chronicle.lock" for item in cfg.root.iterdir()):
            raise RuntimeError(
                "This workspace contains files but has no owner. Restore the original "
                "owner.json or select an empty CHRONICLE_HOME."
            )
        initialize_desktop(cfg)


def ui_ready(port):
    connection = HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request("GET", "/")
        with connection.getresponse() as response:
            return response.status == 200
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def check_port(port):
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {port} unavailable. Select --port with a free port."
            ) from exc


def launch_options(cfg, *, desktop=False):
    check_port(cfg.port)
    cfg.require()
    account = owner(cfg)
    database(cfg)
    from src.ui.frontend import prepare_ui

    directory = prepare_ui(cfg, desktop=desktop)
    env = dict(
        os.environ,
        CHAINLIT_APP_ROOT=str(directory),
        CHRONICLE_HOME=str(cfg.root),
        CHAINLIT_AUTH_SECRET=account["secret"],
        CHRONICLE_PORT=str(cfg.port),
        CHRONICLE_ONLINE="1" if cfg.online else "0",
        CHRONICLE_MODEL=cfg.model,
        CHRONICLE_CONTEXT=str(cfg.context),
        CHRONICLE_DESKTOP="1" if desktop else "0",
        PYTHONPATH=str(PROJECT),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        ANONYMIZED_TELEMETRY="False",
        DO_NOT_TRACK="1",
    )
    return [
        sys.executable,
        "-m",
        "chainlit",
        "run",
        str(PROJECT / "src/ui/chat.py"),
        "--host",
        HOST,
        "--port",
        str(cfg.port),
        "--headless",
    ], dict(cwd=directory, env=env)


def launch(cfg, backend_port=0, *, desktop=False):
    from src.core.service import managed

    check_port(cfg.port)
    if desktop and not (cfg.root / "owner.json").is_file():
        setup_desktop(cfg)
    if not desktop and owner(cfg).get("desktop"):
        raise RuntimeError("For this passwordless workspace, run app.py without serve.")
    ticket = secrets.token_urlsafe(32) if desktop else None
    print("Starting Chronicle...", flush=True)
    stopped = Event()
    with managed(
        cfg, port=backend_port, stopped=stopped, desktop_ticket=ticket
    ) as address:
        args, options = launch_options(cfg, desktop=desktop)
        options["env"].update(
            CHRONICLE_BACKEND_PORT=str(address.port),
            CHRONICLE_BACKEND_PROOF=address.secret,
        )
        # A lifetime pipe also closes when this launcher is killed abruptly.
        args[2] = "src.ui.ui_runner"
        with subprocess.Popen(
            args,
            **options,
            stdin=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as child:
            try:
                while child.poll() is None:
                    if stopped.wait(0.3):
                        raise RuntimeError("Django service stopped unexpectedly")
                    if ticket and ui_ready(cfg.port):
                        import webbrowser

                        print(
                            "Opening Chronicle in your browser. Press Ctrl+C to stop.",
                            flush=True,
                        )
                        try:
                            opened = webbrowser.open(
                                f"http://{HOST}:{cfg.port}/chronicle/open#{ticket}"
                            )
                        except (OSError, webbrowser.Error):
                            opened = False
                        ticket = None
                        if not opened:
                            raise RuntimeError(
                                "Could not open the default browser. Set one and run app.py again."
                            )
                return child.returncode
            finally:
                if child.poll() is None:
                    child.stdin.close()
                    try:
                        child.wait(5)
                    except subprocess.TimeoutExpired:
                        child.kill()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["serve", "init", "doctor", "prepare", "backend", "videos"],
        nargs="?",
        help="Run without a command to open chat directly. Use serve for headless operation.",
    )
    parser.add_argument("--port", type=int, help="Chainlit port (default 8020)")
    parser.add_argument(
        "--backend-port",
        type=int,
        help="Django port (default automatic with chat, 8021 alone)",
    )
    args = parser.parse_args(argv)
    if args.command == "videos":
        import webbrowser

        gallery = PROJECT / "docs/assets/demo/index.html"
        if not gallery.is_file():
            raise RuntimeError("The demo player requires the docs/assets/demo folder.")
        if not webbrowser.open(gallery.as_uri()):
            raise RuntimeError(f"Open {gallery} in a browser.")
        return 0
    cfg = Settings(port=args.port) if args.port is not None else Settings()
    if args.command == "backend":
        from src.core.service import run

        return run(cfg, 8021 if args.backend_port is None else args.backend_port)
    if args.command == "doctor":
        return doctor(cfg)
    if args.command == "prepare":
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        from src.retrieval import reranking

        ONNXMiniLM_L6_V2()(["Prepare local embeddings"])
        if cfg.rerank:
            reranking.prepare()
        return 0
    if args.command == "init":
        from src.core.identity import initialize
        from src.core.service import exclusive

        with exclusive(cfg.root):
            initialize(cfg)
        return 0
    return launch(cfg, args.backend_port or 0, desktop=args.command is None)


if __name__ == "__main__":
    try:
        interpreter = project_python()
        if interpreter:
            sys.exit(
                subprocess.call(
                    [
                        str(interpreter),
                        "-B",
                        "-u",
                        str(PROJECT / "app.py"),
                        *sys.argv[1:],
                    ],
                    cwd=PROJECT,
                )
            )
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except sqlite3.Error:
        sys.exit(
            "Cannot open the local database. Check storage, locks and recovery options."
        )
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
