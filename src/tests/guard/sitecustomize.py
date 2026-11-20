"""Guard the offline Python suite and Python children against accidental real I/O."""

import ipaddress
import os
from pathlib import Path
import sys


def install():
    if getattr(sys, "_chronicle_guard", False):
        return
    directory = Path(__file__).resolve().parent
    # A project-only UI subprocess loads the copy at the temporary export root.
    roots = {directory.parents[2] if directory.name == "guard" else directory}
    if os.getenv("CHRONICLE_TEST_ORIGIN"):
        roots.add(Path(os.environ["CHRONICLE_TEST_ORIGIN"]).resolve())
    forbidden = [
        root / name
        for root in roots
        for name in (
            "data",
            "src/evaluation/prompt.py",
            ".files",
            ".chainlit",
            ".env",
            "user_downloads",
            "uploads",
        )
    ]
    forbidden.append(Path.home() / ".chronicle")
    if os.getenv("CHRONICLE_PRIVATE_HOME"):
        forbidden.append(Path(os.environ["CHRONICLE_PRIVATE_HOME"]).resolve())

    def guard(event, args):
        if (
            event in {"open", "sqlite3.connect"}
            and args
            and isinstance(args[0], (str, bytes))
        ):
            # Avoid resolving every path of every imported third party module.
            name = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if any(name == p or name.startswith(p + os.sep) for p in prefixes):
                raise AssertionError("Private store access")
        if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
            target = args if event == "socket.getaddrinfo" else args[1]
            if isinstance(target, tuple) and target[0] not in {None, "localhost"}:
                try:
                    if ipaddress.ip_address(target[0]).is_loopback:
                        return
                except ValueError:
                    pass
                raise AssertionError("Unexpected network")

    prefixes = tuple(os.path.normcase(os.fspath(p)) for p in forbidden)
    sys.addaudithook(guard)
    sys._chronicle_guard = True


if os.environ.get("CHRONICLE_TEST_GUARD") == "1":
    install()
