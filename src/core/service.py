"""One workspace owner, shared by the local CLI and the UI launcher."""

from contextlib import contextmanager, asynccontextmanager, ExitStack
from dataclasses import dataclass, field, asdict
import asyncio
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import time

from filelock import FileLock, Timeout
import uvicorn

from src.core.config import HOST
from src.ui.client import Client, ClientError


class Busy(RuntimeError):
    pass


@contextmanager
def exclusive(root: Path):
    if root.resolve() != root or root.is_symlink() or root.is_junction():
        raise RuntimeError("Select an unlinked local workspace")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / ".chronicle.lock"
    if path.is_symlink() or path.is_junction():
        raise RuntimeError("Unexpected workspace lock")
    lock = FileLock(str(path), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        raise Busy(
            "Workspace busy. Close Chronicle before running maintenance."
        ) from None
    try:
        yield
    finally:
        lock.release()


@dataclass(frozen=True)
class Endpoint:
    port: int
    secret: str = field(repr=False)
    operator: str = field(repr=False)

    def __post_init__(self):
        if (
            type(self.port) is not int
            or not 0 < self.port < 65536
            or not all(
                isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x)
                for x in (self.secret, self.operator)
            )
        ):
            raise ValueError("Invalid local backend configuration")

    def client(self):
        return Client(self.port, proof=self.secret)


def descriptor(cfg):
    directory = cfg.root / "runtime"
    path = directory / "backend.json"
    if directory.resolve() != directory or directory.is_junction() or path.is_symlink():
        raise RuntimeError("Unexpected backend runtime directory")
    return path


def read_endpoint(cfg):
    try:
        path = descriptor(cfg)
        if path.stat().st_size > 1024:
            raise ValueError
        return Endpoint(**json.loads(path.read_text(encoding="utf8")))
    except (OSError, ValueError, TypeError):
        raise Busy("The workspace is locked and its service is not ready.") from None


@contextmanager
def published(cfg, address):
    path = descriptor(cfg)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if path.exists():
        # A valid stale descriptor can remain after a forced process exit.
        # Never overwrite an unrelated or malformed file.
        read_endpoint(cfg)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf8"
    ) as target:
        json.dump(asdict(address), target)
    try:
        os.replace(target.name, path)
        yield
    finally:
        Path(target.name).unlink(missing_ok=True)
        if path.is_file() and read_endpoint(cfg) == address:
            path.unlink()


@asynccontextmanager
async def cli_client(address):
    client = address.client()
    try:
        await client.login_operator(address.operator)
        status = await client.request("GET", "sessions/current")
        client.online = status["online"]
        yield client
    finally:
        try:
            await client.logout()
        except ClientError:
            pass


def start(cfg, port, listener, *, desktop_ticket=None):
    from src.api.backend import application
    from src.agent.llm import local_process

    if port == cfg.port or not 0 <= port < 65536:
        raise ValueError("Choose a distinct backend port")
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    listener.bind((HOST, port))
    port = listener.getsockname()[1]
    if port == cfg.port:
        raise RuntimeError("Backend and UI ports overlap")
    local_process()
    service = application(cfg, port)
    if desktop_ticket is not None:
        service.backend.enable_desktop(desktop_ticket)
    server = uvicorn.Server(
        uvicorn.Config(
            service,
            host=HOST,
            port=port,
            workers=1,
            proxy_headers=False,
            access_log=False,
            ws="none",
            lifespan="off",
            server_header=False,
            limit_concurrency=64,
            timeout_keep_alive=5,
            timeout_graceful_shutdown=8,
            log_config=None,
        )
    )
    address = Endpoint(port, service.backend.proof, service.backend.operator)
    return server, address, service.backend.store


@contextmanager
def managed(cfg, *, port=0, attach=False, stopped=None, desktop_ticket=None):
    cfg.require()
    with workspace_owner(cfg, attach) as joined:
        if joined:
            yield joined
            return
        from src.retrieval import vectors

        with socket.socket() as listener, ExitStack() as resources:
            server, address, store = start(
                cfg, port, listener, desktop_ticket=desktop_ticket
            )
            resources.enter_context(vectors.owned(store))

            def serve():
                try:
                    server.run(sockets=[listener])
                finally:
                    if stopped is not None:
                        stopped.set()

            worker = threading.Thread(
                target=serve, daemon=True, name="chronicle-django"
            )
            worker.start()
            try:
                end = time.monotonic() + 15
                while not server.started:
                    if not worker.is_alive() or time.monotonic() > end:
                        raise RuntimeError("Backend failed to start")
                    time.sleep(0.02)

                async def probe():
                    async with cli_client(address):
                        pass

                asyncio.run(probe())
                with published(cfg, address):
                    yield address
            finally:
                server.should_exit = True
                worker.join(12)
                if worker.is_alive():
                    raise RuntimeError("Backend did not stop cleanly")


@contextmanager
def workspace_owner(cfg, attach):
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive(cfg.root))
        except Busy:
            if not attach:
                raise
            # A socket can answer /ready while the first authenticated probe
            # and the atomic runtime-file publication are still in progress.
            deadline = time.monotonic() + 3
            while not descriptor(cfg).exists() and time.monotonic() < deadline:
                time.sleep(0.04)
            yield read_endpoint(cfg)
        else:
            yield None


def run(cfg, port):
    stopped = threading.Event()
    with managed(cfg, port=port, stopped=stopped) as address:
        print(f"Chronicle backend ready at http://{HOST}:{address.port}", flush=True)
        try:
            stopped.wait()
            raise RuntimeError("Django service stopped unexpectedly")
        except KeyboardInterrupt:
            return 0
