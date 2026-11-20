"""Bounded binary ingress for authenticated document endpoints."""

import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import re
import tempfile

from src.api.backend import Refused


def accepting(scope):
    return scope["method"] in {"POST", "PUT"} and re.fullmatch(
        r"/api/v1/threads/[\w-]{1,100}/documents(?:/[a-f0-9]{32})?", scope["path"]
    )


@contextmanager
def staging(root):
    directory = root / "staging"
    directory.mkdir(exist_ok=True, mode=0o700)
    if (
        directory.is_symlink()
        or directory.resolve() != directory
        or directory.is_junction()
    ):
        raise Refused(403, "denied")
    fd, name = tempfile.mkstemp(dir=directory, prefix="upload-", suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as stream:
            yield Path(name), stream
    finally:
        Path(name).unlink(missing_ok=True)


async def stream_upload(server, scope, headers, receive, send):
    from src.core import policy
    from src.api.backend import reject as respond_error
    from src.retrieval.indexing import HELP
    from urllib.parse import unquote

    async def reject(send, status, reason, drain=None):
        hint = {
            "size": HELP["oversize"],
            "timeout": "Check the connection and retry the upload.",
            "storage": "Check available space and workspace permissions.",
            "invalid": "Check the filename and upload size.",
        }.get(reason, HELP.get(reason))
        return await respond_error(send, status, reason, drain, next_action=hint)

    policy.action("upload")
    try:
        grant = server.backend.authorize(
            headers.get(b"authorization", b"").decode("latin1")
        )
        server.backend.gate.charge("upload")
        if headers.get(b"content-type") != b"application/octet-stream":
            raise Refused(415, "content_type")
        try:
            label = unquote(
                headers.get(b"x-document-name", b"").decode("ascii"), errors="strict"
            )
        except UnicodeError:
            raise Refused(400, "invalid") from None
        if (
            not label
            or len(label) > 150
            or re.search(r'[\x00-\x1f\x7f/\\:*?"<>|]', label)
        ):
            raise Refused(400, "invalid")
        if Path(label).suffix.lower() not in {".txt", ".md", ".pdf"}:
            raise Refused(400, "unsupported")
        maximum = server.backend.cfg.max_bytes
        declared = headers.get(b"content-length")
        if declared is not None and (
            not declared.isdigit() or len(declared) > 10 or int(declared) > maximum
        ):
            raise Refused(413, "size")
        with staging(server.backend.cfg.root) as (target, stream):
            size = 0
            async with asyncio.timeout(20):
                while True:
                    packet = await receive()
                    if packet["type"] == "http.disconnect":
                        return
                    part = packet.get("body", b"")
                    size += len(part)
                    if size > maximum:
                        stream.close()
                        target.unlink(missing_ok=True)
                        return await reject(
                            send,
                            413,
                            "size",
                            receive if packet.get("more_body") else None,
                        )
                    stream.write(part)
                    if not packet.get("more_body"):
                        break
            stream.close()
            if declared is not None and int(declared) != size:
                target.unlink(missing_ok=True)
                return await reject(send, 400, "invalid")
            if not size:
                target.unlink(missing_ok=True)
                return await reject(send, 400, "blank")
            if grant is not server.backend.authorize(
                headers[b"authorization"].decode("latin1")
            ):
                return await reject(send, 401, "unauthorized")
            normalized = [
                (k, v)
                for k, v in scope["headers"]
                if k.lower() not in (b"content-length", b"transfer-encoding")
            ]
            pending = True

            async def replay():
                nonlocal pending
                if pending:
                    pending = False
                    return {"type": "http.request", "body": b"", "more_body": False}
                return await receive()

            async def publish(packet):
                if packet["type"] == "http.response.start":
                    target.unlink(missing_ok=True)
                await send(packet)

            await server.django(
                dict(
                    scope,
                    headers=normalized,
                    chronicle=server.backend,
                    upload=(target, label),
                ),
                replay,
                publish,
            )
    except policy.Throttled:
        return await reject(send, 429, "throttled", receive)
    except Refused as exc:
        return await reject(send, exc.status, exc.code, receive)
    except TimeoutError:
        return await reject(send, 408, "timeout")
    except OSError:
        return await reject(send, 503, "storage")
