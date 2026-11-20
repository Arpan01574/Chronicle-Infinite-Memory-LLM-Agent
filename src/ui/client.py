"""Typed, loopback-only client shared by Chronicle's local front ends."""

import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import quote
import httpx
from src.core.config import HOST


class ClientError(RuntimeError):
    def __init__(self, status: int, code: str, *, next_action=None):
        self.status, self.code = status, code
        if isinstance(next_action, str) and 0 < len(next_action) <= 200:
            super().__init__(next_action)
            return
        if code == "index_pending":
            super().__init__(
                "Index update pending. Check the embedding cache and retry the rebuild."
            )
            return
        super().__init__(
            {
                401: "Session expired. Restart app.py to reopen chat."
                if os.getenv("CHRONICLE_DESKTOP") == "1"
                else "Session expired. Sign in again.",
                403: "This action is unavailable.",
                404: "The requested item is no longer available.",
                409: "This item changed. Refresh the conversation.",
                413: "The request is too large.",
                429: "Too many requests. Try again shortly.",
                503: "Chronicle backend unavailable. Check the local Django service.",
                504: "Request timed out.",
            }.get(status, "Could not complete this request.")
        )


def part(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", value):
        raise ClientError(400, "invalid")
    return value


@dataclass
class Client:
    port: int
    owner: str = ""
    token: str = field(default="", repr=False)
    expires: float = 0.0
    created: str = ""
    proof: str = field(default="", repr=False)
    online: bool = False

    @classmethod
    def local(cls):
        proof = os.environ.get("CHRONICLE_BACKEND_PROOF")
        if not proof:
            raise ClientError(503, "unavailable")
        return cls(int(os.environ["CHRONICLE_BACKEND_PORT"]), proof=proof)

    @property
    def valid(self):
        return bool(self.token and self.expires > time.monotonic())

    async def request(
        self, method: str, path: str, *, raw=False, turn=False, upload=False, **options
    ):
        if (
            not 0 < self.port < 65536
            or not re.fullmatch(r"[a-zA-Z0-9_/-]+", path)
            or path.startswith("/")
        ):
            raise ClientError(400, "invalid")
        headers = options.pop("headers", {})
        if path != "sessions":
            if not self.valid:
                self.token = ""
                raise ClientError(401, "unauthorized")
            headers["Authorization"] = "Bearer " + self.token
        try:
            async with httpx.AsyncClient(
                base_url=f"http://{HOST}:{self.port}/api/v1/",
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(155, connect=2),
            ) as client:
                if self.proof:
                    import hmac, secrets

                    nonce = secrets.token_hex(32)
                    check = await client.get(
                        "ready", headers={"X-Chronicle-Challenge": nonce}, timeout=3
                    )
                    expected = hmac.digest(
                        self.proof.encode(), nonce.encode(), "sha256"
                    ).hex()
                    payload = check.json() if check.status_code == 200 else {}
                    supplied = (
                        payload.get("proof") if isinstance(payload, dict) else None
                    )
                    if not isinstance(supplied, str) or not secrets.compare_digest(
                        supplied.encode(), expected.encode()
                    ):
                        raise ClientError(503, "unverified")
                response = await client.request(
                    method, path, headers=headers, **options
                )
            if response.status_code == 401:
                self.token = ""
                raise ClientError(401, "unauthorized")
            if raw and response.status_code == 200:
                return response
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError
            if response.is_success or (turn and "actions" in body and "status" in body):
                return body
            raise ClientError(
                response.status_code,
                body.get("status", "error"),
                next_action=body.get("next_action") if upload else None,
            )
        except httpx.ConnectTimeout:
            raise ClientError(503, "unavailable") from None
        except httpx.TimeoutException:
            raise ClientError(504, "timeout") from None
        except (ValueError, httpx.HTTPError):
            raise ClientError(503, "unavailable") from None

    async def login(self, username: str, password: str):
        data = await self.request(
            "POST", "sessions", json={"username": username, "password": password}
        )
        return self.accept(data)

    async def login_desktop(self, ticket: str):
        if not self.proof:
            raise ClientError(503, "unverified")
        return self.accept(
            await self.request("POST", "sessions", json={"desktop": ticket})
        )

    async def login_operator(self, operator: str):
        if not self.proof:
            raise ClientError(503, "unverified")
        return self.accept(
            await self.request("POST", "sessions", json={"operator": operator})
        )

    def accept(self, data):
        self.owner = data["owner"]
        self.created = data["created"]
        self.token = data["token"]
        self.expires = time.monotonic() + data["expires_in"]
        return self

    async def logout(self):
        try:
            if self.valid:
                await self.request("DELETE", "sessions/current")
        finally:
            self.token = ""

    async def ensure(self, thread: str):
        return await self.request("POST", "threads", json={"id": part(thread)})

    async def history(self, thread: str):
        return await self.request("GET", f"threads/{part(thread)}/history")

    async def settings(self, thread: str, changes: dict | None = None):
        url = f"threads/{part(thread)}/settings"
        current = await self.request("GET", url)
        if changes is None:
            return current
        return await self.request(
            "PATCH", url, json={**changes, "revision": current["revision"]}
        )

    async def turn(
        self, thread: str, mid: str, prompt: str, versions=(), summary=False
    ):
        return await self.request(
            "POST",
            f"threads/{part(thread)}/turns",
            turn=True,
            json=dict(
                prompt=prompt,
                operation=part(mid),
                versions=list(versions),
                summary=summary,
            ),
        )

    async def cancel(self, mid: str):
        return await self.request("POST", f"operations/{part(mid)}/cancel", json={})

    async def file(self, thread: str, element: str) -> httpx.Response:
        return await self.request(
            "GET", f"threads/{part(thread)}/files/{part(element)}", raw=True
        )

    async def upload(
        self,
        thread: str,
        name: str,
        content: bytes,
        replace: str | None = None,
        step: str | None = None,
    ):
        path = f"threads/{part(thread)}/documents"
        headers = {
            "Content-Type": "application/octet-stream",
            "X-Document-Name": quote(name, safe=""),
        }
        if step:
            headers["X-Upload-Step"] = part(step)
        if replace:
            inventory = await self.request("GET", path)
            old = next(
                (row for row in inventory["documents"] if row["name"] == replace), None
            )
            if not old:
                raise ClientError(404, "missing")
            path += "/" + part(old["source_id"])
            headers["If-Match"] = old["version"]
        return await self.request(
            "PUT" if replace else "POST",
            path,
            headers=headers,
            content=content,
            upload=True,
        )
