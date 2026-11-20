"""Loopback-only scripted Ollama transport for synthetic controller diagnostics."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from unittest.mock import patch

from src.agent import prompt
from src.core.config import HOST


@contextmanager
def transport(respond):
    """Keep the production ChatOllama adapter. Replace only its loopback peer."""

    class Peer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/api/chat" or self.headers.get("Authorization"):
                self.send_error(400)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = respond(payload["messages"])
            data = json.dumps(
                dict(
                    model=payload["model"],
                    done=True,
                    done_reason="stop",
                    message=dict(role="assistant", content=text),
                )
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer((HOST, 0), Peer) as server:
        worker = Thread(target=server.serve_forever, args=(0.025,), daemon=True)
        worker.start()
        try:
            with (
                patch(
                    "src.core.health.model_identity",
                    return_value=dict(model_digest="scripted-http-v1"),
                ),
                patch("src.agent.prompt.local_counter", return_value=prompt.cost),
                patch("src.agent.llm.OLLAMA", f"http://{HOST}:{server.server_port}"),
            ):
                yield
        finally:
            server.shutdown()
            worker.join(3)
