"""Deterministic local HTTP models; actual SDK, parser and stores remain real."""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class LocalModels:
    def __init__(self, *, rich=False):
        self.rich = rich
        self.calls: list[str] = []
        self.lock = threading.Lock()
        self.block_at: int | None = None
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.base_url = ""

    def respond(self, path, body):
        if path.endswith("/embeddings"):
            inputs = body["input"]
            inputs = [inputs] if isinstance(inputs, str) else inputs
            return {
                "object": "list",
                "model": body["model"],
                "data": [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [
                            0.1 + b / 255 for b in hashlib.sha256(str(t).encode()).digest()
                        ],
                    }
                    for i, t in enumerate(inputs)
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        if not path.endswith("/chat/completions"):
            raise ValueError(path)
        signature = hashlib.sha256(
            json.dumps(body["messages"], sort_keys=True).encode()
        ).hexdigest()
        with self.lock:
            self.calls.append(signature)
            number = len(self.calls)
        if number == self.block_at:
            self.blocked.set()
            self.release.wait(timeout=90)
        result = {
            "type": "response",
            "data": {
                "items": [
                    {
                        "title": f"Acme project {signature[:8]}",
                        "content": "Acme Corporation completed the database migration.",
                        "entities": [
                            {
                                "type": "organization",
                                "name": "Acme Corporation",
                                "description": "Company",
                            }
                        ],
                        "is_valid": True,
                    }
                ]
            },
        }
        if self.rich:
            result["data"]["items"][0].update(
                reason="The first item records the completed migration.",
                references=[1],
                summary="Acme completed a migration.",
                children=[],
            )
        return {
            "id": f"chat-{signature[:8]}",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(result)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }


@contextmanager
def local_models(*, rich=False):
    models = LocalModels(rich=rich)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = json.dumps(models.respond(self.path, body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            try:
                self.wfile.write(response)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    models.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield models
    finally:
        models.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
