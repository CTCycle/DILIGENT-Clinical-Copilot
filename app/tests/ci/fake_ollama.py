# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

"""Minimal deterministic Ollama protocol fixture for browser regression."""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock
from typing import Any

DEFAULT_MODEL = "qwen3.5:2b"


###############################################################################
class FakeOllamaState:

    # -------------------------------------------------------------------------
    def __init__(self, model: str, chat_delay: float = 0.0) -> None:
        self.lock = Lock()
        self.chat_delay = chat_delay
        self.models: set[str] = {model}
        # Pull controls for lifecycle tests: hold keeps a pull open until released,
        # fail makes it end with a stream error instead of success.
        self.pull_hold = False
        self.pull_fail = False
        self.pull_gate = Event()
        self.pull_gate.set()

    # -------------------------------------------------------------------------
    def configure_pull(self, *, hold: bool, fail: bool) -> None:
        with self.lock:
            self.pull_hold = hold
            self.pull_fail = fail
        if hold:
            self.pull_gate.clear()
        else:
            self.pull_gate.set()

    # -------------------------------------------------------------------------
    def list_models(self) -> list[str]:
        with self.lock:
            return sorted(self.models)

    # -------------------------------------------------------------------------
    def add_model(self, model: str) -> None:
        with self.lock:
            self.models.add(model)


###############################################################################
class FakeOllamaHandler(BaseHTTPRequestHandler):
    server: "FakeOllamaServer"

    # -------------------------------------------------------------------------
    def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -------------------------------------------------------------------------
    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        return payload if isinstance(payload, dict) else {}

    # -------------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path == "/" or self.path == "/api/tags":
            self._send_json(self._tags_payload())
            return
        if self.path == "/api/ps":
            self._send_json({"models": []})
            return
        if self.path == "/api/version":
            self._send_json({"version": "ci-fake"})
            return
        self._send_json({"error": "not found"}, status=404)

    # -------------------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path == "/__control/pull":
            payload = self._read_json()
            self.server.state.configure_pull(
                hold=bool(payload.get("hold")), fail=bool(payload.get("fail"))
            )
            self._send_json({"status": "ok"})
            return
        if self.path == "/api/pull":
            payload = self._read_json()
            model = str(payload.get("name", "")).strip() or DEFAULT_MODEL
            if bool(payload.get("stream")):
                self._stream_pull(model)
            else:
                self.server.state.add_model(model)
                self._send_json({"status": "success", "model": model})
            return
        if self.path == "/api/show":
            payload = self._read_json()
            model = str(payload.get("name", "")).strip() or DEFAULT_MODEL
            self._send_json(
                {
                    "details": {
                        "family": "qwen",
                        "parameter_size": "2B",
                        "quantization_level": "Q4_K_M",
                    },
                    "model_info": {"general.architecture": "qwen"},
                    "name": model,
                }
            )
            return
        if self.path == "/api/chat":
            self._read_json()
            # Optional per-request delay keeps manual lifecycle checks observable.
            time.sleep(self.server.state.chat_delay)
            self._send_json({"model": DEFAULT_MODEL, "done": True, "message": {"role": "assistant", "content": "{}"}})
            return
        if self.path in {"/api/embed", "/api/embeddings"}:
            payload = self._read_json()
            input_value = payload.get("input", payload.get("prompt", []))
            inputs = input_value if isinstance(input_value, list) else [input_value]
            self._send_json({"embeddings": [[0.0, 1.0] for _ in inputs]})
            return
        self._send_json({"error": "not found"}, status=404)

    # -------------------------------------------------------------------------
    def _write_line(self, payload: dict[str, Any]) -> None:
        self.wfile.write((json.dumps(payload) + "\n").encode("utf-8"))
        self.wfile.flush()

    # -------------------------------------------------------------------------
    def _stream_pull(self, model: str) -> None:
        # No Content-Length: the stream ends when the connection closes.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        state = self.server.state
        self._write_line({"status": f"pulling {model}", "total": 100, "completed": 25})
        deadline = time.monotonic() + 120
        while not state.pull_gate.wait(timeout=0.5):
            if time.monotonic() > deadline:
                break
            self._write_line({"status": f"pulling {model}", "total": 100, "completed": 50})
        if state.pull_fail:
            self._write_line({"error": "pull failed: simulated registry outage"})
            return
        state.add_model(model)
        self._write_line({"status": "success", "model": model})

    # -------------------------------------------------------------------------
    def _tags_payload(self) -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": model,
                    "model": model,
                    "size": 1_000_000,
                    "digest": "ci-fake-digest",
                    "details": {
                        "family": "qwen",
                        "parameter_size": "2B",
                        "quantization_level": "Q4_K_M",
                    },
                }
                for model in self.server.state.list_models()
            ]
        }

    # -------------------------------------------------------------------------
    def log_message(self, _format: str, *_args: object) -> None:
        return


###############################################################################
class FakeOllamaServer(ThreadingHTTPServer):

    # -------------------------------------------------------------------------
    def __init__(self, address: tuple[str, int], model: str, chat_delay: float = 0.0) -> None:
        self.state = FakeOllamaState(model, chat_delay)
        super().__init__(address, FakeOllamaHandler)


###############################################################################
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--chat-delay", type=float, default=0.0, help="Seconds each /api/chat request waits.")
    args = parser.parse_args()
    server = FakeOllamaServer((args.host, args.port), args.model, args.chat_delay)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
