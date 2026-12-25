"""A real local HTTP server that imitates an OpenAI-compatible upstream."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

NL = chr(10)
CRLF = (chr(13) + chr(10)).encode()


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class RecordedRequest:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass
class MockUpstream:
    url: str
    requests: list[RecordedRequest] = field(default_factory=list)
    mode: str = "ok"
    # Per-request modes consumed in order before falling back to mode.
    script: list[str] = field(default_factory=list)
    delay_seconds: float = 0.0
    stream_gap_seconds: float = 0.05
    # Assistant text to answer with instead of the default, streamed in small pieces.
    reply: str | None = None

    @property
    def last(self) -> RecordedRequest:
        return self.requests[-1]


def _completion(model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello from " + model},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def _chunk(model: str, delta: dict[str, Any], finish: str | None = None) -> str:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return "data: " + json.dumps(payload) + NL + NL


def _handler_factory(state: MockUpstream) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw)
            state.requests.append(
                RecordedRequest(
                    path=self.path,
                    headers={k.lower(): v for k, v in self.headers.items()},
                    body=body,
                )
            )
            if state.delay_seconds:
                time.sleep(state.delay_seconds)

            mode = state.script.pop(0) if state.script else state.mode
            if mode == "400":
                self._send_json(
                    400, {"error": {"message": "bad param", "type": "invalid_request_error"}}
                )
                return
            if mode == "400-echo":
                message = "bad value: jane@example.com"
                self._send_json(400, {"error": {"message": message}})
                return
            if mode == "500":
                self._send_json(
                    500, {"error": {"message": "internal failure", "type": "server_error"}}
                )
                return
            if mode == "401":
                self._send_json(401, {"error": {"message": "bad key", "type": "auth_error"}})
                return
            if mode == "429":
                self._send_json(
                    429,
                    {"error": {"message": "slow down", "type": "rate_limit_error"}},
                    {"retry-after": "3"},
                )
                return
            if mode == "non-json":
                self._send_json(200, b"<html>not json</html>")
                return
            if mode == "disconnect":
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return

            model = body.get("model", "")
            if body.get("stream"):
                self._stream(model, mode)
                return
            completion = _completion(model)
            if state.reply is not None:
                completion["choices"][0]["message"]["content"] = state.reply
            self._send_json(200, completion)

        def _stream(self, model: str, mode: str) -> None:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()

            def write_chunk(text: str) -> None:
                data = text.encode()
                self.wfile.write(f"{len(data):X}".encode() + CRLF + data + CRLF)
                self.wfile.flush()

            text = state.reply
            parts = ["hel", "lo"]
            if text is not None:
                parts = [text[i : i + 3] for i in range(0, len(text), 3)]
            pieces = [
                _chunk(model, {"role": "assistant", "content": ""}),
                *[_chunk(model, {"content": part}) for part in parts],
                _chunk(model, {}, "stop"),
            ]
            for i, piece in enumerate(pieces):
                write_chunk(piece)
                if mode == "stream-break" and i == 1:
                    time.sleep(state.stream_gap_seconds)
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                time.sleep(state.stream_gap_seconds if text is None else 0)
            write_chunk("data: [DONE]" + NL + NL)
            self.wfile.write(b"0" + CRLF + CRLF)
            self.wfile.flush()

    return Handler


@contextmanager
def serve_upstream() -> Iterator[MockUpstream]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    state = MockUpstream(url=f"http://127.0.0.1:{server.server_address[1]}/v1")
    server.RequestHandlerClass = _handler_factory(state)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def upstream() -> Iterator[MockUpstream]:
    with serve_upstream() as state:
        yield state


@pytest.fixture
def closed_port() -> int:
    """A port with nothing listening on it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
