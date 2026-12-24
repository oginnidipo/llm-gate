"""Rewrite an OpenAI-style SSE stream so that relayed text is redacted.

Each streamed string field of each choice is its own channel with its own
holdback buffer, for example (0, ("content",)) or
(0, ("tool_calls", 1, "function", "arguments")). A channel is flushed when its
choice reports finish_reason, or at the end of the stream.
"""

from __future__ import annotations

import json
from typing import Any

from llm_gate.redaction import Redactor, TextStream

_DONE = "[DONE]"
# Delta fields that arrive whole and are not model prose.
_PASSTHROUGH_KEYS = frozenset({"id", "index", "name", "role", "type"})

Path = tuple[str | int, ...]


def _event(payload: str) -> bytes:
    return f"data: {payload}\n\n".encode()


def _nest(path: Path, text: str) -> dict[str, Any]:
    """Build the delta that carries text for one channel. Integers are list item indexes."""
    value: Any = text
    for position in range(len(path) - 1, -1, -1):
        key = path[position]
        value = [{"index": key, **value}] if isinstance(key, int) else {key: value}
    return value


def _merge(delta: dict[str, Any], path: Path, text: str) -> None:
    """Append text to the channel's field inside an existing delta, creating it if needed."""
    node: Any = delta
    for position, key in enumerate(path[:-1]):
        following = path[position + 1]
        if isinstance(key, int):
            match = next((item for item in node if item.get("index") == key), None)
            if match is None:
                match = {"index": key}
                node.append(match)
            node = match
        else:
            child = node.get(key)
            if child is None:
                child = node[key] = [] if isinstance(following, int) else {}
            node = child
    last = path[-1]
    node[last] = (node.get(last) or "") + text


class SSERedactor:
    def __init__(self, redactor: Redactor) -> None:
        self._redactor = redactor
        self._buffer = b""
        self._data: list[str] = []
        self._channels: dict[tuple[int, Path], TextStream] = {}
        self._envelope: dict[str, Any] = {}

    def feed(self, chunk: bytes) -> bytes:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        return b"".join(self._line(line) for line in lines)

    def close(self) -> bytes:
        """The upstream ended normally: emit whatever is still held back."""
        out = self._line(self._buffer) if self._buffer else b""
        self._buffer = b""
        return out + self._dispatch() + self._flush_all()

    def _line(self, raw: bytes) -> bytes:
        line = raw.decode("utf-8", errors="replace").rstrip("\r")
        if not line:
            return self._dispatch()
        if line.startswith("data:"):
            self._data.append(line[5:].removeprefix(" "))
            return b""
        # Comments, other SSE fields, or a body that is not SSE at all.
        return (self._redactor.text(line) + "\n").encode()

    def _dispatch(self) -> bytes:
        if not self._data:
            return b""
        payload = "\n".join(self._data)
        self._data = []
        if payload.strip() == _DONE:
            return self._flush_all() + _event(_DONE)
        try:
            obj = json.loads(payload)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            return _event(self._redactor.text(payload).replace("\n", "\ndata: "))
        return _event(json.dumps(self._rewrite(obj), separators=(",", ":")))

    def _rewrite(self, obj: dict[str, Any]) -> dict[str, Any]:
        choices = obj.get("choices")
        rest = self._redactor.json({k: v for k, v in obj.items() if k != "choices"})
        self._envelope = {k: rest[k] for k in ("id", "object", "created", "model") if k in rest}
        if not isinstance(choices, list):
            return rest
        rest["choices"] = [self._rewrite_choice(choice) for choice in choices]
        return rest

    def _rewrite_choice(self, choice: Any) -> Any:
        if not isinstance(choice, dict):
            return self._redactor.json(choice)
        index = choice.get("index", 0)
        out = self._redactor.json({k: v for k, v in choice.items() if k != "delta"})
        delta = choice.get("delta")
        if isinstance(delta, dict):
            out["delta"] = self._walk(delta, index, ())
        if choice.get("finish_reason") is not None:
            for channel in [key for key in self._channels if key[0] == index]:
                text = self._channels.pop(channel).flush()
                if text:
                    _merge(out.setdefault("delta", {}), channel[1], text)
        return out

    def _walk(self, value: Any, choice: int, path: Path) -> Any:
        if isinstance(value, str):
            stream = self._channels.get((choice, path))
            if stream is None:
                stream = self._channels[(choice, path)] = TextStream(self._redactor)
            return stream.feed(value)
        if isinstance(value, list):
            out = []
            for position, item in enumerate(value):
                if isinstance(item, dict):
                    number = item.get("index", position)
                    out.append(self._walk(item, choice, (*path, number)))
                else:
                    out.append(self._redactor.json(item))
            return out
        if isinstance(value, dict):
            return {
                key: item if key in _PASSTHROUGH_KEYS else self._walk(item, choice, (*path, key))
                for key, item in value.items()
            }
        return value

    def _flush_all(self) -> bytes:
        out = b""
        for (index, path), stream in self._channels.items():
            text = stream.flush()
            if text:
                choice = {"index": index, "delta": _nest(path, text), "finish_reason": None}
                body = {**self._envelope, "choices": [choice]}
                out += _event(json.dumps(body, separators=(",", ":")))
        self._channels = {}
        return out
