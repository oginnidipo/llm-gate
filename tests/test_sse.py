import json
from typing import Any

from llm_gate.redaction import Entity, Redactor
from llm_gate.sse import SSERedactor


def _data(payload: Any) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _chunk(delta: dict[str, Any], finish: str | None = None, index: int = 0) -> bytes:
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return _data({"id": "c1", "object": "chat.completion.chunk", "choices": [choice]})


def _run(stream: bytes, size: int) -> list[dict[str, Any]]:
    rewriter = SSERedactor(Redactor(Entity))
    out = b"".join(rewriter.feed(stream[i : i + size]) for i in range(0, len(stream), size))
    out += rewriter.close()
    events = [line[6:] for line in out.decode().split("\n") if line.startswith("data: ")]
    return [json.loads(event) for event in events if event != "[DONE]"]


def _channel(events: list[dict[str, Any]], index: int, *path: Any) -> str:
    """Reassemble one streamed field the way a client would."""
    parts = []
    for event in events:
        for choice in event.get("choices", []):
            node: Any = choice.get("delta", {}) if choice["index"] == index else {}
            for key in path:
                if isinstance(key, int):
                    node = next((item for item in node or [] if item["index"] == key), None)
                else:
                    node = (node or {}).get(key)
            parts.append(node or "")
    return "".join(parts)


def test_interleaved_channels_are_redacted_across_chunk_boundaries() -> None:
    args = ("tool_calls", 1, "function", "arguments")

    def call(text: str) -> dict[str, Any]:
        return {"tool_calls": [{"index": 1, "function": {"arguments": text}}]}

    stream = b"".join(
        [
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"content": "write to ja"}),
            _chunk(call('{"ssn":"123-4')),
            _chunk({"content": "ssn 887-6"}, index=1),
            _chunk({"content": "ne@example.com"}),
            _chunk(call('5-6789"}')),
            _chunk({"content": "5-4321"}, index=1),
            _chunk({}, "stop"),
            _chunk({}, "stop", index=1),
            b"data: [DONE]\n\n",
        ]
    )
    for size in (1, 11, len(stream)):
        events = _run(stream, size)
        assert _channel(events, 0, "content") == "write to [REDACTED:email]"
        assert _channel(events, 0, *args) == '{"ssn":"[REDACTED:ssn]"}'
        assert _channel(events, 1, "content") == "ssn [REDACTED:ssn]"
        assert "jane" not in json.dumps(events)


def test_held_text_is_flushed_when_the_stream_ends_without_finish_reason() -> None:
    stream = _chunk({"content": "mail jane@example.com"})
    events = _run(stream, len(stream))
    assert _channel(events, 0, "content") == "mail [REDACTED:email]"


def test_non_sse_bodies_and_comments_are_redacted_not_passed_through() -> None:
    rewriter = SSERedactor(Redactor(Entity))
    body = b': keepalive a@example.com\r\n{"error":"b@example.com"}'
    out = rewriter.feed(body) + rewriter.close()
    assert out == b': keepalive [REDACTED:email]\n{"error":"[REDACTED:email]"}\n'
