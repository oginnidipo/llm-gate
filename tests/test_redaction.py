import pytest

from llm_gate.redaction import MAX_PENDING_CHARS, UNSCANNABLE, Entity, Redactor, TextStream

ALL = Redactor(Entity)

# Assembled at runtime so that secret scanners do not flag the test file.
OPENAI_KEY = "sk-" + "proj-" + "a1B2c3D4" * 4
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "ghp_" + "a1B2c3D4e5F6" * 3
JWT = ".".join(["eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0NTYifQ", "c2lnbmF0dXJlLXZhbHVl"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail jane.doe+x@mail.example.co.uk.", "mail [REDACTED:email]."),
        ("call (416) 555-0134 today", "call [REDACTED:phone] today"),
        ("call 416-555-0134", "call [REDACTED:phone]"),
        ("call +1 416 555 0134", "call [REDACTED:phone]"),
        ("call +44 20 7946 0958 now", "call [REDACTED:phone] now"),
        ("ssn 123-45-6789,", "ssn [REDACTED:ssn],"),
        (f"key {OPENAI_KEY} end", "key [REDACTED:api_key] end"),
        (f"key={AWS_KEY}", "key=[REDACTED:api_key]"),
        (GITHUB_TOKEN, "[REDACTED:api_key]"),
        (f"cookie {JWT}", "cookie [REDACTED:api_key]"),
        ("Bearer abc123.def456-ghi789", "Bearer [REDACTED:bearer_token]"),
        ("card 4111 1111 1111 1111.", "card [REDACTED:credit_card]."),
        ("card 4111-1111-1111-1111 12 26", "card [REDACTED:credit_card] 12 26"),
        ("amex 378282246310005", "amex [REDACTED:credit_card]"),
    ],
)
def test_redacts(text: str, expected: str) -> None:
    assert ALL.text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "order 1234567890 shipped",
        "not luhn valid: 4111 1111 1111 1112",
        "ssn 000-12-3456 and 123-00-4567",
        "version 1.2.3 on 2026-12-23 at 10.0.0.1",
        "the bearer of bad news",
        "task sk-short",
        "user@localhost",
    ],
)
def test_leaves_lookalikes_alone(text: str) -> None:
    assert ALL.text(text) == text


def test_only_enabled_entities_are_redacted() -> None:
    text = "a@example.com 123-45-6789"
    assert Redactor([Entity.SSN]).text(text) == "a@example.com [REDACTED:ssn]"
    assert not Redactor([])


def test_json_redacts_values_but_not_identifiers_or_attachments() -> None:
    body = {
        "model": "gpt-4o",
        "user": "a@example.com",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "ssn 123-45-6789"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "image_url", "image_url": {"url": "https://x.test/?e=a@example.com"}},
                ],
            }
        ],
        "logprobs": {"content": [{"token": "a@example.com"}]},
        "max_tokens": 5,
    }
    out = ALL.json(body)
    content = out["messages"][0]["content"]
    assert out["user"] == "[REDACTED:email]"
    assert content[0]["text"] == "ssn [REDACTED:ssn]"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert content[2]["image_url"]["url"] == "https://x.test/?e=[REDACTED:email]"
    assert (out["model"], out["max_tokens"], out["logprobs"]) == ("gpt-4o", 5, None)
    assert body["user"] == "a@example.com", "input is not mutated"


SAMPLE = (
    "Hi, I'm jane@example.com.\nCall (416) 555-0134 or +1 416 555 0134; SSN 123-45-6789. "
    f"Card 4111 1111 1111 1111 exp 12/26. Authorization: Bearer   abcdefgh12345678ijkl "
    f"key:{OPENAI_KEY} {{\"k\":\"{AWS_KEY}\"}} 电话416-555-0134完"
)


def _stream(pieces: list[str]) -> str:
    stream = TextStream(ALL)
    return "".join([stream.feed(piece) for piece in pieces] + [stream.flush()])


def test_streamed_redaction_equals_whole_text_redaction_at_every_split() -> None:
    expected = ALL.text(SAMPLE)
    assert "jane@" not in expected and "555" not in expected and "4111" not in expected
    for cut in range(len(SAMPLE) + 1):
        assert _stream([SAMPLE[:cut], SAMPLE[cut:]]) == expected, cut
    for size in (1, 2, 3, 7, 13):
        pieces = [SAMPLE[i : i + size] for i in range(0, len(SAMPLE), size)]
        assert _stream(pieces) == expected, size


def test_stream_releases_text_before_the_end() -> None:
    stream = TextStream(ALL)
    assert stream.feed("hello there jane@exam") == "hello there "
    assert stream.feed("ple.com and ") == "[REDACTED:email] and "


def test_stream_withholds_a_run_too_long_to_scan() -> None:
    stream = TextStream(ALL)
    assert stream.feed("x" * (MAX_PENDING_CHARS + 1)) == UNSCANNABLE
    assert stream.feed("y" * 100) == ""
    assert stream.feed("tail done\n") == "done\n"
    assert stream.flush() == ""
