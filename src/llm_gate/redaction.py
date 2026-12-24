"""Pattern-based PII and secret redaction for text, JSON bodies and streamed text.

Matching is ASCII and regex based. Every match is replaced by [REDACTED:<entity>].

Streaming relies on one invariant: TextStream only releases text up to a point
that no pattern can match across, so redacting the released pieces gives the
same result as redacting the whole text at once. The only whitespace a match can
contain is a space or tab after a digit, after ")" or after "Bearer".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Any


class Entity(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    API_KEY = "api_key"
    BEARER_TOKEN = "bearer_token"
    CREDIT_CARD = "credit_card"


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.ASCII)


_BEARER = _compile(r"(?i)\b(bearer[ \t]+)[A-Za-z0-9._~+/-]{16,}={0,2}")
_API_KEY = _compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{16,}"  # OpenAI, Anthropic and OpenRouter style
    r"|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"  # Stripe
    r"|AKIA[0-9A-Z]{16}"  # AWS access key ID
    r"|gh[pousr]_[A-Za-z0-9]{36,}"  # GitHub
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|AIza[0-9A-Za-z_-]{35}"  # Google
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"  # Slack
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"  # JWT
    r")"
)
_EMAIL = _compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@"
    r"(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}(?![A-Za-z0-9])"
)
# A run of at least 13 digits, optionally split by single spaces or hyphens.
_DIGIT_RUN = _compile(r"(?<![\w-])\d(?:[ -]?\d){12,}(?![\w-])")
# Area numbers 9xx are included because ITINs use them.
_SSN = _compile(r"(?<![\w-])(?!000|666)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
_PHONE = _compile(
    # North American numbers need separators, so plain integers are left alone.
    r"(?<![\w+])(?:\+?1[-. ]?)?(?:\(\d{3}\)[ ]?|\d{3}[-. ])\d{3}[-. ]\d{4}(?!\w)"
    # Other numbers need a leading "+".
    r"|(?<![\w+])\+\d{1,3}(?:[-. ]?\d){7,12}(?!\d)"
)


def _placeholder(entity: Entity) -> str:
    return f"[REDACTED:{entity.value}]"


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _redact_cards(match: re.Match[str]) -> str:
    """Redact every Luhn-valid span of 13-19 digits made of whole digit groups.

    A card is often followed by other digits (an expiry, a CVC), so checking
    only the whole run would miss it.
    """
    parts = re.split(r"([ -])", match.group(0))
    groups, separators = parts[::2], parts[1::2]
    out: list[str] = []
    start = 0
    while start < len(groups):
        end = None
        digits = ""
        for index in range(start, len(groups)):
            digits += groups[index]
            if len(digits) > 19:
                break
            if len(digits) >= 13 and _luhn_valid(digits):
                end = index
        if end is None:
            out.append(groups[start])
            end = start
        else:
            out.append(_placeholder(Entity.CREDIT_CARD))
        if end < len(separators):
            out.append(separators[end])
        start = end + 1
    return "".join(out)


# Data URLs and audio payloads are binary attachments and are not inspected.
def _is_attachment(parent: str | None, key: str, value: str) -> bool:
    if parent == "input_audio" and key == "data":
        return True
    return key in ("url", "file_data") and value.startswith("data:")


# Protocol identifiers that never carry model or user text.
_IDENTIFIER_KEYS = frozenset({"id", "model", "object", "role", "type", "system_fingerprint"})


class Redactor:
    def __init__(self, entities: Iterable[Entity]) -> None:
        self._entities = frozenset(entities)

    def __bool__(self) -> bool:
        return bool(self._entities)

    def text(self, value: str) -> str:
        # Order matters: a bearer token may also look like an API key.
        enabled = self._entities
        if Entity.BEARER_TOKEN in enabled:
            value = _BEARER.sub(lambda m: m.group(1) + _placeholder(Entity.BEARER_TOKEN), value)
        if Entity.API_KEY in enabled:
            value = _API_KEY.sub(_placeholder(Entity.API_KEY), value)
        if Entity.EMAIL in enabled:
            value = _EMAIL.sub(_placeholder(Entity.EMAIL), value)
        if Entity.CREDIT_CARD in enabled:
            value = _DIGIT_RUN.sub(_redact_cards, value)
        if Entity.SSN in enabled:
            value = _SSN.sub(_placeholder(Entity.SSN), value)
        if Entity.PHONE in enabled:
            value = _PHONE.sub(_placeholder(Entity.PHONE), value)
        return value

    def json(self, value: Any, *, parent: str | None = None) -> Any:
        """Copy a decoded JSON value with every string value redacted.

        Object keys, numbers and protocol identifiers are left as they are.
        logprobs are dropped because their tokens spell out the original text.
        """
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(item, parent=parent) for item in value]
        if not isinstance(value, dict):
            return value
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "logprobs":
                out[key] = None
            elif isinstance(item, str) and (
                key in _IDENTIFIER_KEYS or _is_attachment(parent, key, item)
            ):
                out[key] = item
            else:
                out[key] = self.json(item, parent=key)
        return out


# Characters that no pattern can contain, so text may always be split after them.
_ALWAYS_SAFE = frozenset('\n\r,;:!?"\'{}[]<>|\\`*#^&$')
MAX_PENDING_CHARS = 16_384
UNSCANNABLE = "[REDACTED:unscannable]"


def _skip_spaces_back(text: str, end: int) -> int:
    """Index just past the last character before end that is not a space or tab."""
    while end and text[end - 1] in " \t":
        end -= 1
    return end


def _can_split_after(text: str, index: int) -> bool:
    """True when no match can contain both text[index] and the character after it."""
    char = text[index]
    if char in _ALWAYS_SAFE or not char.isascii():
        return True
    if char not in " \t":
        return False
    end = _skip_spaces_back(text, index)
    if not end or text[end - 1] in "0123456789)":
        return False
    return text[max(0, end - 6) : end].lower() != "bearer"


def _safe_split(text: str) -> int:
    """Length of the longest prefix that is safe to release."""
    index = len(text) - 1
    while index >= 0:
        if _can_split_after(text, index):
            return index + 1
        # Every space in an unsafe run is unsafe, so skip the run in one step.
        index = (_skip_spaces_back(text, index) if text[index] in " \t" else index) - 1
    return 0


class TextStream:
    """Redacts one stream of text that arrives in arbitrary pieces.

    If more than MAX_PENDING_CHARS arrive with no safe split point, the run is
    replaced by one marker and discarded until a split point appears.
    """

    def __init__(self, redactor: Redactor) -> None:
        self._redactor = redactor
        self._pending = ""
        self._discarding = False

    def feed(self, text: str) -> str:
        self._pending += text
        if self._discarding:
            indexes = range(len(self._pending))
            end = next((i + 1 for i in indexes if _can_split_after(self._pending, i)), 0)
            if not end:
                # Keep enough to recognise "Bearer " at the next split point.
                self._pending = self._pending[-6:]
                return ""
            self._pending = self._pending[end:]
            self._discarding = False
        cut = _safe_split(self._pending)
        if cut:
            released, self._pending = self._pending[:cut], self._pending[cut:]
            return self._redactor.text(released)
        if len(self._pending) > MAX_PENDING_CHARS:
            self._pending = ""
            self._discarding = True
            return UNSCANNABLE
        return ""

    def flush(self) -> str:
        released, self._pending = self._pending, ""
        if self._discarding:
            self._discarding = False
            return ""
        return self._redactor.text(released)
