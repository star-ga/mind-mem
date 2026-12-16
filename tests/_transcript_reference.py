# Copyright 2026 STARGA, Inc.
"""An independent reference reader of a transcript file.

It shares no code with ``mind_mem``: its own text-mode read
(``open(path, "r", encoding="utf-8")``), its own line parse and its own
SHA-256 of the first 65,536 bytes. A lone surrogate (a JSON escape such as
``\\ud800``) is not text UTF-8 can write: the reference gives it as those six
characters. The tests hold every reader of a transcript to it: the messages,
their count, the digest, and whether the read raises.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

#: The bytes the dedup digest covers, and the hex characters it keeps.
DIGEST_BYTES = 65536
DIGEST_HEX = 16


@dataclass(frozen=True)
class Expected:
    """What a correct read of one file gives: messages and digest, or the error it raises."""

    messages: tuple[dict, ...]
    digest: str
    error: type[BaseException] | None


def reference_digest(path: str) -> str:
    """SHA-256 of the first 65,536 bytes of *path*, as 16 hex characters."""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read(DIGEST_BYTES)).hexdigest()[:DIGEST_HEX]


def reference_read(path: str) -> Expected:
    """The messages and digest of *path*, or the decode error a text-mode read raises."""
    digest = reference_digest(path)
    found: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                message = _message(number, line)
                if message is not None:
                    found.append(message)
    except UnicodeDecodeError:
        return Expected((), digest, UnicodeDecodeError)
    return Expected(tuple(found), digest, None)


def _message(number: int, line: str) -> dict | None:
    """The message of one text line, or None for a blank, non-JSON, non-object or empty line."""
    stripped = line.strip()
    if stripped == "":
        return None
    try:
        record = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if type(record) is not dict:
        return None
    text = _text(record.get("content"))
    role = record.get("role")
    turn = record.get("message")
    if type(turn) is dict:
        if text == "":
            text = _text(turn)
        if not _named(role):
            role = turn.get("role")
    elif type(turn) is str and text == "":
        text = turn
    if text.strip() == "":
        return None
    if not _named(role):
        kind = record.get("type")
        role = kind if isinstance(kind, str) else None
    return {"line": number, "role": _escaped(role if role else "unknown"), "content": _escaped(text.strip())}


def _escaped(text: str) -> str:
    """*text* with each lone surrogate as its six-character escape, lower-case hex."""
    return re.sub("[\ud800-\udfff]", lambda found: "\\u%04x" % ord(found.group()), text)


def _named(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _text(value: Any) -> str:
    """The text a ``content`` value carries: a string, a list of text blocks, or a turn object."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        pieces = []
        for block in value:
            if isinstance(block, str):
                pieces.append(block + "\n")
            elif isinstance(block, dict) and block.get("type") == "text":
                pieces.append(str(block.get("text", "")) + "\n")
        return "".join(pieces)
    if isinstance(value, dict):
        return _text(value.get("content"))
    return ""
