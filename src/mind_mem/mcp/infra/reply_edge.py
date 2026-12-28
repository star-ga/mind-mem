# Copyright 2026 STARGA, Inc.
"""Keep server paths out of the diagnostic values of a returned reply, and leave every other byte as it is.

A tool returns its errors, warnings and logs as text, so one handler that
prints a path shows it to the caller. :mod:`raised_errors` runs this module at
the edge of the server for every tool and resource. Only a DIAGNOSTIC value is
rewritten: each top-level key of :data:`DIAGNOSTIC_KEYS`, with every string
below it. Recall results, block text and exports are data: a stored memory can
name a path of its owner, and it passes byte for byte. The reply is not parsed
unless a root is in its raw text, and a rewritten reply is spliced, never
serialized again.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .server_roots import ServerRoots

__all__ = ["DIAGNOSTIC_KEYS", "hide_in_data", "hide_in_text", "public_reply"]

#: ``messages`` are the findings of the verify tools, ``json`` is the parsed ``stdout`` of the arch tools.
DIAGNOSTIC_KEYS = frozenset(
    {
        "cause",
        "detail",
        "details",
        "error",
        "errors",
        "hint",
        "json",
        "ledger_error",
        "log",
        "message",
        "messages",
        "problems",
        "reason",
        "stderr",
        "stdout",
        "warning",
        "warnings",
    }
)

_DECODER = json.JSONDecoder()
_SPACE = re.compile(r"[ \t\r\n]*")
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)
#: A plain-text reply that is an error: it starts with a failure word or with the name of an exception type.
_READS_AS_ERROR = re.compile(r"\s*(?:(?i:error|failed|failure|cannot|refused|traceback)\b|[\w.]*(?:Error|Exception)\b)")


def _skip(text: str, at: int) -> int:
    found = _SPACE.match(text, at)
    return found.end() if found else at


def _diagnostic_spans(text: str) -> list[tuple[int, int]]:
    """Where the value of each top-level diagnostic key starts and ends in the JSON object *text*.

    Raises ``ValueError`` when *text* is not one JSON object.
    """
    spans = []
    at = _skip(text, _skip(text, 0) + 1)
    while text[at : at + 1] != "}":
        key, at = _DECODER.raw_decode(text, at)
        at = _skip(text, at)
        if not isinstance(key, str) or text[at : at + 1] != ":":
            raise ValueError("not a JSON object")
        start = _skip(text, at + 1)
        _value, end = _DECODER.raw_decode(text, start)
        if key in DIAGNOSTIC_KEYS:
            spans.append((start, end))
        at = _skip(text, end)
        if text[at : at + 1] == ",":
            at = _skip(text, at + 1)
    return spans


def _hide_in_literals(raw: str, roots: ServerRoots) -> str:
    """The JSON *raw* with every string literal rewritten; a literal with no root keeps its bytes."""

    def literal(match: re.Match[str]) -> str:
        kept = match.group(0)
        value = json.loads(kept, strict=False)
        hidden = roots.hide(value)
        return kept if hidden == value else json.dumps(hidden, ensure_ascii=kept.isascii())

    return _STRING.sub(literal, raw)


def hide_in_text(text: str, roots: ServerRoots, *, failed: bool = False) -> str:
    """The reply *text* with no server root in a diagnostic value; *failed* marks a plain text as an error."""
    if not roots.seen_in(text):
        return text
    if text[_skip(text, 0) :][:1] != "{":
        return roots.hide(text) if failed or _READS_AS_ERROR.match(text) else text
    try:
        spans = _diagnostic_spans(text)
    except (ValueError, RecursionError):
        return roots.hide(text) if failed else text
    pieces, at = [], 0
    for start, end in spans:
        pieces += [text[at:start], _hide_in_literals(text[start:end], roots)]
        at = end
    return "".join((*pieces, text[at:]))


def public_reply(raw: str, arguments: Any = None) -> str:
    """The reply of a tool as a server that is not the MCP one hands it on: the same rule, for REST and gRPC."""
    from .workspace import _workspace

    return hide_in_text(raw, ServerRoots(_workspace(), arguments)) if isinstance(raw, str) else raw


def _hide_below(value: Any, roots: ServerRoots) -> Any:
    if isinstance(value, str):
        return roots.hide(value)
    if isinstance(value, dict):
        return {_hide_below(key, roots): _hide_below(item, roots) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_hide_below(item, roots) for item in value]
    return value


def hide_in_data(data: dict[str, Any], roots: ServerRoots) -> dict[str, Any]:
    """The structured reply *data* with no server root in a diagnostic value."""
    return {key: _hide_below(value, roots) if key in DIAGNOSTIC_KEYS else value for key, value in data.items()}
