# Copyright 2026 STARGA, Inc.
"""The credential filter of captured text. Pure: no I/O, no clock, no configuration.

:func:`mind_mem.capture.append_signals` runs it on every signal, so no reader of a log or a transcript has to remember it.
The readers also run it on a whole message, before they cut a line or an excerpt out of it: half of a key has no shape.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .secret_shapes import SECRET_SHAPES

__all__ = ["privacy_filter", "scrubbed"]

_MARK = "[REDACTED]"
#: The parts a writer marked as private, and every shape of a credential.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<private>[\s\S]*?(?:(?P<need></private>)|\Z)"),
    *SECRET_SHAPES.values(),
)


def _marked(found: re.Match[str]) -> str:
    """The mark, and the line ends of what it replaces: the numbers of the lines after it stay."""
    groups = found.groupdict()
    if groups.get("need", "") is None:
        return found.group(0)
    return groups.get("keep", "") + _MARK + "\n" * found.group(0).count("\n")


def privacy_filter(text: str) -> str:
    """Redact common credentials + ``<private>`` blocks before persistence."""
    for pattern in _SECRET_PATTERNS if text else ():
        text = pattern.sub(_marked, text)
    return text


def scrubbed(value: Any) -> Any:
    """*value* with :func:`privacy_filter` on each string in it. Containers are new; the caller's stay as they are."""
    if isinstance(value, str):
        return privacy_filter(value)
    if isinstance(value, Mapping):
        return {key: scrubbed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrubbed(item) for item in value)
    return value
