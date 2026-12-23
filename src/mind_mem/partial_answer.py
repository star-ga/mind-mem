# Copyright 2026 STARGA, Inc.
"""A partial answer says what it left out, in the sentence of its own ``degraded`` marker.

A marker that holds back some rows (rows of a store that cannot be read now, rows whose block changed after the vector
build) carries a ``message``. Each door shows that sentence: the warning of MCP and REST, and stderr of ``mm recall``,
so that a partial answer never reads as a whole one, nor a leg that ran as one that "was not used".
"""

from __future__ import annotations

__all__ = ["note", "sentence"]


def sentence(marker: object) -> str | None:
    """The ``message`` of *marker* as one sentence (a capital first, a full stop last), or None when it has none."""
    message = marker.get("message") if isinstance(marker, dict) else None
    if not isinstance(message, str) or not message.strip():
        return None
    text = message.strip()
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def note(results: object) -> str | None:
    """:func:`sentence` of the marker that *results* carry, or None."""
    return sentence(getattr(results, "degraded", None))
