# Copyright 2026 STARGA, Inc.
"""Control-byte stripping for caller-supplied header values (moved out of ``audit_context``)."""

from __future__ import annotations

import re
from typing import Optional

#: Length cap of actor and purpose: short prose, bounded before anything logs, echoes or persists it.
MAX_FIELD_LEN = 256

_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_header_value(raw: Optional[str], *, default: str = "", max_len: int = MAX_FIELD_LEN) -> str:
    """Return *raw* with CR/LF/NUL/control bytes stripped, length-bounded.

    These values are echoed into response headers, into structured logs,
    and (for the actor) into a governed block's provenance field, so a
    caller who can smuggle a newline through gets header splitting and
    log forging for free.

    Leads with explicit ``.replace`` calls before the regex so the stock
    CodeQL ``py/log-injection`` and ``py/header-injection`` queries
    recognise this function as a sanitiser node.
    """
    if not raw:
        return default
    cleaned = raw.replace("\r", "").replace("\n", "")
    cleaned = _CTRL.sub("", cleaned)
    cleaned = cleaned[:max_len]
    # An input made *entirely* of control characters sanitises to the
    # empty string. That is an absent value, not a present empty one, so
    # it takes the default like any other absence.
    return cleaned or default
