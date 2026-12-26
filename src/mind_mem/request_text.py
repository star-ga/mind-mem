# Copyright 2026 STARGA, Inc.
"""What every door checks on the text of a request: one query limit, UTF-8, and JSON that names plain numbers.

``json.loads`` accepts more than a handler expects: a lone surrogate that no
file and no hash can take, ``1e999`` as an infinite number, ``NaN``. It also
raises ``RecursionError`` on deep nesting and a plain ``ValueError`` on a very
long integer. :func:`load_json` answers all of these with ``ValueError``.
Standard library only.
"""

from __future__ import annotations

import json
import math
from typing import Any, NoReturn

#: Longest query of every door, in characters.
MAX_QUERY_CHARS = 8192


def is_utf8(text: str) -> bool:
    """False when *text* holds a lone surrogate, which UTF-8 cannot write."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def query_problem(value: Any, name: str = "query") -> str | None:
    """Why *value* is no query, with the limit in the text; ``None`` when it is one."""
    if not isinstance(value, str) or not value.strip():
        return f"{name} is required and must be a non-empty string"
    if len(value) > MAX_QUERY_CHARS:
        return f"{name} must be at most {MAX_QUERY_CHARS} characters, got {len(value)}"
    return None if is_utf8(value) else f"{name} must be UTF-8 text without lone surrogates"


def _no_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is no JSON number")


def _finite(text: str) -> float:
    if math.isinf(value := float(text)):
        raise ValueError("a number is out of range")
    return value


def load_json(raw: bytes) -> Any:
    """The document in *raw*; :class:`ValueError` for every body that is not one a handler can work with."""
    try:
        document = json.loads(raw.decode("utf-8"), parse_float=_finite, parse_constant=_no_constant)
        if b"\\u" in raw and not is_utf8(json.dumps(document, ensure_ascii=False)):  # only an escape can write a surrogate
            raise ValueError("the text is not UTF-8")
    except RecursionError:
        raise ValueError("the document is nested too deep") from None
    return document


__all__ = ["MAX_QUERY_CHARS", "is_utf8", "load_json", "query_problem"]
