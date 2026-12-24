# Copyright 2026 STARGA, Inc.
"""The bytes of the corpus files that one indexed search read: one open of a file serves its stale check and its row check.

An indexed search first asks whether the index is current, which reads each
corpus file; then the row check of its leg reads the files that its hits name.
Inside :func:`scope` the first read keeps the bytes of each file, up to
:data:`BUDGET` bytes for the search, and the row check parses a plain Markdown
file from them: what the search serves is the text that its stale check saw.
A file past the budget, or a store that decrypts, is read again.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = ["BUDGET", "active", "keep", "scope", "text_of"]

#: The most bytes that one search keeps.
BUDGET = 32 << 20

_kept: ContextVar[dict[str, bytes] | None] = ContextVar("mind_mem_query_reads", default=None)


@contextmanager
def scope() -> Iterator[None]:
    """Keep, for one search, the bytes of each file that it reads; a scope inside another shares it."""
    if _kept.get() is not None:
        yield
        return
    token = _kept.set({})
    try:
        yield
    finally:
        _kept.reset(token)


def active() -> bool:
    """Whether a search keeps the bytes it reads."""
    return _kept.get() is not None


def keep(path: str, data: bytes) -> None:
    """Keep *data* as the bytes of *path* for this search, while the budget holds."""
    kept = _kept.get()
    if kept is not None and sum(map(len, kept.values())) + len(data) <= BUDGET:
        kept[os.path.realpath(path)] = data


def text_of(path: str) -> str | None:
    """The text of *path* as the Markdown parser reads it, from the bytes this search kept; None when it kept none."""
    kept = _kept.get()
    data = kept.get(os.path.realpath(path)) if kept is not None else None
    if data is None:
        return None
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace").read()  # the newlines of a text read
