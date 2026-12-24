# Copyright 2026 STARGA, Inc.
"""What one search left out because it could not read it, said in the answer's ``degraded`` marker.

A corpus file that cannot be opened now (no right to read it, a damaged sealed
file) holds back its rows: the search cannot check them, so it serves none of
them. The answer then says how many files it could not read, at every door; a
local command also names them, a remote door never does. Inside :func:`scope`
the row checks of one search note each such file; a scope inside another one
shares it, and so do the worker threads of the search.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])
_R = TypeVar("_R")

__all__ = ["REASON", "files", "mark", "marked", "marker", "note", "scope", "scoped"]

#: The reason of the marker of an answer that left out the rows of files it could not read.
REASON = "source_unreadable"

_unread: ContextVar[set[str] | None] = ContextVar("mind_mem_left_out", default=None)


@contextmanager
def scope() -> Iterator[None]:
    """Note, for one search, the corpus files that it could not read; a scope inside another shares it."""
    if _unread.get() is not None:
        yield
        return
    token = _unread.set(set())
    try:
        yield
    finally:
        _unread.reset(token)


def note(source: str) -> None:
    """*source*, a corpus file named as the search names it, could not be read now."""
    unread = _unread.get()
    if unread is not None:
        unread.add(source.replace("\\", "/"))


def files() -> list[str]:
    """The corpus files this search could not read, sorted: for a local command only."""
    return sorted(_unread.get() or ())


def marker(existing: dict[str, Any] | None) -> dict[str, Any] | None:
    """*existing* (an answer's ``degraded`` marker), merged with the marker of the files this search could not read."""
    count = len(_unread.get() or ())
    if not count or REASON in str((existing or {}).get("reason", "")).split(","):
        return existing
    from .hybrid_recall import _merge_leg_markers

    noun, held = ("file", "it holds") if count == 1 else ("files", "they hold")
    message = f"{count} corpus {noun} cannot be read now, so the rows {held} are left out of this answer"
    return _merge_leg_markers(existing, {"leg": "source", "reason": REASON, "files": count, "message": message})


def mark(results: _R) -> _R:
    """*results*, marked when this search could not read a corpus file; an empty answer too, so it never reads as "nothing found"."""
    if not _unread.get():
        return results
    from .hybrid_recall import RecallResults

    marked = results if isinstance(results, RecallResults) else RecallResults(list(results))  # type: ignore[call-overload]
    marked.degraded = marker(marked.degraded)
    return cast(_R, marked)


def marked(fn: _F) -> _F:
    """Run each call of the search *fn* in one :func:`scope`, and mark its answer."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with scope():
            return mark(fn(*args, **kwargs))

    return cast(_F, wrapper)


def scoped(fn: _F) -> _F:
    """Run each call of the command *fn* in one :func:`scope`, so that it can name the files it could not read."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with scope():
            return fn(*args, **kwargs)

    return cast(_F, wrapper)
