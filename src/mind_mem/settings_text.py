# Copyright 2026 STARGA, Inc.
"""The text of ``mind-mem.json``, read one time for one call of a tool.

One call asks for its settings at many places, and each of them opened the
file. Inside :func:`one_call` the first read keeps the text, and the later ones
get the same: the whole call then runs under one state of the settings. Each
reader parses the text for itself, so no reader can change what another one
sees. Outside of a call, and in a thread that the call starts, a read opens the
file as before. Nothing is kept after the call.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .file_share import read_text

__all__ = ["in_a_call", "one_call", "once_in_a_call", "settings_text"]

_ENDED = "the call has ended"
_kept: ContextVar[dict[str, Any] | None] = ContextVar("settings_of_the_call", default=None)


@contextmanager
def one_call() -> Iterator[None]:
    """Keep each settings text that is read in this block; a block inside another shares its texts."""
    if _kept.get() is not None:
        yield
        return
    token = _kept.set({})
    try:
        yield
    finally:
        kept = _kept.get()
        _kept.reset(token)
        if kept is not None:  # a thread that took this context along and outlives the call reads the files again
            kept.clear()
            kept[_ENDED] = True


def in_a_call() -> bool:
    kept = _kept.get()
    return kept is not None and _ENDED not in kept


def once_in_a_call(name: str, ask: Callable[[], Any]) -> Any:
    """The answer of *ask*, kept under *name* until the call ends; outside of a call it is asked each time."""
    kept = _kept.get()
    if kept is None or _ENDED in kept:
        return ask()
    if name not in kept:
        kept[name] = ask()
    return kept[name]


def settings_text(path: str | os.PathLike[str]) -> str:
    """The text of the settings file *path*, without a byte order mark. Raises as ``read_text`` does, and keeps no failed read."""
    return str(once_in_a_call(os.path.abspath(path), lambda: read_text(path).removeprefix("\ufeff")))
