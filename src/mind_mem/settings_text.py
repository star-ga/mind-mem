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
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .file_share import read_text

__all__ = ["one_call", "settings_text"]

_kept: ContextVar[dict[str, str] | None] = ContextVar("settings_of_the_call", default=None)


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
        _kept.reset(token)


def settings_text(path: str | os.PathLike[str]) -> str:
    """The text of the settings file *path*. Raises as ``read_text`` does, and keeps no failed read."""
    kept = _kept.get()
    if kept is None:
        return read_text(path)
    name = os.path.abspath(path)
    if name not in kept:
        kept[name] = read_text(path)
    return kept[name]
