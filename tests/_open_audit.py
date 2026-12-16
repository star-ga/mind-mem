# Copyright 2026 STARGA, Inc.
"""Count every open of chosen files, whatever function makes it.

One process audit hook sees the ``open`` event, which CPython raises for
``builtins.open``, ``io.open``, ``os.open``, ``io.FileIO``, ``pathlib`` and
``os.fdopen``: a monkeypatch of one function sees only that function. A file
is known by its absolute path, by its (device, inode) pair (a relative path,
a link or a file descriptor) and, for a path relative to a ``dir_fd``, by its
base name. The hook stays in the process (an audit hook cannot be removed),
but counts only inside a ``with OpenAudit(...)`` block.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

_ACTIVE: list[OpenAudit] = []
_INSTALLED: list[bool] = []


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or not _ACTIVE:
        return
    for audit in list(_ACTIVE):
        audit.see(args[0])


def _identity(file: Any) -> tuple[str | None, tuple[int, int] | None]:
    """(absolute path or None, (device, inode) or None) of an ``open`` event argument."""
    try:
        if isinstance(file, int):
            st = os.fstat(file)
            return None, (st.st_dev, st.st_ino)
        path = os.path.abspath(os.fsdecode(file))
    except (OSError, TypeError, ValueError):
        return None, None
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return path, None
    return path, (st.st_dev, st.st_ino)


class OpenAudit:
    """``opens[path]`` counts the opens of each path in *paths*; *on_open(path, count)* runs after each."""

    def __init__(self, paths: list[str], on_open: Callable[[str, int], None] | None = None) -> None:
        self.opens: dict[str, int] = {os.path.abspath(p): 0 for p in paths}
        self._ids = {_identity(p)[1]: p for p in self.opens}
        self._names = {os.path.basename(p): p for p in self.opens}
        self._on_open = on_open
        self._busy = False

    def see(self, file: Any) -> None:
        if self._busy:  # an open made by on_open itself is the test's own
            return
        path, ident = _identity(file)
        name = os.path.basename(path) if path is not None and not os.path.isabs(os.fsdecode(file)) else None
        hit = path if path in self.opens else self._ids.get(ident) if ident is not None else None
        hit = hit or (self._names.get(name) if name is not None else None)
        if hit is None:
            return
        self.opens[hit] += 1
        if self._on_open is not None:
            self._busy = True
            try:
                self._on_open(hit, self.opens[hit])
            finally:
                self._busy = False

    def __enter__(self) -> OpenAudit:
        if not _INSTALLED:
            sys.addaudithook(_hook)
            _INSTALLED.append(True)
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _ACTIVE.remove(self)
