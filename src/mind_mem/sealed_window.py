# Copyright 2026 STARGA, Inc.
"""The writes of a window that holds a sealed file in plain text.

The store writes Markdown, so a sealed file is opened for a write and sealed again after it. In between, and after a stop in
it, a plain text stands in the place of a sealed file. The list takes only the text that the window itself puts there: each
write tells it the text before the file is replaced.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from .file_share import open_bytes

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .sealed_list import SealedList

__all__ = ["note_write", "writes_to"]

_OPEN: ContextVar[Mapping[str, "SealedList"] | None] = ContextVar("mind_mem_sealed_window", default=None)


@contextmanager
def writes_to(files_of: SealedList, paths: Iterable[str]) -> Iterator[None]:
    """For the body: each write of one of *paths* by the store is told to the list *files_of*."""
    token = _OPEN.set({**(_OPEN.get() or {}), **{os.path.realpath(path): files_of for path in paths}})
    try:
        yield
    finally:
        _OPEN.reset(token)


def note_write(path: str, fresh: str) -> None:
    """The file *fresh* takes the place of *path* next. Outside of a window it does nothing."""
    held = _OPEN.get()
    if held is None or (files_of := held.get(os.path.realpath(path))) is None:
        return
    with open_bytes(fresh) as handle:
        files_of.coming(path, handle.read())
