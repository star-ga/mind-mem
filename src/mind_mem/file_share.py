# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Replace and read a file that other processes read and replace at the same time.

The corpus and its state files are written through a temp file and
``os.replace``, and most readers take no lock. On POSIX that is enough. On
Windows a replace is refused (``ERROR_ACCESS_DENIED``) while any handle is
open on the target, and an ``open`` is refused while the replace holds the
file, because no handle CPython opens shares deletes. Each refusal ends with
the other side's read or replace, so both doors try again until it ends or
their bound passes; then the refusal is raised as it came. A caller
that turns ``OSError`` into an answer ("absent", "not sealed", a default)
therefore gives that answer for a real refusal only.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Callable
from typing import BinaryIO, TextIO, TypeVar

_T = TypeVar("_T")

#: Whether this platform refuses a replace or an open for a handle somebody else holds.
MAY_BE_REFUSED: bool = sys.platform == "win32"

#: The longest wait of a replace. It runs inside a file lock, so it stays under the lock's own timeout (10 s).
REPLACE_WAIT_SECONDS = 5.0

#: The longest wait of an open. A replace holds the file for less than a millisecond; a file nobody may read fails soon.
OPEN_WAIT_SECONDS = 1.0

_POLL_SECONDS = 0.001


def _until_free(action: Callable[[], _T], wait: float) -> _T:
    if not MAY_BE_REFUSED:
        return action()
    deadline = time.monotonic() + wait
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(_POLL_SECONDS)


def replace_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """``os.replace(src, dst)``, waiting for the readers of *dst* where they can refuse it."""
    _until_free(lambda: os.replace(src, dst), REPLACE_WAIT_SECONDS)


def open_text(path: str | os.PathLike[str], *, errors: str = "strict") -> TextIO:
    """``open(path, encoding="utf-8")`` for reading, waiting for a replace of *path* where it can refuse the open."""
    return _until_free(lambda: open(path, encoding="utf-8", errors=errors), OPEN_WAIT_SECONDS)


def read_text(path: str | os.PathLike[str], *, errors: str = "strict") -> str:
    """The whole text of *path*, through :func:`open_text`."""
    with open_text(path, errors=errors) as handle:
        return handle.read()


#: The paths whose refused read is in the log and that nobody has read since.
_refused_reads: set[str] = set()


def read_watched(path: str) -> str:
    """:func:`read_text` for a file that is asked again on every call: a refusal that stays is one log line, not one per call.

    The refusal is raised each time. A read that works ends it, so the next refusal is a new line.
    """
    try:
        text = read_text(path)
    except OSError as exc:
        if path not in _refused_reads:
            from .observability import get_logger  # only here: the readers of this module are below the logger

            _refused_reads.add(path)
            get_logger("file_share").warning("read_refused", path=path, error=f"{type(exc).__name__}: {exc}")
        raise
    _refused_reads.discard(path)
    return text


def open_bytes(path: str | os.PathLike[str]) -> BinaryIO:
    """``open(path, "rb")``, waiting for a replace of *path* where it can refuse the open."""
    return _until_free(lambda: open(path, "rb"), OPEN_WAIT_SECONDS)


def append_whole(path: str | os.PathLike[str], data: bytes) -> None:
    """Append *data* to *path* and sync it, whole or not at all: a write that fails takes its first part away again.

    The caller holds the lock of the file. A full disk left half a line at the end, and nothing could be added after it.
    """
    with open(path, "ab", buffering=0) as handle:
        start = os.fstat(handle.fileno()).st_size
        try:
            rest = memoryview(data)
            while rest:
                rest = rest[handle.write(rest) :]
            os.fsync(handle.fileno())
        except BaseException:
            with contextlib.suppress(OSError):  # a file that only grows by the rule of the system keeps the part
                handle.truncate(start)
            raise


def open_append(path: str | os.PathLike[str]) -> BinaryIO:
    """``open(path, "ab")``, waiting for a replace of *path* where it can refuse the open."""
    return _until_free(lambda: open(path, "ab"), OPEN_WAIT_SECONDS)
