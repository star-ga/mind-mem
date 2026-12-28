# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Replace and read a file that other processes read and replace at the same time.

A writer replaces a file through :func:`atomic_write`, or :func:`stage_file` and :func:`replace_file`. Each uses a
new temporary file with a random name, created for this write only: a name built from the target's name can be there
before the write, as a link to another file, and the write would go through it.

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
import secrets
import stat
import sys
import tempfile
import time
from collections.abc import Callable
from typing import BinaryIO, TextIO, TypeVar

from .shared_store import copy_access_list, follow_folder, has_access_list, set_mode, take_group

_T = TypeVar("_T")

#: Whether this platform refuses a replace or an open for a handle somebody else holds.
MAY_BE_REFUSED: bool = sys.platform == "win32"

#: The longest wait of a replace. It runs inside a file lock, so it stays under the lock's own timeout (10 s).
REPLACE_WAIT_SECONDS = 5.0

#: The longest wait of an open. A replace holds the file for less than a millisecond; a file nobody may read fails soon.
OPEN_WAIT_SECONDS = 1.0

_POLL_SECONDS = 0.001

#: The mode of a new state file: its owner reads and writes it, nobody else. A file that exists keeps its mode.
OWNER_ONLY = 0o600

#: The most bytes of the target's name that go into the name of its temporary file, so a long name stays a legal one.
_NAME_BYTES = 100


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


def create_beside(
    target: str | os.PathLike[str], *, new_mode: int | None = OWNER_ONLY, closes: bool = False, prefix: str | None = None
) -> tuple[int, str]:
    """A new empty file in the folder of *target*, created exclusively under a random name: ``(descriptor, path)``.

    It has the mode and the group of *target* where that is a regular file. For a new file it has *new_mode*, and with ``None``
    what a plain ``open`` would give, but without a right to write for others (the umask applies). With *closes* a *target* that
    others can open is closed to all but its owner; one that is open to its group only was shared on purpose. A link at *target*
    is not followed. The name starts with a dot and the target's name, or it is *prefix* for a file that another program has to
    know, and ends with ``.tmp``.
    """
    folder, name = os.path.split(os.fspath(target))
    folder = folder or "."
    prefix = prefix or f".{name.encode('utf-8', 'surrogateescape')[:_NAME_BYTES].decode('utf-8', 'ignore')}."
    try:
        there = os.lstat(target)
    except FileNotFoundError:
        there = None
    mode = stat.S_IMODE(there.st_mode) & 0o777 if there is not None and stat.S_ISREG(there.st_mode) else new_mode
    if closes and mode is not None and mode & stat.S_IRWXO:
        mode = OWNER_ONLY
    if mode is None:  # ``mkstemp`` always asks for 0600; only the kernel knows what the umask leaves of the mode
        path = os.path.join(folder, f"{prefix}{secrets.token_hex(8)}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        return os.open(path, flags, 0o644), path  # others can read it, and only its owner writes it
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=folder)
    if sys.platform != "win32":  # Windows has no owner and group bits, and a read-only temporary file could not be removed
        try:
            if there is not None and stat.S_ISREG(there.st_mode) and has_access_list(os.fspath(target)):
                mode = take_group(fd, mode, there.st_gid)  # the bits of the group are the limit of its access list here
                if mode & stat.S_IRWXO or not copy_access_list(os.fspath(target), fd):
                    set_mode(fd, mode & ~stat.S_IRWXG)
            elif there is not None and stat.S_ISREG(there.st_mode):
                set_mode(fd, take_group(fd, mode, there.st_gid))
            else:
                set_mode(fd, mode)
                follow_folder(path)
        except BaseException:
            os.close(fd)
            _discard(path)
            raise
    return fd, path


def _discard(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def stage_file(target: str | os.PathLike[str], data: str | bytes, *, new_mode: int | None = OWNER_ONLY, fsync: bool = False) -> str:
    """Write *data* to a new file beside *target* (:func:`create_beside`) and return its path.

    For a writer that stages before it replaces; it calls :func:`replace_file` itself and removes the file when it
    does not. A ``str`` is written as UTF-8 in text mode, ``bytes`` as they are. *fsync* flushes it to the disk.
    """
    fd, path = create_beside(target, new_mode=new_mode)
    try:
        with os.fdopen(fd, "w" if isinstance(data, str) else "wb", encoding="utf-8" if isinstance(data, str) else None) as handle:
            handle.write(data)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
    except BaseException:
        _discard(path)
        raise
    return path


def as_open_as(path: str, like: str) -> None:
    """Give the new entry *path* the group and the permission bits of *like*. Where that fails it stays for its owner only."""
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        wanted = os.stat(like)
        rights = wanted.st_mode & 0o777
        if has_access_list(os.fspath(like)):
            rights &= ~stat.S_IRWXG
        if os.stat(path).st_gid != wanted.st_gid:
            os.chown(path, -1, wanted.st_gid)
        os.chmod(path, rights)


def atomic_write(path: str | os.PathLike[str], data: str | bytes, *, new_mode: int | None = OWNER_ONLY, fsync: bool = False) -> None:
    """Replace *path* with a new file that holds *data*: a reader sees the old file or the new one, never a part.

    A link at *path* is replaced, not written through. Arguments as for :func:`stage_file`. On a failure *path* stays
    as it was, the temporary file is removed and the error is raised.
    """
    staged = stage_file(path, data, new_mode=new_mode, fsync=fsync)
    try:
        replace_file(staged, path)
    except BaseException:
        _discard(staged)
        raise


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


def open_bytes(path: str | os.PathLike[str], *, flags: int = 0) -> BinaryIO:
    """``open(path, "rb")`` with the extra ``os.open`` *flags*, waiting for a replace of *path* where it can refuse the open."""
    return _until_free(lambda: open(path, "rb", opener=lambda name, asked: os.open(name, asked | flags)), OPEN_WAIT_SECONDS)
