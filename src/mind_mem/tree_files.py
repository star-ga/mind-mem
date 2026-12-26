# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""The files of a folder that somebody else may have filled: a cloned vault, an unpacked note tree, a bundle.

:func:`walk` lists them and :func:`read_inside` reads one. Both keep to the folder: a link whose real place is outside
of the root, a pipe, a device and a file over the size limit are not read. Each one is a :class:`Skipped` with its path
and a reason, so a caller can say what it left out.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Collection, Iterator
from typing import NamedTuple

from .file_share import open_bytes

__all__ = [
    "LINK_LEAVES_ROOT",
    "NOT_A_REGULAR_FILE",
    "OVERSIZE",
    "UNREADABLE",
    "EntryRefused",
    "Skipped",
    "is_inside",
    "named",
    "read_inside",
    "relative",
    "walk",
]

LINK_LEAVES_ROOT = "link_leaves_root"
NOT_A_REGULAR_FILE = "not_a_regular_file"
OVERSIZE = "oversize"
UNREADABLE = "unreadable"

#: A link that takes the place of the file after the check is not followed, and a pipe does not hold the open.
_READ_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)


class Skipped(NamedTuple):
    """An entry that was left out: its path under the root with ``/`` between the parts, and why."""

    path: str
    reason: str


class EntryRefused(Exception):
    """:func:`read_inside` does not read this entry; :attr:`reason` is one of the reasons of this module."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def named(skipped: list[Skipped], most: int = 5) -> str:
    """The first entries of *skipped* for a message, and how many more there are."""
    shown = ", ".join(f"{entry.path} ({entry.reason})" for entry in skipped[:most])
    return shown + (f" and {len(skipped) - most} more" if len(skipped) > most else "")


def relative(root: str, path: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def is_inside(root: str, path: str) -> bool:
    """True when the real place of *path* is *root* or under it."""
    top, real = os.path.normcase(os.path.realpath(root)), os.path.normcase(os.path.realpath(path))
    try:
        return os.path.commonpath([top, real]) == top
    except ValueError:  # another drive
        return False


def walk(
    root: str,
    suffixes: str | tuple[str, ...],
    skipped: list[Skipped],
    *,
    start: str | None = None,
    excluded: Collection[str] = (),
    hidden: bool = True,
) -> Iterator[str]:
    """The full path of each file under *start* (default *root*) with one of *suffixes*, in a stable order.

    A folder link is not entered; one that leaves *root* is added to *skipped*. *excluded* names folders that are left
    out without a word, and ``hidden=False`` does the same for each folder that starts with a dot.
    """
    for folder, subfolders, names in os.walk(start or root):
        if not is_inside(root, folder):  # a junction, which older interpreters enter
            skipped.append(Skipped(relative(root, folder), LINK_LEAVES_ROOT))
            subfolders.clear()
            continue
        subfolders[:] = sorted(name for name in subfolders if name not in excluded and (hidden or not name.startswith(".")))
        for name in subfolders:
            path = os.path.join(folder, name)
            if os.path.islink(path) and not is_inside(root, path):
                skipped.append(Skipped(relative(root, path), LINK_LEAVES_ROOT))
        yield from (os.path.join(folder, name) for name in sorted(names) if name.endswith(suffixes))


def read_inside(root: str, path: str, limit: int) -> tuple[bytes, os.stat_result]:
    """The bytes of the regular file *path* whose real place is under *root*, and the state of the file that was read.

    Raises:
        EntryRefused: the file is outside of *root*, no regular file, or longer than *limit* bytes.
        OSError: it cannot be opened or read.
    """
    if not is_inside(root, path):
        raise EntryRefused(LINK_LEAVES_ROOT)
    real = os.path.realpath(path)
    if not stat.S_ISREG(os.lstat(real).st_mode):  # asked before the open: opening some devices has an effect
        raise EntryRefused(NOT_A_REGULAR_FILE)
    with open_bytes(real, flags=_READ_FLAGS) as handle:
        state = os.fstat(handle.fileno())
        if not stat.S_ISREG(state.st_mode):
            raise EntryRefused(NOT_A_REGULAR_FILE)
        data = b"" if state.st_size > limit else handle.read(limit + 1)
    if state.st_size > limit or len(data) > limit:
        raise EntryRefused(OVERSIZE)
    return data, state
