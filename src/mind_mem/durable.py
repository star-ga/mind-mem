# Copyright 2026 STARGA, Inc.
"""Names that are on the disk: the flush of a folder after a file in it was replaced, moved or made.

A rename is on the disk only when its folder is. A power loss before that brings the old name back, or an empty file when
the bytes of the new one were not flushed before the rename.
"""

from __future__ import annotations

import errno
import os

__all__ = ["flush_file", "flush_folder", "flush_move", "make_folders"]

#: What a file system answers that has no flush for a folder. Each other error is a failure of the disk.
_NO_FLUSH = {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EBADF, errno.ENOSYS}


def flush_folder(folder: str, *, strict: bool = False) -> None:
    """Flush the names in *folder*. Without *strict* it is an improvement on the rename and never a reason to fail.

    With *strict* the next step is wrong when these names are not on the disk, so a failure is raised. Windows has no such
    call, and neither have some network file systems: there it does nothing.
    """
    if os.name == "nt":
        return
    try:
        handle = os.open(folder or ".", os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
    except OSError as exc:
        if strict and exc.errno not in _NO_FLUSH:
            raise


def flush_file(path: str) -> None:
    """Flush the bytes of the file *path*, which another call wrote."""
    handle = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def make_folders(path: str, mode: int = 0o777) -> None:
    """``os.makedirs(path, mode, exist_ok=True)``, and the name of each folder that it makes is flushed."""
    made, above = [], os.path.abspath(path)
    while not os.path.isdir(above):
        made.append(above)
        above = os.path.dirname(above)
    os.makedirs(path, mode=mode, exist_ok=True)
    for folder in made:
        flush_folder(os.path.dirname(folder))


def flush_move(src: str, dst: str) -> None:
    """After *src* took the place of *dst*: flush both folders, the one of *dst* first. Who wrote the bytes flushed them."""
    there, here = os.path.dirname(os.path.abspath(dst)), os.path.dirname(os.path.abspath(src))
    flush_folder(there)
    if here != there:
        flush_folder(here)
