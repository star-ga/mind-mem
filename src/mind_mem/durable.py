# Copyright 2026 STARGA, Inc.
"""Names that are on the disk: the flush of a folder after a file in it was replaced, moved or made.

A rename is on the disk only when its folder is. A power loss before that brings the old name back, or an empty file when
the bytes of the new one were not flushed before the rename.
"""

from __future__ import annotations

import errno
import os

from .file_share import replace_file

__all__ = ["flush_folder", "make_folders", "replace_flushed"]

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


def make_folders(path: str, mode: int = 0o777) -> None:
    """``os.makedirs(path, mode, exist_ok=True)``, and the name of each folder that it makes is flushed."""
    made, above = [], os.path.abspath(path)
    while not os.path.isdir(above):
        made.append(above)
        above = os.path.dirname(above)
    os.makedirs(path, mode=mode, exist_ok=True)
    for folder in made:
        flush_folder(os.path.dirname(folder))


def replace_flushed(src: str, dst: str) -> None:
    """:func:`~mind_mem.file_share.replace_file`, then the flush of both folders, the one of *dst* first.

    The bytes of *src* are flushed by who wrote them.
    """
    replace_file(src, dst)
    there, here = os.path.dirname(os.path.abspath(dst)), os.path.dirname(os.path.abspath(src))
    flush_folder(there)
    if here != there:
        flush_folder(here)
