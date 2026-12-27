# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""A store that its owner shares with a group: a new entry gets the rights that the owner gave to the group.

New entries of a store are for their owner only. An owner who shares a store gives the group rights on its entries and
others none (``chmod -R g+rwX,o=``). The mode of ``mind-mem.json`` says that a store is shared: the folder of the workspace
is the user's own, and its mode says nothing. A new entry then follows the folder that it is in. Where a right cannot be
given, the entry stays for its owner only.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
from collections.abc import Iterator

from .corpus_registry import CORPUS_DIRS

__all__ = ["CONFIG_FILE", "copy_access_list", "follow_folder", "has_access_list", "set_mode", "take_group", "workspace_above"]

CONFIG_FILE = "mind-mem.json"
_ACCESS_LIST = "system.posix_acl_access"
#: What a file system answers that has no modes to set: some network shares, and the disks of another system.
_NO_MODES = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS}


def set_mode(fd: int, mode: int) -> None:
    """Give the open file *fd*, which this process made for its owner only, the permission bits *mode*.

    A file system that has no modes leaves the file as it made it: that is no reason to lose the write.
    """
    if not hasattr(os, "fchmod"):
        return
    try:
        if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
            os.fchmod(fd, mode)
    except OSError as exc:
        if exc.errno not in _NO_MODES:
            raise


def take_group(fd: int, mode: int, gid: int) -> int:
    """Give the open file *fd* the group *gid*, and return *mode*: without the rights of the group when it stays another one."""
    if os.name != "posix" or not mode & stat.S_IRWXG or os.fstat(fd).st_gid == gid:
        return mode
    try:
        os.fchown(fd, -1, gid)
    except OSError:
        return mode & ~stat.S_IRWXG
    return mode


def _folders_above(path: str) -> Iterator[str]:
    folder = os.path.dirname(os.path.abspath(path))
    while True:
        yield folder
        if os.path.dirname(folder) == folder:
            return
        folder = os.path.dirname(folder)


def workspace_above(path: str) -> str | None:
    """The workspace that holds *path*, or ``None``: the nearest folder with a config, else the nearest one with a corpus folder
    (a workspace needs no config). A namespace (``shared``, ``agents/NAME``) has corpus folders too and belongs to the one above."""
    above = list(_folders_above(path))
    for folder in above:
        if os.path.isfile(os.path.join(folder, CONFIG_FILE)):
            return folder
    for folder in above:
        namespace = os.path.basename(folder) == "shared" or os.path.basename(os.path.dirname(folder)) == "agents"
        if not namespace and any(os.path.isdir(os.path.join(folder, name)) for name in CORPUS_DIRS):
            return folder
    return None


def has_access_list(path: str | int) -> bool:
    """True when *path* has a POSIX access list: the bits of the group in its mode are then a limit, and no right of the group."""
    if not hasattr(os, "getxattr"):
        return False
    try:
        return bool(os.getxattr(path, _ACCESS_LIST))
    except OSError:
        return False


def copy_access_list(source: str, fd: int) -> bool:
    """Give the new file *fd* the access list of *source*. False when that fails, or when there is none."""
    if not hasattr(os, "getxattr"):
        return False
    try:
        os.setxattr(fd, _ACCESS_LIST, os.getxattr(source, _ACCESS_LIST))
    except OSError:
        return False
    return True


def _shared(path: str) -> tuple[int, int] | None:
    """``(rights of the group, group)`` of the entry *path* when a group may read it and nobody else, else ``None``."""
    if has_access_list(path):
        return None
    held = os.stat(path)
    bits = (held.st_mode & stat.S_IRWXG) >> 3
    return None if held.st_mode & stat.S_IRWXO or not bits & 4 else (bits, held.st_gid)


def _rights(path: str) -> tuple[int, int] | None:
    """What the group gets of the new entry *path*, or ``None`` when it is for its owner only."""
    root, folder = workspace_above(path), os.path.dirname(path)
    try:
        if root is None or (config := _shared(os.path.join(root, CONFIG_FILE))) is None:
            return None
        return config if folder == root else _shared(folder)
    except OSError:
        return None


def follow_folder(path: str | os.PathLike[str]) -> None:
    """Give the new file or folder *path*, made for its owner only, what its folder shares with a group."""
    if os.name != "posix":
        return
    name = os.path.abspath(os.fspath(path))
    if (rights := _rights(name)) is None:
        return
    bits, gid = rights
    with contextlib.suppress(OSError):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            made = os.fstat(fd)
            mode = stat.S_IMODE(made.st_mode) | (bits | 1 if stat.S_ISDIR(made.st_mode) else bits & 6) << 3
            os.fchmod(fd, take_group(fd, mode, gid))
        finally:
            os.close(fd)
