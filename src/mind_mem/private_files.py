# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Create the folders, databases, ledgers and logs of a store for their owner only, whatever the umask of the process is.

A new folder has mode 0700 and a new file 0600 from its first byte on. An entry that exists keeps its mode: the user may
have set it. In a store that its owner shares with a group a new entry is shared too (:mod:`mind_mem.shared_store`).
``mm doctor`` closes what an earlier version left open (:mod:`mind_mem.store_modes`).
Whole-file replaces go through :func:`mind_mem.file_share.atomic_write`, which has the same rules.
"""

from __future__ import annotations

import errno
import os
import sqlite3
from typing import Any

from .file_share import OWNER_ONLY
from .shared_store import follow_folder, workspace_above

__all__ = ["OWNER_FOLDER", "connect_private", "leads_out", "line_break", "make_dirs", "named_output", "owner_only"]

#: The mode of a new folder of a store.
OWNER_FOLDER = 0o700


def make_dirs(path: str | os.PathLike[str]) -> None:
    """``os.makedirs(path, exist_ok=True)`` that makes each missing folder, not only the last one, for its owner only."""
    folder = os.fspath(path)
    parent = os.path.dirname(folder.rstrip(os.sep))
    if parent and parent != folder and not os.path.isdir(parent):
        make_dirs(parent)
    made = not os.path.isdir(folder)
    os.makedirs(folder, mode=OWNER_FOLDER, exist_ok=True)
    if made:
        follow_folder(folder.rstrip(os.sep))


def leads_out(path: str) -> bool:
    """True when *path* itself is a link that leads out of its workspace. A folder that is a link is the owner's choice."""
    if not os.path.islink(path) or (root := workspace_above(path)) is None:
        return False
    goal = os.path.realpath(path)
    homes = (os.path.realpath(root), os.path.realpath(os.path.dirname(os.path.abspath(path))))
    return not any(goal.startswith(home.rstrip(os.sep) + os.sep) for home in homes)


def owner_only(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open`: a file that it creates is for its owner only.

    A link at *path* that leads out of the workspace can come with a folder that somebody else made. A whole new text takes
    its place, as :func:`~mind_mem.file_share.atomic_write` does it. Text is never added to the file behind it.

    Raises:
        OSError: text would go into a file outside of the workspace.
    """
    if not flags & os.O_EXCL and leads_out(path):
        if not flags & os.O_TRUNC:
            raise OSError(errno.ELOOP, "this file of the store is a link that leads out of the workspace: move the file into it", path)
        os.unlink(path)
        flags |= getattr(os, "O_NOFOLLOW", 0)
    made = not os.path.lexists(path)
    fd = os.open(path, flags, OWNER_ONLY)
    if made:
        follow_folder(path)
    return fd


def line_break(path: str | os.PathLike[str]) -> str:
    """What a writer puts before the next line of the log *path*: a line end when a stop or a full disk cut the last line.

    Without it the next line runs into the cut one, and every reader skips both."""
    try:
        with open(path, "rb") as handle:
            if handle.seek(0, os.SEEK_END) == 0:
                return ""
            handle.seek(-1, os.SEEK_END)
            return "" if handle.read(1) == b"\n" else "\n"
    except FileNotFoundError:
        return ""


def named_output(path: str, flags: int) -> int:
    """An ``opener`` for a file that the user names, an export for one: new for its owner only, and a link is the user's own."""
    return os.open(path, flags, OWNER_ONLY)


def connect_private(path: str | os.PathLike[str], **options: Any) -> sqlite3.Connection:
    """``sqlite3.connect(path, **options)`` for a database file that is made here when it is missing.

    SQLite gives the write-ahead log and the shared memory beside a database the mode of the database.
    """
    if os.fspath(path) not in ("", ":memory:"):
        if os.path.islink(path) and not os.path.exists(path):
            raise sqlite3.OperationalError(f"{os.path.basename(os.fspath(path))} is a link to a file that does not exist")
        if leads_out(os.fspath(path)):  # it can come with a clone, and lead into the database of another program
            name = os.path.basename(os.fspath(path))
            way_out = "move the database into the workspace, or make its folder the link"
            raise sqlite3.OperationalError(f"{name} is a link that leads out of the workspace: {way_out}")
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, OWNER_ONLY))
            follow_folder(path)
        except OSError:  # it is there, or its folder is not: SQLite opens it, or names the error that its callers know
            pass
    conn: sqlite3.Connection = sqlite3.connect(path, **options)
    return conn
