# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Create the folders, databases, ledgers and logs of a store for their owner only, whatever the umask of the process is.

A new folder has mode 0700 and a new file 0600 from its first byte on. An entry that exists keeps its mode: the user may
have set it. ``mm doctor`` closes what an earlier version left open (:mod:`mind_mem.store_modes`).
Whole-file replaces go through :func:`mind_mem.file_share.atomic_write`, which has the same rule.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

from .file_share import OWNER_ONLY

__all__ = ["OWNER_FOLDER", "connect_private", "make_dirs", "owner_only"]

#: The mode of a new folder of a store.
OWNER_FOLDER = 0o700


def make_dirs(path: str | os.PathLike[str]) -> None:
    """``os.makedirs(path, exist_ok=True)`` that makes each missing folder, not only the last one, for its owner only."""
    folder = os.fspath(path)
    parent = os.path.dirname(folder.rstrip(os.sep))
    if parent and parent != folder and not os.path.isdir(parent):
        make_dirs(parent)
    os.makedirs(folder, mode=OWNER_FOLDER, exist_ok=True)


def owner_only(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open`: a file that it creates is for its owner only."""
    return os.open(path, flags, OWNER_ONLY)


def connect_private(path: str | os.PathLike[str], **options: Any) -> sqlite3.Connection:
    """``sqlite3.connect(path, **options)`` for a database file that is made here when it is missing.

    SQLite gives the write-ahead log and the shared memory beside a database the mode of the database.
    """
    if os.fspath(path) not in ("", ":memory:"):
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, OWNER_ONLY))
        except OSError:  # it is there, or its folder is not: SQLite opens it, or names the error that its callers know
            pass
    conn: sqlite3.Connection = sqlite3.connect(path, **options)
    return conn
