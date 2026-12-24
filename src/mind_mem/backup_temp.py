# Copyright 2026 STARGA, Inc.
"""The temporary files of a backup and of a restore, and what a killed one leaves.

Each of them writes a file under a name of its own and then moves it to its place. A kill in between leaves that file.
It is part of nothing: a backup never packs one, and the next run takes it away.
"""

from __future__ import annotations

import os
import re
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress

from .corpus_registry import BACKUP_DIRS
from .file_share import replace_file

__all__ = ["drop_old_restores", "fresh_name", "is_temp", "whole_file"]

_NAME = re.compile(r"\.(restore|backup)-[0-9a-f]{16}\.tmp")
#: A backup that runs writes to its file all the time, so one that nobody wrote to for this long is dead.
_DEAD_AFTER = 3600.0


def fresh_name(kind: str, folder: str) -> str:
    """A new path in *folder* for a file of the *kind* ``restore`` or ``backup``."""
    return os.path.join(folder, f".{kind}-{secrets.token_hex(8)}.tmp")


def is_temp(name: str) -> bool:
    """True when the last part of the path *name* is a name of :func:`fresh_name`."""
    return _NAME.fullmatch(os.path.basename(name)) is not None


def _drop(folder: str, names: list[str], kind: str, before: float | None = None) -> None:
    for name in names:
        path = os.path.join(folder, name)
        if is_temp(name) and name.startswith(f".{kind}-") and not os.path.islink(path):
            with suppress(OSError):
                if before is None or os.stat(path).st_mtime < before:
                    os.unlink(path)


def drop_old_restores(ws: str) -> None:
    """Take away what a killed restore left in *ws*. The caller holds the locks of a restore, so no other one runs."""
    with suppress(OSError):
        _drop(ws, os.listdir(ws), "restore")
    for top in BACKUP_DIRS:
        for folder, _dirs, names in os.walk(os.path.join(ws, top)):
            _drop(folder, names, "restore")


@contextmanager
def whole_file(path: str) -> Iterator[str]:
    """A new name beside *path* for the body to write; it takes the place of *path* when the body ends, and is removed when it fails."""
    folder = os.path.dirname(path)
    with suppress(OSError):
        _drop(folder, os.listdir(folder), "backup", time.time() - _DEAD_AFTER)
    fresh = fresh_name("backup", folder)
    try:
        yield fresh
        replace_file(fresh, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(fresh)
        raise
