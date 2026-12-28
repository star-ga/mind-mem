# Copyright 2026 STARGA, Inc.
"""The folders that a forced restore moved aside: ``mm doctor`` names them, and an erase says that a copy can be in one.

``restore --force`` of an archive with other keys moves the present key folder and files to
``.mind-mem-aside/restore-<time>/`` (:mod:`mind_mem.backup_keys`). Such a folder holds keys and sealed files, and no
door reads it, so a block that is erased later can still be in it. Nothing here deletes or changes one: that is for the
operator.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

__all__ = ["ASIDE_DIR", "COPY_KEY", "aside_copies", "aside_report"]

#: Where a forced restore moves the present files when the archive has other keys than the workspace.
ASIDE_DIR = ".mind-mem-aside"
#: The reply field of an erase that names the folders in which a copy of the block can be.
COPY_KEY = "copy_may_be_in"
_NOTE = (
    "a forced restore moved these files and their keys aside, and an erased block can still be in them: "
    "nothing deletes a folder, so delete it when you no longer need it"
)


def _files(folder: str) -> list[str]:
    return [os.path.join(root, name) for root, _dirs, names in os.walk(folder) for name in names]


def _folders(workspace: str) -> list[str]:
    """The names of the folders that hold a file, sorted. A folder that cannot be listed is named by its parent."""
    parent = os.path.join(workspace, ASIDE_DIR)
    try:
        names = sorted(os.listdir(parent))
    except FileNotFoundError:
        return []
    except OSError:
        return [""]
    return [name for name in names if os.path.isdir(os.path.join(parent, name)) and _files(os.path.join(parent, name))]


def _named(name: str) -> str:
    return f"{ASIDE_DIR}/{name}".rstrip("/")


def _made(path: str, name: str) -> str:
    """When the folder was made, in UTC: the time in its name, else the time of its last change."""
    try:
        when = datetime.strptime(name[: len("restore-20260101-000000")], "restore-%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        when = datetime.fromtimestamp(os.stat(path).st_mtime, timezone.utc)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def aside_report(workspace: str) -> dict[str, Any]:
    """The report field of ``mm doctor``: each folder with its date, its file count and its size. Empty when there is none."""
    rows = []
    for name in _folders(workspace):
        path = os.path.join(workspace, ASIDE_DIR, name)
        files = _files(path)
        size = sum(os.lstat(file).st_size for file in files)
        rows.append({"folder": _named(name), "date": _made(path, name), "files": len(files), "bytes": size})
    if not rows:
        return {}
    return {"moved_aside": {"folders": rows, "note": _NOTE}}


def aside_copies(workspace: str) -> dict[str, list[str]]:
    """The reply field of an erase: the folders in which a copy of the block can be. Empty when there is none."""
    folders = [_named(name) for name in _folders(workspace)]
    return {COPY_KEY: folders} if folders else {}
