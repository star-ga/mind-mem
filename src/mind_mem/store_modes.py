# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Close the folders and files of a store that an earlier version left open to other accounts of the machine.

New entries are made for their owner only (:mod:`mind_mem.private_files`). This is the repair of the old ones, which
``mm doctor`` runs. It touches only what mind-mem keeps: the workspace folder itself and every other entry in it are the
user's. An entry that is open to its group but to nobody else was set that way by the user, and it stays.
"""

from __future__ import annotations

import contextlib
import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .corpus_registry import BACKUP_DIRS, BACKUP_FILES, SNAPSHOT_DIRS
from .memory_index import INDEX_FILENAME, LOG_FILENAME, is_generated

__all__ = ["ModeReport", "close_store", "drop_opened_copies"]

#: What mind-mem keeps in a workspace beside the entries whose name starts with ``.mind-mem``.
_ENTRIES = frozenset(BACKUP_DIRS + SNAPSHOT_DIRS + BACKUP_FILES) | {
    "maintenance",
    "MEMORY.md",
    "categories",
    "trajectories",
    "index.db",
    "index.db-wal",
    "index.db-shm",
    ".spec_binding.json",
    ".spec_armed.json",
    "tool_outputs.db",
    "tool_outputs.db-wal",
    "tool_outputs.db-shm",
}
_FOR_OTHERS = stat.S_IRWXO
_NOT_OWNER = stat.S_IRWXG | stat.S_IRWXO
_READ_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_SHOWN = 5


@dataclass
class ModeReport:
    """What :func:`close_store` did: the entries it closed, those it could not, and how many are open to their group only."""

    closed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    group_only: int = 0

    def as_dict(self) -> dict[str, Any]:
        """The report for ``mm doctor``; empty when there was nothing to do and nothing to say."""
        shown: dict[str, Any] = {}
        if self.closed:
            shown["closed"] = len(self.closed)
            shown["examples"] = self.closed[:_SHOWN]
            shown["what"] = "other accounts of this machine could open these entries; now only their owner can"
            shown["to_share"] = "to share a store with a group, give the group the rights and others none (chmod g+rwX,o= ...); that stays"
        if self.failed:
            shown["not_closed"] = len(self.failed)
            shown["not_closed_examples"] = self.failed[:_SHOWN]
            shown["advice"] = "another account owns these entries, or the file system refuses a mode: let the owner run chmod go= on them"
        if self.links:
            shown["links_not_followed"] = self.links[:_SHOWN]
            shown["links_advice"] = "these entries of the store are links: check who can open the place that each one leads to"
        if shown and self.group_only:
            shown["open_to_their_group"] = self.group_only
        return shown


def _entries(root: str, names: Iterator[str], links: list[str]) -> Iterator[str]:
    """Each of *names* in *root* and everything below it. A link is not followed: one of *names* goes into *links*."""
    for name in names:
        top = os.path.join(root, name)
        if os.path.islink(top):
            links.append(name)
            continue
        yield top
        for folder, subfolders, files in os.walk(top):
            yield from (path for entry in subfolders + files if not os.path.islink(path := os.path.join(folder, entry)))


def _is_ours(root: str, name: str) -> bool:
    """True for an entry of the workspace folder that mind-mem keeps. An ``index.md`` can be the user's own."""
    if name in (INDEX_FILENAME, LOG_FILENAME):
        return is_generated(os.path.join(root, name))
    return name in _ENTRIES or name.startswith(".mind-mem")


def _close(path: str) -> None:
    """Take the rights of the group and of others from *path*, by a handle: a link that takes its place is not followed."""
    fd = os.open(path, os.O_RDONLY | _READ_FLAGS)
    try:
        os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) & ~_NOT_OWNER)
    finally:
        os.close(fd)


def _repair(root: str, names: Iterator[str], report: ModeReport) -> None:
    for path in _entries(root, names, report.links):
        try:
            mode = os.lstat(path).st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) or not mode & _NOT_OWNER:
                continue
            if not mode & _FOR_OTHERS:
                report.group_only += 1
                continue
            _close(path)
            report.closed.append(path)
        except FileNotFoundError:  # it went away: a lock file, a temporary file
            continue
        except OSError:
            report.failed.append(path)


#: What a read of a sealed file wrote the opened text to, up to 5.0.6. A read that was stopped left it there.
_OPENED_COPY = re.compile(r"\.mm-decrypt-[a-z0-9_]{8}\.md")
_AN_HOUR = 3600


def drop_opened_copies() -> int:
    """Remove the plain copies of sealed files that stopped reads of 5.0.6 and older left in the folder for temporary files.

    Only regular files of this user that are older than an hour: a running program of that version needs its own.
    """
    dropped = 0
    with contextlib.suppress(OSError), os.scandir(tempfile.gettempdir()) as entries:  # a folder that this user cannot list
        for entry in entries:
            if not _OPENED_COPY.fullmatch(entry.name) or not entry.is_file(follow_symlinks=False):
                continue
            with contextlib.suppress(OSError):
                held = entry.stat(follow_symlinks=False)
                if time.time() - held.st_mtime > _AN_HOUR and (os.name != "posix" or held.st_uid == os.getuid()):
                    os.unlink(entry.path)
                    dropped += 1
    return dropped


def close_store(workspace: str) -> ModeReport:
    """Close the store in *workspace*, and the state files that mind-mem keeps in the home folder.

    A folder with no ``mind-mem.json`` and no entry of mind-mem has nothing to close. Does nothing on Windows, where a
    file has no rights of a group and of others in its mode.
    """
    report = ModeReport()
    if not hasattr(os, "fchmod") or os.name == "nt":
        return report
    root = os.path.abspath(workspace)
    if os.path.isfile(os.path.join(root, "mind-mem.json")):
        _repair(root, (name for name in sorted(os.listdir(root)) if _is_ours(root, name)), report)
    home = os.path.join(os.path.expanduser("~"), ".mind-mem")
    if os.path.isdir(home) and os.path.realpath(home) != os.path.realpath(root):
        names = (n for n in sorted(os.listdir(home)) if n == "workspaces" or os.path.isfile(os.path.join(home, n)))
        _repair(home, names, report)
    return report
