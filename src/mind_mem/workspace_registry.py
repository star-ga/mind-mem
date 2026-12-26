# Copyright 2026 STARGA, Inc.
"""The folders that this user took as a workspace, and the one rule for a workspace that nobody named.

A ``mind-mem.json`` names addresses, variables, a database and modules, and corpus files go to an agent as memory. So
a folder is a workspace of the user when the user names it (an argument, or an absolute ``MIND_MEM_WORKSPACE``). The
folder that a command happens to run in is one only when it is on this list: ``mind-mem-init`` puts the folder on it
that it creates, and ``mm trust`` one that is there already. The list is in the home of the user, one file for each
folder, so no file of a folder can put that folder on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import suppress
from typing import Any

from .block_create import BlockStoreError
from .corpus_registry import BACKUP_DIRS, BACKUP_FILES
from .operator_text import command_hint
from .private_files import owner_only

__all__ = [
    "REGISTRY_ENV",
    "WorkspaceNotRegistered",
    "add_command",
    "exit_unless_selected",
    "forget",
    "holds_memory",
    "is_registered",
    "names_current_folder",
    "register",
    "require",
    "require_argument",
    "selected_path",
    "selected_workspace",
]

#: Another folder for the list, an absolute path.
REGISTRY_ENV = "MIND_MEM_WORKSPACE_REGISTRY"

#: More names than this under the memory folders and the folder counts without a read: a link can lead to any tree.
_WALK_LIMIT = 100_000


class WorkspaceNotRegistered(BlockStoreError):
    """The current folder holds a workspace that is not on the list: a refusal, raised before one of its files is read."""

    cause = "workspace_not_registered"

    def __init__(self, workspace: str) -> None:
        super().__init__(
            "the current folder holds a workspace that you did not take as yours, so nothing of it was read. "
            "Name your workspace in MIND_MEM_WORKSPACE (an absolute path), or, when you know who wrote the "
            f"mind-mem.json and the memory of this folder, run: {command_hint('mm', 'trust', workspace)}"
        )
        self.workspace = workspace


def _folder() -> str:
    named = os.environ.get(REGISTRY_ENV, "").strip()
    return named if os.path.isabs(named) else os.path.join(os.path.expanduser("~"), ".mind-mem", "workspaces")


def _entry(path: str) -> str:
    real = os.path.normcase(os.path.realpath(path))
    return os.path.join(_folder(), hashlib.sha256(os.fsencode(real)).hexdigest())


def is_registered(path: str) -> bool:
    """True when the folder *path* is on the list."""
    return os.path.isfile(_entry(path))


def register(path: str) -> None:
    """Put the folder *path* on the list."""
    entry = _entry(path)
    os.makedirs(os.path.dirname(entry), mode=0o700, exist_ok=True)
    with open(entry, "w", encoding="utf-8", errors="surrogateescape", opener=owner_only) as handle:
        handle.write(os.path.realpath(path) + "\n")


def forget(path: str) -> None:
    """Take the folder *path* off the list."""
    with suppress(FileNotFoundError):
        os.unlink(_entry(path))


def _holds_block(path: str) -> bool:
    """True when the parser gives a block of the Markdown file *path*, or when it is sealed or does not parse.

    The read is :func:`mind_mem.block_parser.parse_file`, the one that serves the file, so no byte form is
    memory to a reader and nothing to this rule. A name that is no regular file counts and is not opened.
    """
    from .block_parser import parse_file
    from .storage.corpus_files import has_seal

    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return True
        return bool(parse_file(path)) or has_seal(path)
    except (OSError, ValueError):
        return True


def _files_under(folder: str, tops: tuple[str, ...]) -> Iterator[str]:
    """Each file name under the folders *tops* of *folder*; links are followed, and each real folder is listed one time.

    Raises:
        OSError: a folder cannot be listed, or there are more names than :data:`_WALK_LIMIT`.
    """

    def fail(error: OSError) -> None:
        if not isinstance(error, (FileNotFoundError, NotADirectoryError)):
            raise error

    listed: set[str] = set()
    count = 0
    for top in tops:
        for at, subfolders, names in os.walk(os.path.join(folder, top), onerror=fail, followlinks=True):
            real = os.path.realpath(at)
            if real in listed:
                subfolders.clear()
                continue
            listed.add(real)
            count += len(names) + len(subfolders)
            if count > _WALK_LIMIT:
                raise OSError(f"more than {_WALK_LIMIT} names under the memory folders of {folder!r}")
            yield from (os.path.join(at, name) for name in names)


def holds_memory(folder: str) -> bool:
    """True when a command could serve something of *folder*: its settings, or a block in one of its memory folders.

    A project with a ``tasks/`` folder of plain notes holds none. A folder that cannot be listed counts.
    """
    if any(os.path.lexists(os.path.join(folder, name)) for name in BACKUP_FILES):
        return True
    try:
        return any(_holds_block(path) for path in _files_under(folder, BACKUP_DIRS) if path.lower().endswith(".md"))
    except OSError:
        return True


def require(path: str) -> str:
    """The real path of *path*, a folder that nobody named.

    Raises:
        WorkspaceNotRegistered: it holds a workspace that is not on the list.
    """
    real = os.path.realpath(path)
    if not is_registered(real) and holds_memory(real):
        raise WorkspaceNotRegistered(real)
    return real


def names_current_folder(path: str) -> bool:
    """True when the argument *path* is only another way to write the current folder, as the default ``.`` is."""
    return os.path.normpath(path) == os.curdir


def require_argument(path: str) -> None:
    """:func:`require` for an argument that is only the current folder; any other one names its folder.

    Raises:
        WorkspaceNotRegistered: see :func:`require`.
    """
    if names_current_folder(path):
        require(path)


def selected_path() -> str:
    """The folder of a command that names none, unchecked: only for a command that reads nothing in it."""
    return os.path.realpath(os.environ.get("MIND_MEM_WORKSPACE", "").strip() or os.curdir)


def selected_workspace() -> str:
    """The workspace of a command that names none: ``MIND_MEM_WORKSPACE``, else the current folder by :func:`require`.

    A relative ``MIND_MEM_WORKSPACE`` is a path of the current folder and follows the same rule.
    """
    path = selected_path()
    return path if os.path.isabs(os.environ.get("MIND_MEM_WORKSPACE", "").strip()) else require(path)


def exit_unless_selected(program: str) -> None:
    """End a server start where :func:`selected_workspace` refuses, with the reason on stderr and exit status 1."""
    try:
        selected_workspace()
    except WorkspaceNotRegistered as exc:
        print(f"{program}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def add_command(sub: Any) -> None:
    """Add ``mm trust`` to the parser of ``mm``."""
    parser = sub.add_parser("trust", help="Take a folder as a workspace of yours, so that mm serves it as the current folder.")
    parser.add_argument("workspace", nargs="?", default=os.curdir, help="Folder that holds a workspace (default: the current folder).")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--remove", action="store_true", help="Take the folder off the list again.")
    how.add_argument("--check", action="store_true", help="Change nothing; exit 1 when the folder holds memory and is not on the list.")
    parser.set_defaults(func=_cmd_trust)


def _cmd_trust(args: argparse.Namespace) -> int:
    from .storage.corpus_files import cli_door, is_workspace

    folder = os.path.realpath(os.path.expanduser(args.workspace))
    if args.check:
        with cli_door(lambda: require(folder)):
            return 0
    if args.remove:
        forget(folder)
    elif is_workspace(folder):
        with cli_door(folder):  # a store that cannot start refuses first
            register(folder)
    else:
        print(f"mm trust: {folder} holds no workspace. Create one with: {command_hint('mind-mem-init', folder)}", file=sys.stderr)
        return 1
    print(json.dumps({"workspace": folder, "registered": is_registered(folder)}))
    return 0
