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
import sqlite3
import stat
import sys
from collections.abc import Iterator
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from .block_create import BlockStoreError
from .corpus_registry import BACKUP_DIRS, BACKUP_FILES, DATABASE_NAMES
from .file_stamp import mark
from .operator_text import command_hint
from .private_files import owner_only

__all__ = [
    "REGISTRY_ENV",
    "WorkspaceNotRegistered",
    "add_command",
    "exit_unless_selected",
    "forget",
    "holds_memory",
    "is_nobodys",
    "is_registered",
    "late_refusal",
    "names_current_folder",
    "register",
    "require",
    "require_argument",
    "selected_path",
    "selected_workspace",
    "served_workspace",
    "state_file",
]

#: Another folder for the list, an absolute path.
REGISTRY_ENV = "MIND_MEM_WORKSPACE_REGISTRY"

#: More names than this under the memory folders and the folder counts without a read: a link can lead to any tree.
_WALK_LIMIT = 100_000

#: Where the compiled pages lie, which have no block header, as :func:`mind_mem.archive_members.fold` writes it.
_PAGES = "entities/compiled/"

#: The tables of ``recall.db`` that a search fills in a folder with no memory in it.
_STATISTICS = frozenset({"retrieval_log", "calibration_feedback", "recall_outcome", "outcome_open_folds", "co_retrieval", "hard_negatives"})


#: The current folders that this process uses as its workspace with nobody naming them.
_unnamed: set[str] = set()
#: Those of them that a server of this process serves (:func:`served_workspace`): only :func:`late_refusal` asks about them.
_served: set[str] = set()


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


def state_file(path: str, kind: str) -> str:
    """The file in the folder of the list that holds what this user account knows of the workspace *path*, by *kind*."""
    return f"{_entry(path)}.{kind}"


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


#: What :func:`_holds_block` said of a file, with the state of the file that it read.
_parsed: dict[str, tuple[tuple[object, ...], bool]] = {}


def _holds_block(path: str) -> bool:
    """True when the parser gives a block of the Markdown file *path*, or when it is sealed or does not parse.

    The read is the one that serves the file, so no byte form is
    memory to a reader and nothing to this rule. A name that is no regular file counts and is not opened.
    """
    from .storage.corpus_files import holds_record

    try:
        now = os.stat(path)
        if not stat.S_ISREG(now.st_mode):
            return True
        key = mark(path)
        if (known := _parsed.get(path)) is not None and known[0] == key:
            return known[1]
        held = holds_record(path)
        same = key == mark(path)
    except (OSError, ValueError):
        return True
    if same and len(_parsed) < _WALK_LIMIT:
        _parsed[path] = (key, held)  # a running server asks at each call, and a parse costs more than a look
    return held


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


def _holds_rows(path: str, but: frozenset[str] = frozenset()) -> bool:
    """True when a table of the database *path*, without the tables *but*, has a row, or when it cannot be read."""
    try:
        with closing(sqlite3.connect(f"{Path(os.path.abspath(path)).as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
            tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'") if name not in but]
            quoted = ('"' + name.replace('"', '""') + '"' for name in tables if not name.startswith("sqlite_"))
            return any(conn.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone() for name in quoted)  # nosec B608 — quoted names
    except sqlite3.Error:
        return True


def _is_served(folder: str, path: str) -> bool:
    """True when a reader can serve something of *path*, a file in a memory folder of *folder*.

    A name counts in each spelling that a file system can take for the one that the reader asks for.
    """
    from .archive_members import fold

    name = fold(os.path.relpath(path, folder))
    if name.endswith(".md"):
        return name.startswith(_PAGES) or _holds_block(path)  # a compiled page has no block header
    return name.endswith(".mmcore") or (name.rpartition("/")[2] in DATABASE_NAMES and _holds_rows(path))


def _holds_index(folder: str) -> bool:
    """True when *folder* holds a search index or another state database: tools answer from it, also where no Markdown file is.

    A search makes ``recall.db`` in any folder, with tables for its own statistics: those rows are no memory. In the home
    folder, the store that ``mm tool-run`` keeps for the user with no workspace is no workspace either.
    """
    own = os.path.realpath(os.path.join(os.path.expanduser("~"), ".mind-mem", "tool_outputs.db"))
    if os.path.lexists(os.path.join(folder, ".mind-mem-vectors", "index.json")):
        return True
    return any(
        _holds_rows(os.path.join(folder, state, name), _STATISTICS)
        for state in (".mind-mem", ".mind-mem-audit", ".mind-mem-index")
        for name in DATABASE_NAMES
        if os.path.lexists(os.path.join(folder, state, name)) and os.path.realpath(os.path.join(folder, state, name)) != own
    )


def holds_memory(folder: str) -> bool:
    """True when a command could serve something of *folder*: its settings, a record in one of its memory folders, or an index.

    A record is a block, a compiled page, a bundle or a row of a database of mind-mem. A project with a ``tasks/`` folder
    of plain notes holds none. Kernels and category pages do not count, because a project can have a ``mind/`` or a
    ``categories/`` folder of its own: :func:`is_nobodys` keeps their readers out. A folder that cannot be listed counts.
    """
    if any(os.path.lexists(os.path.join(folder, name)) for name in BACKUP_FILES):
        return True
    try:
        return any(_is_served(folder, path) for path in _files_under(folder, BACKUP_DIRS)) or _holds_index(folder)
    except OSError:
        return True


def is_nobodys(path: str) -> bool:
    """True when *path* is a folder that this process uses with nobody naming it (:func:`require`), and that no one took as a
    workspace: a page that lies in it is not served."""
    real = os.path.realpath(path or os.curdir)
    return real in _unnamed and not is_registered(real)


def require(path: str) -> str:
    """The real path of *path*, a folder that nobody named.

    Raises:
        WorkspaceNotRegistered: it holds a workspace that is not on the list.
    """
    real = os.path.realpath(path)
    if not is_registered(real) and holds_memory(real):
        raise WorkspaceNotRegistered(real)
    _unnamed.add(real)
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


def served_workspace() -> str:
    """:func:`selected_workspace` for a server that starts now: :func:`late_refusal` asks again while it runs."""
    path = selected_workspace()
    if not os.path.isabs(os.environ.get("MIND_MEM_WORKSPACE", "").strip()):
        _served.add(path)
    return path


def late_refusal(served: str) -> dict[str, Any] | None:
    """The answer of a running server that serves the current folder *served*, when it holds a workspace now; else ``None``.

    The rule at the start of a server sees the folder as it was then: a checkout or an unpacked archive can bring memory
    into it later. Only a folder that :func:`served_workspace` took with nobody naming it is asked about.
    The body carries the base name of the folder, not its path.
    """
    real = os.path.realpath(served)
    if real not in _served:
        return None
    try:
        require(real)
    except WorkspaceNotRegistered as exc:
        return {
            "error": (
                "the folder of this server holds a workspace that you did not take as yours, so nothing of it was read. When you "
                "know who wrote it, run `mm trust .` in that folder, or name your workspace in MIND_MEM_WORKSPACE (an absolute "
                "path) and start the server again"
            ),
            "cause": exc.cause,
            "workspace": os.path.basename(exc.workspace),
        }
    return None


def exit_unless_selected(program: str) -> None:
    """End a server start where :func:`selected_workspace` refuses, with the reason on stderr and exit status 1."""
    try:
        served_workspace()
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
    elif is_workspace(folder) or holds_memory(folder):
        with cli_door(folder):  # a store that cannot start refuses first
            register(folder)
    else:
        print(f"mm trust: {folder} holds no workspace. Create one with: {command_hint('mind-mem-init', folder)}", file=sys.stderr)
        return 1
    print(json.dumps({"workspace": folder, "registered": is_registered(folder)}))
    return 0
