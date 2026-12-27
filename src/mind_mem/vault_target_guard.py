"""A vault write never lands in a directory that a workspace's store owns.

``VaultBridge.write`` writes a note at a path under a vault root. The vault
root may be a workspace, a folder under one, or a folder that a link takes
into one. This module decides, for the resolved target of one write, whether
the target is store state of a workspace above it, and refuses it if so.

A workspace above the target is each folder that holds ``mind-mem.json``, and
also the workspace that the calling door serves, with or without that file.
A folder above the target that only mirrors the store's folder names
(``decisions/``, ``tasks/``) is a vault, not a workspace, and is written.

The root folder of a workspace is closed: a target directly in it is refused
whatever its name, so a root file that the code writes under a new name needs
no edit here. Below the root, store state is derived from the corpus registry,
never from a second list: the first path segment, compared case-folded, is a
corpus, backup, snapshot or served directory (``SERVED_DIRS``: the folders the
product reads back into an agent), or starts with a dot (``.mind-mem*`` state
and the hidden client folders); or the path resolves to a ledger of record;
or it is a file that the workspace configuration names. A note goes in a
folder of the vault.

For each workspace the door knows, the root is listed once, and so is each
real directory of the store's own folders (a root folder whose name is a store
directory or starts with ``.mind-mem``), at any depth. A link found there, or at
the root with a store name, is resolved with ``realpath``: a target at or below
its goal is judged as the entry the link stands at, and a goal that is a
directory is entered and searched the same way, at each hop, wherever it lies.
A set of real paths ends the walk, so each real directory is listed at most
once per write; a store with no link costs no more than before, and a linked
store also lists each directory of the trees its links lead to. The goal of a
root link with no store name is judged and not entered. The CLI serves a workspace only when
``MIND_MEM_WORKSPACE`` names one or the current folder holds the configuration
file (:func:`cli_served_workspace`).

Known limits: the door sees the workspaces above the target and the workspace
that it serves, and no other. A store folder of another workspace that a link
takes into the vault is a vault folder to the door, and so is a workspace with
no configuration file that the door does not serve. A link below a hidden
folder that is not the store's (``.github/``) is not followed. A Windows directory junction
is not checked as a link. A change made between the check and the write is not
seen, and the walk makes that time longer.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
from typing import Any, Optional

from .corpus_registry import BACKUP_DIRS, CORPUS_DIRS, SERVED_DIRS, SNAPSHOT_DIRS, is_ledger_target
from .file_share import read_text, replace_file
from .shared_store import set_mode, take_group

CONFIG_FILE = "mind-mem.json"
STATE_PREFIX = ".mind-mem"

#: First path segments that a workspace's store owns, case-folded.
STORE_ROOTS: frozenset[str] = frozenset(
    name.split("/", 1)[0].casefold() for name in (*CORPUS_DIRS, *BACKUP_DIRS, *SNAPSHOT_DIRS, *SERVED_DIRS)
)


def cli_served_workspace() -> Optional[str]:
    """The workspace the CLI serves: the one ``MIND_MEM_WORKSPACE`` names, else a configured current folder."""
    named = os.environ.get("MIND_MEM_WORKSPACE", "").strip()
    if named:
        return os.path.realpath(named)
    here = os.getcwd()
    return os.path.realpath(here) if os.path.isfile(os.path.join(here, CONFIG_FILE)) else None


def _workspaces_above(target: str, served: Optional[str]) -> list[str]:
    """Each workspace that holds *target*, nearest first.

    Only folders above the target are looked at, and only with a stat of the
    configuration file: no file is opened or read.
    """
    found: list[str] = []
    folder = os.path.dirname(target)
    while True:
        if os.path.isfile(os.path.join(folder, CONFIG_FILE)):
            found.append(folder)
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    if served:
        served_real = os.path.realpath(served)
        if served_real not in found and _below(target, served_real):
            found.append(served_real)
    return found


def store_state_cause(workspace: str, rel_path: str) -> Optional[str]:
    """Why *rel_path* under *workspace* is store state, or None when it is not."""
    spelled = rel_path.replace(os.altsep, os.sep) if os.altsep else rel_path  # a backslash is a name character on POSIX
    parts = [p for p in spelled.split(os.sep) if p]
    if not parts:
        return None
    if len(parts) == 1:
        return "the root folder"
    first = parts[0].casefold()
    if first.startswith(STATE_PREFIX):
        return f"the store state folder {parts[0]!r}"
    if first.startswith("."):
        return f"the hidden folder {parts[0]!r}"
    if first in STORE_ROOTS:
        return f"the store directory {parts[0]!r}"
    if is_ledger_target(workspace, "/".join(parts)):
        return "a ledger of record"
    return None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _configured_cause(workspace: str, target: str) -> Optional[str]:
    """The cause when *target* is a file that the configuration of *workspace* names (one open, one read)."""
    try:
        config = json.loads(read_text(os.path.join(workspace, CONFIG_FILE)))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(config, dict):
        return None
    for value in _strings(config):
        if value.strip() and os.path.realpath(os.path.join(workspace, value.strip())) == target:
            return "a file that the workspace configuration names"
    return None


def _below(path: str, folder: str) -> bool:
    """Whether *path* is strictly below *folder*; the file system root ends in its separator already."""
    return path.startswith(folder if folder.endswith(os.sep) else folder + os.sep)


def _is_store_folder(name: str) -> bool:
    folded = name.casefold()
    return folded in STORE_ROOTS or folded.startswith(STATE_PREFIX)


def _goal_cause(root: str, entry_rel: str, goal: str, target: str) -> Optional[str]:
    """The cause when *target* is at or below *goal*, judged as ``<entry_rel>/<rest>`` under *root*."""
    if target != goal and not _below(target, goal):
        return None
    rest = os.path.relpath(target, goal)
    cause = store_state_cause(root, entry_rel if rest == "." else f"{entry_rel}/{rest}")
    return f"{cause} (reached through a link)" if cause else None


def _listing(path: str) -> list[os.DirEntry[str]]:
    """The entries of *path*; a directory that is gone has none."""
    try:
        return list(os.scandir(path))
    except FileNotFoundError:
        return []


def _linked_store_cause(target: str, workspaces: list[str]) -> Optional[str]:
    """The cause when *target* is at or below the goal of a store link, at any hop.

    *workspaces* are real paths. For each: one listing of the root, where each
    link is judged and the goal of a store-named link is entered; then each real
    directory of the store's folders and of each goal is listed, each link in it
    judged, and its goal entered when that is a directory. Every listed path is
    a real path and is listed at most once per write (one set for all
    workspaces; the root listing does not count as walked), so the walk ends.
    A directory that is gone gives no cause; any other listing error refuses.
    """
    walked: set[str] = set()
    for root in workspaces:
        try:
            entries = _listing(root)
        except OSError:
            return "a workspace whose root cannot be listed"
        pending: list[tuple[str, str]] = []
        for entry in entries:
            if entry.is_symlink():
                goal = os.path.realpath(entry.path)
                if cause := _goal_cause(root, entry.name, goal, target):
                    return cause
                if _is_store_folder(entry.name) and os.path.isdir(goal):
                    pending.append((goal, entry.name))
            elif _is_store_folder(entry.name) and entry.is_dir(follow_symlinks=False):
                pending.append((entry.path, entry.name))
        while pending:
            path, rel = pending.pop()
            if path in walked:
                continue
            walked.add(path)
            try:
                entries = _listing(path)
            except OSError:
                return "a store folder that cannot be listed"
            for entry in entries:
                entry_rel = f"{rel}/{entry.name}"
                if entry.is_symlink():
                    goal = os.path.realpath(entry.path)
                    if cause := _goal_cause(root, entry_rel, goal, target):
                        return cause
                    if os.path.isdir(goal):
                        pending.append((goal, entry_rel))
                elif entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, entry_rel))
    return None


def write_note(target: str, text: str) -> str:
    """Write *text* to *target* through a new temporary file in the same folder, then rename it.

    The temporary name is short, random and hidden (``.mm-<16 hex>.tmp``),
    so it holds no part of the note's name and a note name the file system
    takes is never made too long by it. It is made exclusively (the builtin
    ``open`` in mode ``"x"``), so a link or a hard link planted at the name is
    never opened. A new note gets the mode that the umask gives; an overwrite
    keeps the mode of the old file, read before the temporary file is opened
    and set on it by its descriptor, or by its path where the system has no
    ``os.fchmod`` (Windows below Python 3.13). The text is written in text
    mode, as the writer of vault notes always has. A failure removes the
    temporary file.
    """
    folder = os.path.dirname(target)
    try:
        held = os.stat(target)
        mode: Optional[int] = held.st_mode & 0o7777
        group = held.st_gid
    except FileNotFoundError:
        mode, group = None, -1
    while True:
        tmp = os.path.join(folder, f".mm-{secrets.token_hex(8)}.tmp")
        try:
            fh = open(tmp, "x", encoding="utf-8")
            break
        except FileExistsError:
            continue
    try:
        with fh:
            if mode is not None and hasattr(os, "fchmod"):
                set_mode(fh.fileno(), take_group(fh.fileno(), mode, group))
            elif mode is not None:
                os.chmod(tmp, mode)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        replace_file(tmp, target)  # it waits for a reader where the system refuses the replace
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return target


def refuse_store_target(target: str, relative_path: str, *, workspace: Optional[str] = None) -> None:
    """Raise ``ValueError`` when the resolved *target* is store state of a workspace.

    *target* is the real path of the write. *relative_path* is the caller's own
    spelling, the only path the refusal names. *workspace* is the workspace the
    door serves, if any.
    """
    found = _workspaces_above(target, workspace)
    causes = [store_state_cause(ws, os.path.relpath(target, ws)) for ws in found]
    if found and not any(causes):
        causes.append(_configured_cause(found[0], target))
    served = os.path.realpath(workspace) if workspace else None
    known = [*found, *([served] if served and served not in found else [])]
    for cause in [*causes, _linked_store_cause(target, known)]:
        if cause:
            raise ValueError(
                f"vault write refused: {relative_path!r} is in {cause} of a workspace; a vault note never changes a store file"
            )


__all__ = ["CONFIG_FILE", "STORE_ROOTS", "cli_served_workspace", "refuse_store_target", "store_state_cause", "write_note"]
