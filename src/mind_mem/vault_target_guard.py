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
corpus, backup or snapshot directory, or starts with ``.mind-mem``; or the
path resolves to a ledger of record. A note goes in a folder of the vault.

Known limit: a workspace with no configuration file that the door does not
serve is not seen here. The index build is the guard of that case.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from typing import Optional

from .corpus_registry import BACKUP_DIRS, CORPUS_DIRS, SNAPSHOT_DIRS, is_ledger_target

CONFIG_FILE = "mind-mem.json"
STATE_PREFIX = ".mind-mem"

#: First path segments that a workspace's store owns, case-folded.
STORE_ROOTS: frozenset[str] = frozenset(name.split("/", 1)[0].casefold() for name in (*CORPUS_DIRS, *BACKUP_DIRS, *SNAPSHOT_DIRS))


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
        if served_real not in found and target.startswith(served_real + os.sep):
            found.append(served_real)
    return found


def store_state_cause(workspace: str, rel_path: str) -> Optional[str]:
    """Why *rel_path* under *workspace* is store state, or None when it is not."""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if not parts:
        return None
    if len(parts) == 1:
        return "the root folder"
    first = parts[0].casefold()
    if first.startswith(STATE_PREFIX):
        return f"the store state folder {parts[0]!r}"
    if first in STORE_ROOTS:
        return f"the store directory {parts[0]!r}"
    if is_ledger_target(workspace, "/".join(parts)):
        return "a ledger of record"
    return None


def _linked_store_cause(target: str, served: Optional[str]) -> Optional[str]:
    """The cause when *target* lies in a store folder of the served workspace that a link takes elsewhere."""
    if not served:
        return None
    root = os.path.realpath(served)
    for name in sorted(STORE_ROOTS):
        real = os.path.realpath(os.path.join(root, name))
        if real != os.path.join(root, name) and (target == real or target.startswith(real + os.sep)):
            return f"the store directory {name!r} (reached through a link)"
    return None


def write_note(target: str, text: str) -> str:
    """Write *text* to *target* through a new temporary file in the same folder, then rename it.

    The temporary name is random and made with ``O_CREAT | O_EXCL`` (and
    ``O_NOFOLLOW`` where the system has it), so a link or a hard link planted
    at a guessable name next to the target is never opened. A failure removes
    the temporary file.
    """
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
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
    causes = [store_state_cause(ws, os.path.relpath(target, ws)) for ws in _workspaces_above(target, workspace)]
    for cause in [*causes, _linked_store_cause(target, workspace)]:
        if cause:
            raise ValueError(
                f"vault write refused: {relative_path!r} is in {cause} of a workspace; a vault note never changes a store file"
            )


__all__ = ["CONFIG_FILE", "STORE_ROOTS", "refuse_store_target", "store_state_cause", "write_note"]
