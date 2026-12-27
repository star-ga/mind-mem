# Copyright 2026 STARGA, Inc.
"""Every sealed file of a workspace, and what a walk through it could not say.

A rotation, the first list and ``mm seal accept`` all speak of *every* sealed file. A file that a walk passes over in
silence is lost at a rotation, and is locked out by a list that does not name it. So a path that cannot be read raises
(:class:`Unreadable`), and :func:`not_reached` names each sealed file that the walk did not meet.
"""

from __future__ import annotations

import errno
import os
import re
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .aside import ASIDE_DIR
from .corpus_registry import CORPUS_DIRS
from .file_share import open_bytes
from .sealed_names import fold, is_linked
from .sealed_presence import has_own_keys
from .sealed_set import KEYS_DIR

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["TEMP_PREFIX", "Unreadable", "Walk", "not_reached", "sealed_files", "walked"]

#: The folders that the store reads with the keys of the workspace: its corpus, and the namespaces.
_READ_AS_OURS = (*CORPUS_DIRS, "shared", "agents")

#: How the name of the temporary file of a sealed write starts.
TEMP_PREFIX = ".enc-"
#: The temporary file of a rotation, and the one of a write that stopped before its replace: that write was not answered.
_TEMP = re.compile(r".+\.[0-9a-f]{16}\.rotate\.tmp|\.enc-[a-z0-9_]{8}\.tmp")


class Unreadable(RuntimeError):
    """A file or a folder cannot be read, so nobody knows whether it holds a sealed file. ``why`` names it, relative."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


@dataclass(frozen=True)
class Walk:
    """What a walk through a workspace met."""

    #: The real path of each sealed file.
    sealed: list[str]
    #: The temporary files that a stopped rotation left.
    temps: list[str]
    #: The real path of each file whose first bytes were read.
    read: frozenset[str]
    #: The folders with keys of their own. Each one is another workspace, and the walk does not go into it.
    inner: list[str]


def walked(root: str) -> Walk:
    """Walk through the workspace *root*. A link is followed, once. What a restore moved aside is another workspace.

    Raises:
        Unreadable: a file or a folder cannot be read.
    """
    from .encryption import _MAGIC, has_magic

    found: dict[str, None] = {}
    temps: list[str] = []
    unreadable: list[str] = []
    inner: list[str] = []
    folders: set[str] = set()
    read: set[str] = set()

    def failed(exc: OSError) -> None:
        if not isinstance(exc, FileNotFoundError):
            unreadable.append(f"{os.path.relpath(str(exc.filename or root), root)} ({type(exc).__name__})")

    for folder, dirs, names in os.walk(root, onerror=failed, followlinks=True):
        real_folder = os.path.realpath(folder)
        if real_folder in folders:
            dirs[:] = []
            continue
        folders.add(real_folder)
        if folder != root and has_own_keys(folder):
            inner.append(folder)
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if d != KEYS_DIR and not (folder == root and d in (ASIDE_DIR, "lost+found")))
        for name in sorted(names):
            path = os.path.join(folder, name)
            real = os.path.realpath(path)
            if real in read:
                continue
            try:
                head = _head(real, len(_MAGIC))
            except OSError as exc:
                unreadable.append(f"{os.path.relpath(path, root)} ({type(exc).__name__})")
                continue
            if head is None:
                continue
            read.add(real)
            if _TEMP.fullmatch(name) and _MAGIC.startswith(head) and not os.path.islink(path):  # a stop can cut it short
                temps.append(path)
            elif has_magic(head):
                found[real] = None
    if unreadable:
        raise Unreadable(f"these paths cannot be read, and each of them can hold a sealed file: {', '.join(unreadable)}")
    return Walk(list(found), temps, frozenset(read), inner)


def _head(path: str, size: int) -> bytes | None:
    """The first *size* bytes of the file *path*; ``None`` when no regular file is there. Any other failure is raised."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        with open_bytes(path) as handle:
            return handle.read(size)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # links that name each other: there is no file
            return None
        raise


def sealed_files(root: str) -> tuple[list[str], list[str]]:
    """The real path of each sealed file below *root*, and the temporary files that a stopped rotation left (:func:`walked`)."""
    walk = walked(root)
    return walk.sealed, walk.temps


def not_reached(manager: EncryptionManager, walk: Walk, listed: dict[str, str]) -> list[str]:
    """Each sealed file of the workspace of *manager* that *walk* did not meet, with the reason. *listed*: name -> path.

    Such a file is on the list and was not read, or is a link now. Or it lies in a folder with keys of its own and opens with
    the keys of this workspace: somebody put a key folder above it.
    """
    root, out = manager.workspace, {}
    for folder in walk.inner:
        where = os.path.relpath(folder, root).replace(os.sep, "/")
        if _is_a_copy(where, folder, manager):
            continue
        try:
            below = _all_below(folder)
        except Unreadable as exc:
            raise Unreadable(f"in the folder {where}, which has a key folder of its own: {exc}") from exc
        for path in below:
            with open_bytes(path) as handle:
                if manager.form_of(handle.read()) is not None:
                    out[path] = f"{_name(root, path)} ({_own_keys(where)})"
    for name, path in listed.items():
        real = os.path.realpath(path)
        if os.path.lexists(path) and is_linked(root, path):
            out[path] = f"{name} (a link stands in its place)"
            continue
        if real in walk.read or real in out or not os.path.lexists(path) or _read_as(real, walk.read):
            continue
        above = next((folder for folder in walk.inner if real.startswith(os.path.realpath(folder) + os.sep)), None)
        why = "it was not read"
        if above is not None:
            where = os.path.relpath(above, root).replace(os.sep, "/")
            why = _own_keys(where)
        out[real] = f"{name} ({why})"
    return sorted(out.values())


def _read_as(real: str, read: frozenset[str]) -> bool:
    """True when *real* was read under another spelling: macOS opens a name in either Unicode form and in either case."""
    same = [path for path in read if fold(path, True) == fold(real, True)]
    return any(os.path.samefile(path, real) for path in same)


def _own_keys(where: str) -> str:
    return (
        f"the folder {where} has a key folder of its own: when {where} is a copy of a workspace, move the whole folder out of this "
        f"one, else move {where}/{KEYS_DIR} away"
    )


def _name(root: str, path: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def _all_below(folder: str) -> list[str]:
    """Each sealed file below *folder*, also in the folders with keys that are inside of it."""
    walk = walked(folder)
    return [*walk.sealed, *(path for inner in walk.inner for path in _all_below(inner))]


def _is_a_copy(where: str, folder: str, manager: EncryptionManager) -> bool:
    """True when *folder* has the salt of *manager*: a copy of the workspace, whose files open with its own keys.

    Not in a folder whose files the store reads as its own.
    """
    if where.split("/")[0] in _READ_AS_OURS:
        return False
    try:
        with open_bytes(os.path.join(folder, KEYS_DIR, "salt")) as handle:
            return handle.read() == manager._salt
    except OSError:
        return False
