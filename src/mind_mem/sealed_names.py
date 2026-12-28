# Copyright 2026 STARGA, Inc.
"""The names of files in the list of the sealed files (:mod:`mind_mem.sealed_list`).

A name is the path below the workspace with ``/`` between its parts, in the spelling of the disk. A file has two names here:
the one that a program asks for, and the one that is left when each link is followed. They differ when a link stands on the
way, and a link in the place of a listed file is a change like any other.

One name can have two spellings in Unicode (``é`` as one letter, or as ``e`` and an accent). Linux keeps two such files
apart, and macOS and some sync programs change one into the other. So the spelling of the disk is kept, and two names are
compared in form NFC.
"""

from __future__ import annotations

import os
import sys
import unicodedata

__all__ = ["asked_in", "fold", "is_linked", "on_disk", "path_in"]

_NOT_LISTED = "intelligence/applied/"
#: macOS keeps the spelling of a name and opens the file under each other one.
OPENS_EACH_SPELLING = sys.platform == "darwin"


def fold(name: str, ignores_case: bool = False) -> str:
    """The form in which two spellings of one name are equal."""
    same = unicodedata.normalize("NFC", name)
    return same.casefold() if ignores_case else same


def listable(rel: str) -> str | None:
    """*rel*, or ``None`` for a path that no list names: in a state folder of the root, or in a snapshot."""
    rel = rel.replace(os.sep, "/")
    return None if rel.startswith((".", _NOT_LISTED)) else rel


def path_in(root: str, path: str) -> str | None:
    """The name of the file that *path* leads to, below the workspace *root* (a real path). ``None`` when no list names it."""
    real = os.path.realpath(path)
    return listable(real[len(root) + 1 :]) if real.startswith(root + os.sep) else None


def asked_in(root: str, path: str, above: set[str]) -> str | None:
    """The name of *path* as it was asked for: no link below *root* is followed. ``None`` as for :func:`path_in`.

    *above* keeps the other spellings of *root* itself that were met (a link above the workspace), so each is resolved once.
    """
    asked = os.path.abspath(path)
    for given in (root, *above):
        if asked.startswith(given + os.sep):
            return listable(asked[len(given) + 1 :])
    folder, outermost = os.path.dirname(asked), None
    while os.path.dirname(folder) != folder:
        if os.path.realpath(folder) == root:
            outermost = folder  # an inner one is a link below the workspace that leads back to it
        folder = os.path.dirname(folder)
    if outermost is None:
        return None
    above.add(outermost)
    return listable(asked[len(outermost) + 1 :])


def on_disk(root: str, rel: str, folders: dict[str, list[str]] | None = None) -> str:
    """The path of the listed file *rel*: as the list spells it, or as the disk does when only that spelling is there.

    macOS opens a file under each spelling, so there the names of the folder tell which one the disk has: one file must not
    be met as two. *folders* keeps the names of the folders that were read, for a caller that asks for many files.
    """
    path = os.path.join(root, *rel.split("/"))
    if not os.path.lexists(path) if OPENS_EACH_SPELLING else rel.isascii() or os.path.lexists(path):
        return path
    folder, folders = root, {} if folders is None else folders
    for part in rel.split("/"):
        if OPENS_EACH_SPELLING or not os.path.lexists(os.path.join(folder, part)):
            try:
                names = folders[folder] if folder in folders else folders.setdefault(folder, os.listdir(folder))
            except OSError:
                return path
            there = part if part in names else _spelled(part, names)
            if there is None:
                return path
            part = there
        folder = os.path.join(folder, part)
    return folder


def _spelled(part: str, names: list[str]) -> str | None:
    """The one of *names* that is *part* in the other Unicode form, or in another case where the disk opens that too."""
    for ignores_case in (False, True) if OPENS_EACH_SPELLING else (False,):
        for name in names:
            if fold(name, ignores_case) == fold(part, ignores_case):
                return name
    return None


def is_linked(root: str, path: str) -> bool:
    """True when *path*, which is below *root*, or a folder on the way to it is a link."""
    while path != root and len(path) > len(root):
        if os.path.islink(path):
            return True
        path = os.path.dirname(path)
    return False
