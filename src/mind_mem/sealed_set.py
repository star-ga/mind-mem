# Copyright 2026 STARGA, Inc.
"""The files that may be sealed: the one closed set of ``encrypt_workspace`` and ``encrypt_file``.

The set is every ``.md`` file below the corpus folders of a workspace (``CORPUS_DIRS``). Nothing else is ever sealed:
a sealed salt opens nothing any more, and a sealed config, database, lock or ledger breaks the store that reads it.

The set is for sealing only. ``decrypt_file`` opens each file of the workspace that carries the seal, wherever it stands:
5.0.4 sealed any file, and the doors that add to a sealed file seal others, such as ``memory/archive-<year>.md``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from .corpus_registry import CORPUS_DIRS
from .storage.corpus_files import has_seal

__all__ = ["KEYS_DIR", "OutsideTheSet", "check_in_set", "check_to_open", "sealable_files"]

#: The folder of the key material of a workspace.
KEYS_DIR = ".mind-mem-keys"


class OutsideTheSet(ValueError):
    """The named file is not one that may be sealed or opened by a door. Its text names the file inside the workspace only."""


def _in_set(rel: str) -> bool:
    parts = rel.replace(os.sep, "/").split("/")
    return len(parts) > 1 and parts[0] in CORPUS_DIRS and parts[-1].endswith(".md") and KEYS_DIR not in parts


def _named(workspace: str, path: str) -> tuple[bool, str]:
    """Whether *path* is in the set of *workspace*, and its name in it (its base name when it is outside)."""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(workspace))
    return _in_set(rel), rel.replace(os.sep, "/") if not rel.startswith("..") else os.path.basename(path)


_FOLDERS = ", ".join(f"{name}/" for name in CORPUS_DIRS)


def check_in_set(workspace: str, path: str, door: str) -> None:
    """Refuse *path* by name when it is not in the set of *workspace*; *door* is the name of the tool. Reads and writes nothing."""
    inside, named = _named(workspace, path)
    if not inside:
        raise OutsideTheSet(
            f"{door} takes only the Markdown files of the corpus ({_FOLDERS}), and {named!r} is not one; nothing was written"
        )


def check_to_open(workspace: str, path: str, door: str) -> None:
    """Refuse *path* by name when it is not sealed and not in the set: *door* gives the text of sealed files, not of any file."""
    inside, named = _named(workspace, path)
    if not inside and not has_seal(path):
        raise OutsideTheSet(f"{door} opens a sealed file, or a Markdown file of the corpus ({_FOLDERS}), and {named!r} is neither")


def sealable_files(workspace: str) -> Iterator[tuple[str, bool]]:
    """Each ``.md`` file below the corpus folders, as ``(path, in the set)``.

    It is ``False`` for a link whose file is not in the set (outside of the workspace, or its config): that file is never
    sealed through the link. A link to a file of the set gives that file's own path.
    """
    for folder in CORPUS_DIRS:
        for root, _dirs, names in os.walk(os.path.join(workspace, folder)):
            for name in names:
                path = os.path.join(root, name)
                rel = os.path.relpath(os.path.realpath(path), os.path.realpath(workspace))
                if name.endswith(".md"):
                    yield path, _in_set(rel)
