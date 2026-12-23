# Copyright 2026 STARGA, Inc.
"""The files that may be sealed: the one closed set of ``encrypt_workspace``, ``encrypt_file`` and ``decrypt_file``.

The set is every ``.md`` file below the corpus folders of a workspace (``CORPUS_DIRS``). Nothing else is ever sealed:
a sealed salt opens nothing any more, and a sealed config, database, lock or ledger breaks the store that reads it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from .corpus_registry import CORPUS_DIRS

__all__ = ["KEYS_DIR", "OutsideTheSet", "check_in_set", "sealable_files"]

#: The folder of the key material of a workspace.
KEYS_DIR = ".mind-mem-keys"


class OutsideTheSet(ValueError):
    """The named file is not one that may be sealed or opened by a door. Its text names the file inside the workspace only."""


def _in_set(rel: str) -> bool:
    parts = rel.replace(os.sep, "/").split("/")
    return len(parts) > 1 and parts[0] in CORPUS_DIRS and parts[-1].endswith(".md") and KEYS_DIR not in parts


def check_in_set(workspace: str, path: str, door: str) -> None:
    """Refuse *path* by name when it is not in the set of *workspace*; *door* is the name of the tool. Reads and writes nothing."""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(workspace))
    if not _in_set(rel):
        folders = ", ".join(f"{name}/" for name in CORPUS_DIRS)
        named = rel.replace(os.sep, "/") if not rel.startswith("..") else os.path.basename(path)
        raise OutsideTheSet(
            f"{door} takes only the Markdown files of the corpus ({folders}), and {named!r} is not one; nothing was written"
        )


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
