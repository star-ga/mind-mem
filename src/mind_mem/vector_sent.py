# Copyright 2026 STARGA, Inc.
"""Which blocks of a workspace were sent to a vector service, so that a deleted one can be taken out there too.

Several workspaces can share one namespace of the service, and an upsert removes nothing. So only this list says that a record
there came from here and has no block any more. It is written before a text is sent: a stop in between leaves a name too many,
never one too few.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable

from .file_share import atomic_write, read_text
from .mind_filelock import FileLock
from .private_files import make_dirs

__all__ = ["SENT_FILE", "SentIds"]

SENT_FILE = os.path.join(".mind-mem-index", "vectors_sent.json")


class SentIds:
    """The ids that were sent from *workspace* to one place (an index and a namespace) of a service."""

    def __init__(self, workspace: str, place: str) -> None:
        self._path = os.path.join(workspace, SENT_FILE)
        self._place = place

    def _all(self) -> dict[str, list[str]]:
        """Every list of the file.

        Raises:
            ValueError: the file is there and is no such list. An empty answer would leave records at the service for good.
        """
        if not os.path.exists(self._path):
            return {}
        held = json.loads(read_text(self._path))
        if not isinstance(held, dict) or not all(isinstance(ids, list) for ids in held.values()):
            raise ValueError(f"{SENT_FILE} does not hold lists of ids")
        return held

    def ids(self) -> set[str]:
        return set(self._all().get(self._place, []))

    def _change(self, change: Callable[[set[str]], set[str]]) -> None:
        """Write what *change* makes of the ids, when it is another set. No other program writes between the read and the write."""
        make_dirs(os.path.dirname(self._path))
        with FileLock(self._path, timeout=30.0):
            every = self._all()
            held = set(every.get(self._place, []))
            if (new := change(held)) != held:
                atomic_write(self._path, json.dumps({**every, self._place: sorted(new)}, indent=0) + "\n")

    def add(self, ids: Iterable[str]) -> None:
        more = set(ids)
        self._change(lambda held: held | more)

    def remove(self, ids: Iterable[str]) -> None:
        less = set(ids)
        self._change(lambda held: held - less)
