# Copyright 2026 STARGA, Inc.
"""A failed apply's orphan sweeps remove only the files that the apply itself created.

Up to 5.0.3 the sweeps of a failed apply removed every file that
was not there before the apply (``apply_engine._cleanup_orphan_files``) or
that its snapshot did not list (``record_restore.restore_records``). A file
another door created while the apply ran went too:

* the lock file of a corpus file that another process held at that moment
  (``intelligence/SIGNALS.md.lock``): a third door then took the lock, and
  the held write replaced that door's record, while both doors reported
  success;
* the Markdown deletion journal (``memory/deleted_blocks.jsonl``) that
  another door's first deletion created: the deleted content was gone.

During an apply each write notes the files it creates (:func:`note_created`):
the store's file write (``block_store._atomic_write``, through
``apply_writes.note_file_write``) and each op's target that did not exist
when its WAL entry began (``WAL.begin``). A sweep inside an apply removes a
file only when :func:`sweep_may_remove` says so: the apply created it, and
it is not a lock file or the deletion journal. Outside an apply the sweeps
are unchanged, except that a lock file and the journal are never removed.
"""

from __future__ import annotations

import os

#: Files no sweep removes, by name: the deletion journal (local recovery of deleted content).
_NEVER_SWEPT_NAMES = frozenset({"deleted_blocks.jsonl", "deleted_blocks_left.jsonl"})


def _state() -> dict | None:
    from .rollback_rows import _APPLY

    return _APPLY.get()


def note_created(path: str) -> None:
    """Inside an apply: the apply's own write creates the file *path*."""
    state = _state()
    if state is not None:
        state.setdefault("created", set()).add(os.path.realpath(path))


def note_if_absent(path: str) -> None:
    """Inside an apply, when an op begins: its target does not exist yet, so the op creates it."""
    if not os.path.lexists(path):
        note_created(path)


def never_swept(path: str) -> bool:
    """A lock file (another process may hold it now) or the deletion journal."""
    name = os.path.basename(path)
    return name.endswith(".lock") or name in _NEVER_SWEPT_NAMES


def sweep_may_remove(path: str) -> bool:
    """Whether an orphan sweep may remove *path*: never a lock file or the journal; in an apply only a file it created."""
    if never_swept(path):
        return False
    state = _state()
    return state is None or os.path.realpath(path) in state.get("created", ())
