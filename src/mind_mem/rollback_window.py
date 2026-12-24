# Copyright 2026 STARGA, Inc.
"""The locks an undo holds from its plan through its writes, and the Postgres write gate.

Up to 5.0.3 an operator rollback checked for later writes and
then restored, with no lock between the two steps, and took its paths from
the snapshot manifest. Since 5.0.4 every undo (``record_undo.undo_records``)
holds the file lock of every file in the apply's undo journal, and on
Postgres the write gate alone (:func:`_write_gate`; every row write and
delete holds it shared), from its plan through its writes.
:func:`restore_window` takes those paths from the sealed journal of a
snapshot, for a caller that needs the window without an undo.
:func:`keyed` holds the key for the sealed files of an encrypted workspace
inside the window; they stay sealed on disk.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from .mind_filelock import LockTimeout


@contextmanager
def _write_gate(target: Any, wait: float) -> Iterator[None]:
    """Hold the Postgres write gate of *target*'s schema alone (session lock on its own connection)."""
    from .rollback_rows import write_gate_key

    key = write_gate_key(target._schema)
    deadline = time.monotonic() + wait
    with target._get_pool().connection() as conn:
        while not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0]:
            if time.monotonic() >= deadline:
                raise LockTimeout(f"a write on schema {target._schema!r} held the write gate for {wait:.0f}s")
            time.sleep(0.05)
        try:
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


@contextmanager
def restore_window(ws: str, snap_dir: str) -> Iterator[str | None]:
    """Hold the locks of the undo of *snap_dir*'s apply (paths from its sealed journal); yields a refusal when one is not free."""
    from .apply_undo import _target, _with_rows
    from .record_undo import UndoWindowBusy, resolved, window
    from .undo_journal import load_sealed

    journal, why = load_sealed(snap_dir)
    if journal is None:
        yield why
        return
    try:
        with window(ws, resolved(ws, _with_rows(ws, journal))[0], _target(ws)):
            yield None
    except UndoWindowBusy as exc:
        yield f"another door holds a lock on what the rollback restores ({exc})"


def _encryption_of(ws: str) -> Any:
    """The encryption manager of the workspace store (through its wrappers), or ``None`` for a plain store."""
    from .apply_engine import _store_for

    store = _store_for(ws)
    for _ in range(4):
        if store is None or getattr(store, "_em", None) is not None:
            return None if store is None else store._em
        store = getattr(store, "_primary", None) or getattr(store, "_inner", None)
    return None


def _mark(ws: str, path: str) -> str:
    """The marker that an undo window of 5.0.4 or older left for the sealed file *path* when it stopped with the file open."""
    import hashlib

    name = hashlib.sha256(os.path.realpath(path).encode("utf-8")).hexdigest()[:32]
    return os.path.join(os.path.realpath(ws), ".mind-mem-wal", "unsealed", name)


@contextmanager
def keyed(ws: str, paths: Iterable[str], em: Any) -> Iterator[None]:
    """Inside the undo window (its locks held and marked): each sealed file of *paths* is read and written with *em*.

    No file is plain on disk at any time. A file that a stopped window of an older release left plain (its marker is
    there) is sealed first. *em* is the key of the window (see :func:`_encryption_of`), so the window derives it one time.
    """
    from .sealed_text import key_held

    paths = list(paths)
    marks = {path: mark for path in paths if os.path.exists(mark := _mark(ws, path))} if em is not None else {}
    if em is not None and (marks or any(os.path.isfile(path) and em.is_encrypted(path) for path in paths)):
        from . import key_check

        if not key_check.holds(em):  # before the first change of a file
            why = "the rotation lock must be held before the undo window opens a sealed file; nothing was opened"
            raise key_check.WorkspaceKeyError(why, cause="start_failed")
        key_check.refuse(em)
    for path, mark in marks.items():
        if os.path.isfile(path):
            em.encrypt_file(path)  # its lock is the window's: encryption takes it through the held-aware file_lock
        os.remove(mark)
    with key_held(em, paths) if em is not None else nullcontext():
        yield
