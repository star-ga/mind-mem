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
:func:`unsealed` holds the sealed files of an encrypted workspace in
plaintext inside the window, so a retry or a replay can read them.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from .mind_filelock import LockTimeout
from .private_files import make_dirs, owner_only
from .sealed_window import writes_to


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
    """A marker that *path* was sealed when an undo window unsealed it: a crash in the window leaves it, the next window seals."""
    import hashlib

    name = hashlib.sha256(os.path.realpath(path).encode("utf-8")).hexdigest()[:32]
    return os.path.join(os.path.realpath(ws), ".mind-mem-wal", "unsealed", name)


@contextmanager
def unsealed(ws: str, paths: Iterable[str]) -> Iterator[None]:
    """Inside the undo window (its locks held and marked): each sealed file of *paths* in plaintext, sealed again at exit."""
    em = _encryption_of(ws)
    marks = {p: _mark(ws, p) for p in paths} if em is not None else {}
    sealed = [p for p, mark in marks.items() if os.path.isfile(p) and (em.is_encrypted(p) or os.path.exists(mark))]
    for path in marks if em is not None else ():
        if os.path.isfile(path):
            em.decrypt_file(path)  # refuses a sealed file that somebody replaced, before the first change
    try:
        for path in sealed:
            make_dirs(os.path.dirname(marks[path]))
            open(marks[path], "w", encoding="utf-8", opener=owner_only).close()
            em.decrypt_file_in_place(path, window=True)  # its lock is the window's: encryption takes it through the held-aware file_lock
        with writes_to(em._files, sealed) if sealed else nullcontext():
            yield
    finally:
        for path in sealed:
            if not os.path.isfile(path) or em.encrypt_file(path) == "empty":
                em._files.forget(path)  # the undo removed it, or left nothing to seal
            if os.path.exists(marks[path]):
                os.remove(marks[path])
