# Copyright 2026 STARGA, Inc.
"""The locks an undo holds from its plan through its writes, and the Postgres write gate.

Up to the 5.0.4 review an operator rollback checked for later writes and
then restored, with no lock between the two steps, and took its paths from
the snapshot manifest. Since 5.0.4 every undo (``record_undo.undo_records``)
holds the file lock of every file in the apply's undo journal, and on
Postgres the write gate alone (:func:`_write_gate`; every row write and
delete holds it shared), from its plan through its writes.
:func:`restore_window` takes those paths from the sealed journal of a
snapshot, for a caller that needs the window without an undo.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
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
    from .record_undo import UndoWindowBusy, window
    from .undo_journal import load_sealed

    journal, why = load_sealed(snap_dir)
    if journal is None:
        yield why
        return
    try:
        with window(ws, _with_rows(ws, journal), _target(ws)):
            yield None
    except UndoWindowBusy as exc:
        yield f"another door holds a lock on what the rollback restores ({exc})"
