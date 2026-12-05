# Copyright 2026 STARGA, Inc.
"""The RESTORE record of a failed apply names what its restore does, read under the locks the restore holds.

Up to the 5.0.4 review two parts of that record were wrong:

* It read the records another door wrote after the apply (``kept_later_writes``)
  before the restore, with no lock held between the read and the restore. A
  write that landed in between was kept and named in the reply, but the
  record named nothing.
* On Postgres it read the withdrawn and reinstated ids from files, so it
  named no withdrawn row and a reinstated count of 0, while the restore
  removed the rows the apply created and put back the rows it rewrote. It
  now names both: the rows put back from the snapshot and the rows removed.

:func:`failed_apply_window` is entered before the read and left after the
restore. On Markdown it holds the file lock of every file whose records the
apply wrote (the lock each door's write of that file takes); the restore
inside it takes those locks through :func:`file_lock`, which does not wait
for a lock the window holds. On Postgres it holds the write gate alone
(every row write and delete holds it shared). A lock that is not free within
``ROLLBACK_LOCK_WAIT`` is logged and the restore runs without the window: it
still checks each record under its own lock, so no later write is lost, but
the record can then miss a name. :func:`restore_ids` reads the three id
lists inside the window; on Postgres from the snapshot's rows.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger

_log = get_logger("apply_restore_record")
#: Real paths whose file lock the failed apply's restore window holds.
_HELD: ContextVar[frozenset[str]] = ContextVar("mind_mem_restore_held", default=frozenset())


def file_lock(path: str) -> AbstractContextManager[Any]:
    """``FileLock(path)``, or nothing when the restore window of this failed apply holds that lock already."""
    return nullcontext() if os.path.realpath(path) in _HELD.get() else FileLock(path)


def _hold(held: ExitStack, ws: str, state: dict[str, Any]) -> None:
    from .apply_state import ROLLBACK_LOCK_WAIT, _reader
    from .rollback_window import _write_gate

    reader, postgres = _reader(ws)
    if postgres:
        held.enter_context(_write_gate(reader, ROLLBACK_LOCK_WAIT))
        return
    paths = sorted({where for where, _bid in state.get("wrote", {}) if where})
    for path in paths:
        held.enter_context(FileLock(path, timeout=ROLLBACK_LOCK_WAIT))
    token = _HELD.set(frozenset(paths))
    held.callback(_HELD.reset, token)


@contextmanager
def failed_apply_window(ws: str) -> Iterator[None]:
    """In a failed apply: hold what its restore rewrites against every other door; outside an apply, nothing."""
    from .rollback_rows import _APPLY

    state = _APPLY.get()
    with ExitStack() as held:
        if state is not None:
            try:
                _hold(held, ws, state)
            except (LockTimeout, OSError) as exc:
                held.close()  # release what was taken; the restore checks each record under its own lock
                _log.warning("failed_apply_restore_unlocked", workspace=ws, reason=str(exc))
        yield


def _snapshot_row_ids(target: Any, snap_dir: str) -> set[str]:
    from .block_store import snap_id_from_dir
    from .block_store_postgres import _sql

    sql = _sql(target._schema, "SELECT block_id FROM {s}.snapshot_blocks WHERE snap_id = %s")
    with target._get_pool().connection() as conn:
        return {str(row[0]) for row in conn.execute(sql, (snap_id_from_dir(snap_dir),)).fetchall()}


def restore_ids(ws: str, snap_dir: str, files: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """``(reinstated, withdrawn, kept later writes)`` of a restore, read before it (inside :func:`failed_apply_window`).

    Reinstated ids are recoverable from the snapshot the manifest digest names;
    withdrawn ids are recoverable from nothing once the restore lands, so they
    are the half the record has to spell out.
    """
    from .apply_engine import _block_ids_in_snapshot, _live_block_ids, _store_for
    from .apply_writes import later_writes
    from .record_restore import withdrawn_by_restore
    from .rollback_rows import _postgres_target, apply_written_ids

    written = apply_written_ids()
    kept = later_writes(ws, written)  # in a failed apply: its records another door wrote after it; they stay
    target = _postgres_target(_store_for(ws))
    if target is not None and written is not None:  # the restore touches only the rows the apply wrote and no door wrote later
        own, in_snapshot = set(written) - set(kept), _snapshot_row_ids(target, snap_dir)
        return sorted(own & in_snapshot), sorted(own - in_snapshot), kept  # put back from the snapshot / created, so removed
    reinstated = _block_ids_in_snapshot(snap_dir, list(files))
    return reinstated, withdrawn_by_restore(_live_block_ids(ws), reinstated), kept
