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
(every row write and delete holds it shared). :func:`restore_ids` reads the
three id lists inside the window; on Postgres from the snapshot's rows.

A lock that is not free within ``ROLLBACK_LOCK_WAIT`` stops the restore
before it begins (:class:`RestoreWindowBusy`): up to the 5.0.4 review the
restore then ran without the window, and its record could miss a name. The
failed apply instead says loudly that nothing was restored, keeps the
snapshot and marks the receipt ``restore_pending`` and the proposal
``deferred`` (:func:`restore_not_run`); ``restore_snapshot`` of that
snapshot is the retry.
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


class RestoreWindowBusy(RuntimeError):
    """A failed apply's restore could not take its locks in time; nothing was restored and the snapshot is kept."""


@contextmanager
def failed_apply_window(ws: str) -> Iterator[None]:
    """In a failed apply: hold what its restore rewrites against every other door; outside an apply, nothing.

    Raises :class:`RestoreWindowBusy` when a lock is not free in time; the restore then does not run.
    """
    from .rollback_rows import _APPLY

    state = _APPLY.get()
    with ExitStack() as held:
        if state is not None:
            try:
                _hold(held, ws, state)
            except (LockTimeout, OSError) as exc:
                held.close()  # release what was taken; no restore runs without the window
                _log.error("failed_apply_restore_not_run", workspace=ws, reason=str(exc))
                raise RestoreWindowBusy(f"the restore could not take its locks ({exc})") from exc
        yield


def restore_not_run(snap_dir: str, receipt_path: str, source_file: str, proposal_id: str, busy: RestoreWindowBusy) -> str:
    """A failed apply whose restore did not run: mark the receipt and the proposal, keep the snapshot. Returns the reply."""
    from .apply_engine import update_receipt
    from .proposal_status import _mark_proposal_status

    update_receipt(receipt_path, [f"RESTORE NOT RUN: {busy}"], {}, "restore_pending")
    why = f"its failed apply's restore did not run; restore the kept snapshot {os.path.basename(snap_dir)}"
    marked = _mark_proposal_status(source_file, proposal_id, "deferred", reason=why)  # "staged" would let a second apply run over it
    return (
        f"Apply failed and its restore did NOT run: {busy}. The apply's writes are still in place; the snapshot"
        f" {snap_dir} is kept: run restore_snapshot on it to retry"
    ) + ("" if marked else "; the proposal status could not be set to deferred")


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
