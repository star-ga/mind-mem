# Copyright 2026 STARGA, Inc.
"""``restore_snapshot`` of an apply: it retries the pending undo of that apply (:mod:`mind_mem.apply_undo`), and nothing else.

A snapshot whose apply is committed, or that has no journal, is refused with the name of the door that does it.
"""

from __future__ import annotations

import os

from . import undo_journal
from .apply_undo import RestoreRefused, _journal_of, _target, retry_undo
from .undo_journal import COMMITTED


def restore_snapshot_journal(ws: str, snap_dir: str) -> None:
    """``restore_snapshot``, under both apply locks: retry a pending undo of *snap_dir*; otherwise refuse and name the door."""
    from .wal_resolve import _locked

    ok, why = _locked(ws, lambda: _restore_snapshot_locked(ws, snap_dir))
    if not ok:
        raise RestoreRefused(str(why))


def _restore_snapshot_locked(ws: str, snap_dir: str) -> None:
    snap_id = os.path.basename(os.path.normpath(snap_dir))
    if _journal_of(ws, snap_id) is not None:  # loaded after the locks are held: a second retry finds it closed
        ok, message = retry_undo(ws, snap_id)
        if not ok:
            raise RestoreRefused(message)
        return
    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is not None and journal.status == COMMITTED:
        raise RestoreRefused(f"the apply of {snap_id} is committed; undo it with rollback (all or nothing, per record)")
    if _target(ws) is not None:  # the snapshot of an apply holds no row there, so a rewind undoes nothing
        raise RestoreRefused(f"{why}; correct the records of {snap_id} with a new proposal, which keeps later writes")
    raise RestoreRefused(f"{why}; an explicit rewind (apply_engine.rewind_snapshot) also undoes each later write in the files it covers")
