# Copyright 2026 STARGA, Inc.
"""The undo of an operator rollback, and the retry or replay of a crashed one.

:func:`rollback_applied` runs all or none: when any record the apply wrote
changed since, it is refused and changes nothing. It reopens its journal
(``undo_pending``, with the ids that were ``done`` at its plan in the header)
before its first write, and appends a first-write marker immediately before
that write (:func:`mind_mem.undo_journal.mark_first_write`).

Up to 5.0.3 the retry (``mm apply-undo``) and the replay (``mm wal-replay``,
the next apply) of a reopened journal ran best effort. A crash after the
reopen and before any write, then a door write to one record, gave a
partial rollback sealed ``rolled_back`` while the moved record stayed live.

:func:`undo_crashed_rollback` plans all or none first; when that is not
refused it completes the rollback. When it is refused, best effort runs only
when both hold: the marker is in the journal, and a record that was not
``done`` at the rollback's plan is ``done`` now (a write of the rollback
landed). The marker alone is no proof: a crash between the marker and the
first replace (or before the Postgres commit) leaves it with no write. In
every other case the rollback is refused: its journal closes ``refused``,
the sealed state stays ``committed``, the receipt and the proposal do not
change, and the caller names the moved records.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from . import undo_journal
from ._fault_points import fire
from .observability import get_logger
from .record_undo import ALL_OR_NONE, BEST_EFFORT, UndoResult, UndoWindowBusy, undo_records
from .undo_journal import COMMITTED, UNDONE, Journal

_log = get_logger("rollback_undo")


def marker(path: str) -> Callable[[], None]:
    """The first-write callback of an undo of the rollback journal *path*."""
    return lambda: undo_journal.mark_first_write(path)


def _landed(journal: Journal, planned: UndoResult) -> bool:
    """Whether a write of the crashed rollback landed: its marker, and a record not ``done`` at its plan is ``done`` now."""
    return journal.first_write and bool(set(planned.done) - set(journal.header.get("done") or ()))


def undo_crashed_rollback(ws: str, path: str, journal: Journal, snap_dir: str) -> tuple[UndoResult | None, str]:
    """Undo a reopened rollback journal: ``(result, "")``, or ``(None, why)`` when it was refused and closed (nothing changed).

    Raises :class:`mind_mem.record_undo.UndoWindowBusy` as the undo does; the journal then stays pending.
    """
    from .apply_undo import _named, _undo

    planned = _undo(ws, journal, snap_dir, ALL_OR_NONE, "ROLLBACK", "rollback", first_write=marker(path))
    if not planned.refused:
        return planned, ""
    if _landed(journal, planned):  # a partial rollback is on disk: complete what it can, name the rest
        return _undo(ws, journal, snap_dir, BEST_EFFORT, "ROLLBACK", "rollback", first_write=marker(path)), ""
    undo_journal.close_rollback(path, snap_dir, "refused")
    snap = os.path.basename(os.path.normpath(snap_dir))
    moved = _named([f"{bid} ({reason})" for bid, reason in sorted(planned.kept.items())])
    _log.error("rollback_refused", snapshot=snap, moved=moved)  # every door that settles it names it too
    return None, (
        f"the rollback of {snap} was refused and nothing changed: records changed after the apply and no write of the"
        f" crashed rollback is shown to have landed, so they are kept: {moved}; the apply stays committed"
    )


def rollback_applied(ws: str, snap_dir: str, metadata: dict[str, Any]) -> str | None:
    """The operator rollback of the applied apply of *snap_dir*: ``None`` when done, else the refusal (nothing changed)."""
    from .apply_undo import _named, _scope, _target, _with_rows
    from .apply_writes import note_kept

    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is None:
        return why + "; restore by hand with store.restore under a RESTORE admission"
    if journal.status != COMMITTED:
        return f"the apply of this snapshot is {journal.status}, not committed; nothing to roll back"
    full = _with_rows(ws, journal)
    if not full.records:
        return "the apply changed no record, so a rollback would change nothing"
    base, opened = _scope(ws, snap_dir, "ROLLBACK", "rollback", metadata), []

    @contextmanager
    def scope(plan: UndoResult) -> Iterator[None]:
        with base(plan):
            opened.append(undo_journal.reopen(ws, journal, "rollback", plan.done))  # before the first write, fsynced
            fire("rollback_reopened")
            yield

    def first_write() -> None:
        for path in opened:
            undo_journal.mark_first_write(path)

    try:
        result = undo_records(ws, full, ALL_OR_NONE, target=_target(ws), scope=scope, first_write=first_write)
    except UndoWindowBusy as busy:
        for path in opened:  # nothing was written (the Postgres transaction runs first and rolled back)
            undo_journal.close_rollback(path, snap_dir, "refused")
        return f"no undo is pending and the apply stays committed, because {busy}; run the rollback again later"
    note_kept(result.kept)
    if result.refused:
        named = _named([f"{bid} ({reason})" for bid, reason in sorted(result.kept.items())])
        return f"records changed after this apply (later writes); a rollback would undo them: {named}"
    for path in opened:  # pending until rollback_finish has written the receipt and the proposal status
        undo_journal.set_status(path, UNDONE)
    return None
