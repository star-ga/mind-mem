# Copyright 2026 STARGA, Inc.
"""What a dead apply left is settled before the next step reads or changes its proposal.

An apply that is killed leaves its records half landed and its undo journal in
``.mind-mem-wal/``. Up to 5.0.6 only the next successful apply and ``mm
wal-replay`` settled it: a second approval was refused because the new id was
taken, and a rejection said ``rejected`` while the text stayed active.

* :func:`settle_before_apply`: the first step of an apply, under its locks.
* :func:`reject_settled`: the one rejection: both apply locks, settle, read the
  proposal again, screen the reason, write the status.
* :func:`settle_at_start`: a server start settles a journal that is there. It
  never waits for a running apply.
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass, field
from typing import Any

from . import undo_journal
from .journal_check import why_refused
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger
from .path_redact import public_cause

_log = get_logger("apply_settle")
WAL_HINT = "see `mm wal-status`, then `mm wal-replay` or `mm wal-resolve`"


@dataclass(frozen=True)
class Settled:
    """What a settle did: the count, one note per undone journal, and why *proposal_id*'s journal is still pending."""

    count: int = 0
    notes: tuple[str, ...] = ()
    pending: str = ""


def _still_pending(ws: str, proposal_id: str) -> str:
    """The journal of *proposal_id* that no settle could close, by its snapshot or with why it is refused, or an empty text."""
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is not None and proposal_id and journal.header.get("proposal_id") == proposal_id:
            refused = why_refused(ws, journal)
            return f"journal {os.path.basename(path)}: {refused}" if refused else f"snapshot {journal.snap_id}"
    return ""


def _unreadable(ws: str) -> list[str]:
    """Journals with no readable header: nobody can say which proposal they belong to."""
    return [os.path.basename(path) for path in undo_journal.pending(ws) if undo_journal.load(path) is None]


def _settle(ws: str, proposal_id: str) -> Settled:
    """The caller holds both apply locks. Without a WAL folder nothing is pending, and none is made."""
    from .write_ahead_log import WAL

    if not os.path.isdir(os.path.join(os.path.realpath(ws), ".mind-mem-wal")):
        return Settled()
    wal = WAL(ws)
    count = wal.replay()
    return Settled(count, tuple(wal.notes), _still_pending(ws, proposal_id))


def settle_before_apply(ws: str, proposal_id: str) -> str | None:
    """Settle under the locks of the apply; a refusal when a dead apply of the same proposal could not be undone."""
    settled = _settle(ws, proposal_id)
    if settled.count:
        print(f"\n  WAL: Replayed {settled.count} pending entry(ies) from prior crash")
    if settled.pending:
        return f"An earlier apply of {proposal_id} ({settled.pending}) is not settled; {WAL_HINT}"
    return None


def settle_at_start(ws: str) -> None:
    """Settle the journals of a dead apply when a server starts; never raises, and never waits for a running apply."""
    from .apply_state import holding_apply_locks

    try:
        if not undo_journal.pending(ws):
            return
        with contextlib.redirect_stdout(io.StringIO()):  # stdout is the protocol of a stdio server
            settled = holding_apply_locks(lambda path: _settle(path, ""), refused=None, wait=0.0)(ws)
        if settled is None:
            _log.info("start_settle_skipped", reason="an apply holds the lock")
            return
        left = len(undo_journal.pending(ws))
        _log.warning("start_settled_dead_apply", settled=settled.count, notes=list(settled.notes), still_pending=left)
    except Exception as exc:  # the start goes on: each later door that needs the journal settles or refuses by itself
        _log.error("start_settle_failed", reason=public_cause(exc))


@dataclass(frozen=True)
class Rejection:
    """The result of one rejection: ``error`` is empty when the status was written."""

    error: str = ""
    detail: str = ""
    current_status: str = ""
    source_file: str = ""
    stored: str = ""
    findings: dict[str, Any] = field(default_factory=dict)
    settled: tuple[str, ...] = ()


BUSY = (
    "rejection refused: an apply holds the workspace or database lock, or the lock cannot be taken. "
    "No state change was committed. Try again when the apply is done."
)
NOT_WRITTEN = (
    "rejection failed: the proposal file refused the new status + rationale (a carriage return in the "
    "reason, lock contention or I/O error). Check stderr and retry. No state change was committed."
)


def reject_settled(ws: str, proposal_id: str, reason: str) -> Rejection:
    """Reject *proposal_id* under both apply locks, after what a dead apply left is settled."""
    with contextlib.redirect_stdout(io.StringIO()):  # the undo steps print; a stdio server speaks on stdout
        with contextlib.ExitStack() as held:
            try:
                hold_apply_locks(ws, held)
            except (LockTimeout, OSError) as exc:
                _log.warning("reject_lock_not_free", reason=public_cause(exc))
                return Rejection(error=BUSY)
            return _reject_locked(ws, proposal_id, reason)


def hold_apply_locks(ws: str, held: contextlib.ExitStack[bool | None]) -> None:
    """The workspace lock, and on Postgres the database lock. A file store is not started for it: reading the proposal does that."""
    from . import apply_state
    from .apply_engine import _get_workspace_lock_path, _store_for
    from .rollback_rows import APPLY_LOCK_WAIT, _database_apply_lock
    from .storage import _backend_name

    held.enter_context(FileLock(_get_workspace_lock_path(os.path.realpath(ws)), timeout=apply_state.ROLLBACK_LOCK_WAIT))
    if _backend_name(ws) == "postgres":
        held.enter_context(_database_apply_lock(_store_for(os.path.realpath(ws)), APPLY_LOCK_WAIT))


def _reject_locked(ws: str, proposal_id: str, reason: str) -> Rejection:
    from .apply_create import live_texts
    from .apply_engine import _mark_proposal_status, find_proposal
    from .compliance.reason_screen import LateRefusal, screen_reason
    from .live_changes import applied_and_not_undone, landed_changes
    from .proposal_ids import held_twice
    from .storage.corpus_files import starts_once

    settled = _settle(ws, proposal_id)
    if settled.pending:
        return Rejection(
            error=f"rejection refused: an earlier apply of this proposal ({settled.pending}) is not settled, so its text can"
            f" still be active; {WAL_HINT}. The proposal is unchanged.",
            settled=settled.notes,
        )
    store = _store_of(ws)  # it starts first: a failed encrypted start refuses before any read
    with starts_once(ws):
        proposal, source_file = find_proposal(ws, proposal_id)
    if not proposal or not source_file:
        return Rejection(error=f"proposal not found: {proposal_id}", settled=settled.notes)
    if twice := held_twice(proposal, proposal_id):
        return Rejection(error=f"rejection refused: {twice}", settled=settled.notes)
    status = str(proposal.get("Status", "")).strip().lower()
    if status in ("applied", "rolled_back"):
        error = f"cannot reject proposal in status '{status}'. Use rollback_proposal for applied proposals."
        return Rejection(error=error, current_status=status, settled=settled.notes)
    own, other = live_texts(store, proposal)
    if own:
        error = f"rejection refused: {', '.join(own)} is active with the text of this proposal, so an earlier apply landed it. Undo that"
        error += " apply (`mm wal-status`, or rollback_proposal), or delete the record, then reject again. The proposal is unchanged."
        return Rejection(error=error, settled=settled.notes)
    changed = landed_changes(ws, store, proposal)
    if changed and applied_and_not_undone(ws, proposal_id):
        error = f"rejection refused: an apply of this proposal was not undone, and the record still has its value: {', '.join(changed)}."
        error += " Correct the record with a new proposal, then reject this one again. The proposal is unchanged."
        return Rejection(error=error, settled=settled.notes)
    if damaged := _unreadable(ws):
        error = f"rejection refused: the undo journal {', '.join(damaged)} is unreadable, so it is not known what an earlier apply left;"
        return Rejection(error=f"{error} {WAL_HINT}. The proposal is unchanged.", settled=settled.notes)
    notes = settled.notes + tuple(f"{bid} stays active: its text is not the one of this proposal" for bid in other)
    notes += tuple(f"{what} has the value of this proposal, and no apply of it stands" for what in changed)
    late = LateRefusal()
    stored, refusal, findings = screen_reason(ws, reason, target="reject.reason", late=late)
    if refusal is not None:  # names detectors and a count, never the value
        return Rejection(error=refusal.key, detail=refusal.message, settled=settled.notes)
    if not _mark_proposal_status(source_file, proposal_id, "rejected", reason=stored):
        late.refused()
        return Rejection(error=NOT_WRITTEN, source_file=source_file, settled=notes)
    return Rejection(source_file=source_file, stored=stored, findings=findings or {}, settled=notes)


def _store_of(ws: str) -> Any:
    from .apply_engine import _store_for

    return _store_for(os.path.realpath(ws))
