# Copyright 2026 STARGA, Inc.
"""The failed apply door of the undo: an op, post-check or status write failed, and the running apply is undone.

:func:`undo_failed_apply` returns ``(True, message)`` only when every step
wrote: the undo, the proposal status (when one is given), the receipt and the
close of the journal (its seal into the snapshot folder). Otherwise it
returns ``(False, reply)``; the reply names what did not complete and
``mm apply-undo <workspace> <snapshot>``, and the journal stays pending.

The rollback belief update of a post-check failure is written here, once,
with the ``rolled_back`` status it records: a busy undo or a status that did
not persist writes none (the retry writes it, through
:func:`mind_mem.rollback_finish.mark_rolled_back`). Before, the door wrote it
when the undo reported done, so a close that failed lost it.
"""

from __future__ import annotations

import os
from typing import Any

from . import undo_journal
from .observability import get_logger
from .record_undo import BEST_EFFORT, UndoWindowBusy
from .undo_journal import UNDO_PENDING, UNDONE

_log = get_logger("apply_undo")


def _status_lost(pid: str, source: str, status: str, reason: str) -> str:
    """Set the running apply's proposal (*pid* in *source*) to *status*: ``""``, or the reply note when it did not persist."""
    from . import proposal_status

    if proposal_status._mark_proposal_status(source, pid, status, reason=reason):
        return ""
    return f"; the proposal status {status} of {pid} was not written"


def _held(path: str, snap_dir: str) -> str:
    """Mark the journal ``undo_pending``: ``""``, or the reply note when that write raised.

    The journal then stays ``running``; ``mm apply-undo`` settles it too."""
    from . import apply_undo as au

    try:
        au._close(path, snap_dir, UNDO_PENDING)
    except Exception as exc:  # the apply's reply still names the undo; it never turns into a raise
        reason = f"{exc.__class__.__name__}: {exc}"
        _log.error("undo_journal_close_failed", journal=os.path.basename(path), reason=reason)
        return f"; marking its undo journal pending failed ({reason}); it stays running"
    return ""


def _no_journal(ws: str, snap_dir: str, receipt_path: str | None, delta: dict[str, Any], path: str) -> str:
    """An empty or unreadable undo journal: nothing can be undone. The receipt says so; the reply names the journal."""
    from .apply_engine import update_receipt

    what = f"its undo journal {os.path.basename(path)} is empty or unreadable" if path else "it has no undo journal"
    if receipt_path:
        update_receipt(receipt_path, [f"RESTORE NOT RUN: {what}"], delta, "restore_pending")
    named = f"`mm wal-status {ws}` names it; " if path else ""  # with no journal there is nothing for wal-status to name
    settle = f"{named}check the records against snapshot {snap_dir}"
    return f"Apply failed and its undo did NOT run: {what}, so the apply's writes are still in place; {settle}"


def undo_failed_apply(
    ws: str,
    snap_dir: str,
    receipt_path: str | None,
    report: list[str],
    delta: dict[str, Any],
    message: str,
    final_status: str = "",
) -> tuple[bool, str]:
    """Undo the running apply after a failure: ``(True, message)``, or ``(False, reply)`` when the undo did not complete.

    *final_status*, the proposal status, when given, is written first, then the receipt, then the journal closes; when it
    does not persist the journal stays ``undo_pending`` and the reply names ``mm apply-undo``, which completes it."""
    from . import apply_undo as au
    from .apply_engine import update_receipt
    from .rollback_rows import _APPLY

    state = _APPLY.get() or {}
    path = str(state.get("journal") or "")
    pid, source = str(state.get("proposal_id") or ""), str(state.get("source_file") or "")
    journal = undo_journal.load(path)  # None for no path too
    if journal is None:  # the undo cannot run: never reported as done
        return False, _no_journal(ws, snap_dir, receipt_path, delta, path)
    try:
        au._undo(ws, journal, snap_dir, BEST_EFFORT, "RESTORE", "apply_engine")
    except UndoWindowBusy as busy:
        held = _held(path, snap_dir)
        if receipt_path:
            update_receipt(receipt_path, [f"RESTORE NOT RUN: {busy}"], delta, "restore_pending")
        why = f"its failed apply's undo is pending; run mm apply-undo <workspace> {os.path.basename(snap_dir)}"
        return False, au.busy_reply(snap_dir, busy) + held + _status_lost(pid, source, "deferred", why)
    lost = _status_lost(pid, source, final_status, "") if final_status else ""
    if final_status == "rolled_back" and not lost:  # once, with the status it records: a retry never writes it again
        _rollback_belief(ws, pid)
    if lost:  # the receipt says what is true: the records are put back, the proposal status is not
        if receipt_path:
            update_receipt(receipt_path, [*report, f"PROPOSAL STATUS NOT WRITTEN: {final_status}"], delta, "undo_pending")
        held = _held(path, snap_dir)
        retry = f"`mm apply-undo {ws} {os.path.basename(os.path.normpath(snap_dir))}`"
        if held:  # the journal still reads running: the retry closes it, and the proposal keeps the status it reads now
            return False, f"{message}{lost}{held}; the undo journal stays open until {retry} closes it"
        return False, f"{message}{lost}; the undo journal stays pending until {retry} completes it"
    if receipt_path:  # every record the journal names is written before it closes
        update_receipt(receipt_path, report, delta, "rolled_back")
    try:
        au._close(path, snap_dir, UNDONE)
    except Exception as exc:  # the undo ran; the journal stays pending and named until a retry closes it
        reason = f"{exc.__class__.__name__}: {exc}"
        _log.error("undo_journal_close_failed", journal=os.path.basename(path), reason=reason)
        again = f"`mm apply-undo {ws} {os.path.basename(os.path.normpath(snap_dir))}` or `mm wal-replay {ws}`"
        return False, f"{message}; the close of its undo journal failed ({reason}); it stays pending: run {again}"
    return True, message


def _rollback_belief(ws: str, proposal_id: str) -> None:
    from .apply_engine import _record_belief_update, find_proposal

    proposal = find_proposal(ws, proposal_id)[0]  # (None, None) for an id that is on file nowhere, an empty one too
    _record_belief_update(ws, str((proposal or {}).get("TargetBlock", "")), 0.0, "rollback")
