# Copyright 2026 STARGA, Inc.
"""The close of an undone pending journal: every record it names is written first, the journal is closed last.

A retry (``mm apply-undo``) and a replay (``mm wal-replay``, the next apply)
call :func:`finish_undone` after the undo ran. It returns ``(ok, message)``:

* a crashed operator rollback: :func:`mind_mem.rollback_finish.finish` writes
  the receipt and the proposal status, then closes the journal. ``False`` when
  either did not land; the journal then stays pending.
* a failed apply's pending undo: the proposal is set to ``rolled_back``, then
  the receipt, then the journal closes. A proposal status that does not
  persist leaves the journal ``undo_pending`` (not sealed) and the proposal
  ``deferred``; the next retry runs the undo again (a record already put back
  is ``done``, nothing is written) and completes it.
* a journal whose close raised after its ``undone`` status line (the seal
  failed): the retry and the replay close it again; a proposal not on file,
  noted on that line, is named again. Before, ``mm apply-undo`` refused it.
* a crashed apply's journal (``running``, the undo ran in the replay): the
  receipt says ``rolled_back``, then the journal closes (an op or status failure whose close raised is labelled
  "failed apply undone before its close raised": its receipt said ``rolled_back`` already); the proposal keeps
  its status (a dead apply never left ``staged``; a failed apply whose
  receipt write raised has ``rolled_back`` already). Up to 5.0.4 it only
  closed, and the receipt said ``in_progress`` for good.
* a failed apply's journal that never left ``running`` (the close that marks it
  ``undo_pending`` or ``undone`` raised): its proposal reads ``deferred`` or
  ``rolled_back``, which a dead apply never writes, so the close is the retry's
  (the proposal is set to ``rolled_back`` once). ``mm apply-undo`` settles it.

A journal whose snapshot folder is gone is never sealed or reported closed:
nothing is written, the result is ``(False, why)`` naming the snapshot, and
the journal stays pending. A receipt that is gone after an op ran is named
like a proposal that is not on file (no retry can write it).

A proposal that is not on file, or none named, is one rule at both doors
(:func:`mind_mem.rollback_finish.mark_rolled_back`): no retry can write its
status, so the journal closes and the result is ``(False, why)`` naming it.

Before this close returned its result, the reply said done, ``mm
apply-undo`` exited 0 and the journal was sealed while the proposal still said
``deferred`` (or the rollback's receipt and proposal were not written).
"""

from __future__ import annotations

import os
from typing import Any

from .rollback_finish import LOST, MISSING, WRITTEN, mark_rolled_back
from .undo_journal import UNDO_PENDING, UNDONE, Journal


def _rollback(ws: str, path: str, journal: Journal, snap_dir: str, named: str) -> tuple[bool, str]:
    from . import undo_journal
    from .rollback_finish import AFTER_CRASH, finish

    undo_journal.set_status(
        path, UNDONE
    )  # the undo ran (a retry writes the line again); finish writes receipt and proposal, then closes it
    finished, why = finish(ws, snap_dir, AFTER_CRASH + named)
    if not finished:
        if not os.path.isfile(path):  # closed: the receipt is gone or the proposal is not on file; no retry writes it
            return False, f"the rollback of {journal.snap_id} completed{named}, but {why}"
        retry = f"`mm apply-undo {ws} {journal.snap_id}` or `mm wal-replay {ws}`"
        return False, f"the undo of the rollback of {journal.snap_id} ran{named}; {why}, so its journal stays pending: run {retry} again"
    return True, f"rollback of {journal.snap_id} completed{named}"


def _undo_noted(receipt: str) -> bool:
    """The receipt has its ``UNDO COMPLETED`` line already: a close that raised after it is retried, not written twice."""
    with open(receipt, encoding="utf-8") as handle:
        return any(_UNDO_NOTE in line for line in handle)


_UNDO_NOTE = "UNDO COMPLETED ("


def _failed_apply(journal: Journal) -> bool:
    """A ``running`` journal whose apply failed (a close raised): its proposal reads ``deferred`` or ``rolled_back``.

    A dead apply never wrote either, so its proposal still reads ``staged``."""
    from .commit_point import proposal_status

    return proposal_status(journal.header)[0] in ("deferred", "rolled_back")


def _open_apply(snap_dir: str) -> str:
    """The label of a ``running`` journal whose proposal reads ``staged``: a failed apply whose close raised, or a dead apply.

    A failed apply writes its receipt ``rolled_back`` before its close; a dead apply never wrote that word."""
    from .apply_engine import _receipt_result

    if _receipt_result(os.path.join(snap_dir, "APPLY_RECEIPT.md")) == "rolled_back":
        return "failed apply undone before its close raised"
    return "crashed apply undone by replay"


def _wrote(journal: Journal, result: Any) -> bool:
    """The apply wrote a record (an op ran, so its receipt was written first); a precondition failure has none."""
    return bool(journal.records or journal.created_files or result.ids or result.done or result.kept)


def _snapshot_gone(ws: str, snap_id: str, snap_dir: str, named: str, name: str) -> str:
    again = f"`mm apply-undo {ws} {snap_id}`"
    keep = f"`mm wal-resolve {ws} {name} --keep-live`"
    return (
        f"the undo of {snap_id} ran{named}, but the snapshot folder of {snap_id} is missing ({snap_dir}), so its journal"
        f" is not sealed and stays pending: put the folder back and run {again} again, or close the journal with {keep}"
    )


def finish_undone(ws: str, path: str, journal: Journal, result: Any) -> tuple[bool, str]:
    """Close one undone pending journal: ``(True, message)``, or ``(False, why it stays pending)`` with nothing sealed."""
    from .apply_engine import update_receipt
    from .apply_undo import _close, _named, _snap_dir

    snap_dir = _snap_dir(ws, journal.snap_id)
    kept = sorted(result.kept) if result is not None else []
    named = f"; kept, because another writer wrote them: {_named(kept)}" if kept else ""
    if not os.path.isdir(snap_dir):  # nothing is written: a journal is sealed into its snapshot, so it stays pending
        return False, _snapshot_gone(ws, journal.snap_id, snap_dir, named, os.path.basename(path))
    if journal.header.get("door") == "rollback":
        return _rollback(ws, path, journal, snap_dir, named)
    state, lost = (MISSING, journal.failed) if journal.failed else (WRITTEN, "")  # a failed note is on an ``undone`` line only
    if result is not None:  # the undo ran now, from a ``running`` or ``undo_pending`` journal; ``undone`` is closed with no result
        failed = journal.status == UNDO_PENDING or _failed_apply(journal)
        why = "failed apply undone by retry" if failed else _open_apply(snap_dir)
        if failed:  # a dead apply's proposal never left its status (staged)
            state, lost = mark_rolled_back(ws, str(journal.header.get("proposal_id") or ""), why)
        if state == LOST:
            retry = f"`mm apply-undo {ws} {journal.snap_id}`"
            stays = f"the undo stays pending and its journal open: run {retry} again"
            return False, f"the undo of {journal.snap_id} ran{named}, but {lost}; {stays}"
        receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
        if not os.path.isfile(receipt) and _wrote(journal, result):  # an op ran after its receipt was written: it is gone
            gone = f"its receipt {receipt} is missing, so no undo record was appended"
            state, lost = MISSING, f"{lost}; {gone}" if lost else gone
        elif os.path.isfile(receipt) and not _undo_noted(receipt):  # a raise leaves the journal open: a retry writes it once
            lines = [f"{_UNDO_NOTE}{why}): {len(result.ids)} record(s){named}"]
            update_receipt(receipt, lines + ([f"PROPOSAL STATUS NOT WRITTEN: {lost}"] if lost else []), {}, "rolled_back")
    _close(path, snap_dir, UNDONE, **({"failed": lost} if state == MISSING else {}))  # last; a retry after a raise names it again
    if state == MISSING:
        return False, f"the undo of {journal.snap_id} ran{named} and its journal is closed, but {lost}"
    return True, f"undo of {journal.snap_id} done{named}"
