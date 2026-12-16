# Copyright 2026 STARGA, Inc.
"""The four doors of the one undo: the failed apply, the busy retry, the crash replay and the operator rollback.

Each door loads the apply's undo journal (:mod:`mind_mem.undo_journal`, with
its Postgres rows from :mod:`mind_mem.undo_journal_pg`) and calls
:func:`mind_mem.record_undo.undo_records`. The order is always: window, plan,
RESTORE admission scope with the plan's ids, execute, close.

* :func:`mind_mem.failed_apply_undo.undo_failed_apply` (``best_effort``): an op, post-check or status
  write failed. When the undo cannot take its locks in time nothing is
  written: the journal stays ``undo_pending``, the receipt says
  ``restore_pending``, the proposal is ``deferred``, and the reply names
  ``mm apply-undo <workspace> <snapshot>`` and the automatic retry at the next apply.
* :func:`retry_undo` (``best_effort``): ``mm apply-undo`` and the next apply.
  A completed retry sets the receipt and the proposal to ``rolled_back``.
* :func:`replay_pending` (``best_effort``): a journal found ``running`` under
  the apply locks belongs to a dead apply. Its proposal status line is the
  commit point: ``applied`` seals the journal with no undo, any other value
  undoes the apply.
* :func:`mind_mem.rollback_undo.rollback_applied` (``all_or_none``): an operator rollback. If any
  record the apply wrote changed since, also to the same content, it is
  refused, names the records and changes nothing. It reopens its journal with
  the ``done`` ids of its plan and writes a first-write marker before its first
  write; the journal stays pending until :mod:`mind_mem.rollback_finish` has
  written the receipt and the proposal.
* The retry and the replay of a crashed rollback are not plain best effort:
  all or none first; best effort only when the marker is in the journal and
  a record not ``done`` at the rollback's plan is ``done`` now; otherwise the
  rollback is refused and closed with nothing changed
  (:mod:`mind_mem.rollback_undo`).

A journal closed as committed (the replay rule, :func:`_seal_committed`, or ``restore_snapshot``) first sets an
``in_progress`` receipt to ``applied`` (:mod:`mind_mem.receipt_complete`): the rollback that its reply names refuses
any other receipt state.

A close that could not write every record it names reports a failure: a
proposal status that did not persist keeps the journal pending (a retry
writes it); a proposal that is not on file closes the journal (no retry can
write it) and the reply names it once. Neither is ever reported as done.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from . import undo_journal
from .commit_point import APPLIED, UNKNOWN, commit_point
from .observability import get_logger
from .receipt_complete import complete_receipt, heal_one, rollback_advice, rollback_refusal
from .record_undo import BEST_EFFORT, UndoResult, UndoWindowBusy, undo_records
from .undo_finish import finish_undone
from .undo_journal import COMMITTED, RUNNING, UNDO_PENDING, UNDONE, Journal

_log = get_logger("apply_undo")
_MAX_NAMED = 20
#: The start of a replay note for a journal that closed with a failure (``mm wal-replay`` reports it, once).
FAILED = "FAILED: "


def _target(ws: str) -> Any:
    from .apply_engine import _store_for
    from .rollback_rows import _postgres_target

    return _postgres_target(_store_for(ws))


def _with_rows(ws: str, journal: Journal) -> Journal:
    """*journal* with its Postgres rows, when the workspace is on Postgres."""
    from .undo_journal_pg import rows

    target = _target(ws)
    if target is None or not journal.snap_id:
        return journal
    target._ensure_schema()
    with target._get_pool().connection() as conn:
        return undo_journal.with_rows(journal, rows(conn, target._schema, journal.snap_id))


def _named(ids: list[str]) -> str:
    return ", ".join(ids[:_MAX_NAMED]) + (f" and {len(ids) - _MAX_NAMED} more" if len(ids) > _MAX_NAMED else "")


def _scope(
    ws: str, snap_dir: str, action: str, actor: str, metadata: dict[str, Any] | None
) -> Callable[[UndoResult], AbstractContextManager[Any]]:
    """The RESTORE admission of an undo, opened with the plan (ids put back, ids removed, ids kept) before any write."""

    @contextmanager
    def scope(plan: UndoResult) -> Iterator[None]:
        from .admission import current_admission
        from .apply_engine import _id_digest, _snapshot_target_file
        from .enums import IngestTier
        from .governance_gate import get_gate

        active = current_admission()
        snap = os.path.basename(os.path.normpath(snap_dir))
        record = {
            "snapshot": snap,
            "reinstated_block_ids": list(plan.restored),
            "withdrawn_block_ids": list(plan.withdrawn),
            "kept_later_writes": sorted(plan.kept),
            "kept_reasons": plan.kept,
        }
        door = {"door": "apply_undo", "snapshot": snap, "reinstated_count": len(plan.restored), "withdrawn_count": len(plan.withdrawn)}
        door.update(
            withdrawn_digest=_id_digest(list(plan.withdrawn)),
            withdrawn_block_ids=list(plan.withdrawn)[:500],
            kept_later_writes=sorted(plan.kept)[:500],
        )
        with get_gate(ws).admit_batch(
            action=action,
            batch_id=f"{action.lower()}:{snap}",
            block_ids=plan.ids,
            content=json.dumps(record, sort_keys=True, default=str),
            tier=IngestTier.RESTAMP,
            actor=actor,
            target_file=_snapshot_target_file(ws, snap_dir),
            metadata={**door, **(metadata or {})},
            provenance=dict(active.provenance) if active is not None else None,
        ):
            yield

    return scope


def _undo(
    ws: str,
    journal: Journal,
    snap_dir: str,
    mode: str,
    action: str,
    actor: str,
    metadata: dict[str, Any] | None = None,
    first_write: Callable[[], None] | None = None,
) -> UndoResult:
    from .apply_writes import note_kept

    scope = _scope(ws, snap_dir, action, actor, metadata)
    result = undo_records(ws, _with_rows(ws, journal), mode, target=_target(ws), scope=scope, first_write=first_write)
    note_kept(result.kept)  # the failed apply's reply names them (apply_writes.with_kept_note)
    return result


def busy_reply(snap_dir: str, busy: Exception) -> str:
    snap = os.path.basename(os.path.normpath(snap_dir))
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(snap_dir))))  # <ws>/intelligence/applied/<snap>
    return (
        f"Apply failed and its undo did NOT run: {busy}. The apply's writes are still in place; the undo is pending and"
        f" runs at the next apply in this workspace, or now with `mm apply-undo {ws} {snap}`"
    )


def pg_status(ws: str, snap_dir: str, status: str) -> None:
    """On Postgres: the ``apply_status`` of the snapshots row of *snap_dir* (no-op on Markdown)."""
    from .undo_journal_pg import set_status

    target = _target(ws)
    if target is not None:
        set_status(target, os.path.basename(os.path.normpath(snap_dir)), status)


def _close(journal_path: str, snap_dir: str, status: str, **extra: Any) -> None:
    """``apply_status`` (Postgres), then the status line, then the seal: a journal is sealed after every write it records.

    A seal that cannot run (the snapshot folder is gone) raises: the journal stays pending and named, never closed."""
    pg_status(os.path.dirname(os.path.dirname(journal_path)), snap_dir, status)
    undo_journal.set_status(journal_path, status, **extra)
    if status in (UNDONE, COMMITTED):
        undo_journal.seal(journal_path, snap_dir)


def _snap_dir(ws: str, snap_id: str) -> str:
    return os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)


class RestoreRefused(ValueError):
    """``restore_snapshot`` refused: the snapshot records no pending undo (its apply is committed, or it has no journal)."""


def commit_apply(snap_dir: str) -> None:
    """At the commit point (the proposal's ``applied`` status line was written): journal ``committed``, sealed into the snapshot."""
    from .rollback_rows import _APPLY

    path = str((_APPLY.get() or {}).get("journal") or "")
    if path and os.path.isfile(path):
        _close(path, snap_dir, COMMITTED)


def restore_snapshot_journal(ws: str, snap_dir: str) -> None:
    """``restore_snapshot``, under both apply locks: retry a pending undo of *snap_dir*; otherwise refuse and name the door."""
    from .wal_resolve import _locked

    ok, why = _locked(ws, lambda: _restore_snapshot_locked(ws, snap_dir))
    if not ok:
        raise RestoreRefused(str(why))


def _restore_snapshot_locked(ws: str, snap_dir: str) -> None:
    snap_id = os.path.basename(os.path.normpath(snap_dir))
    if snap_id in undo_journal.held_snapshots(ws):  # loaded after the locks are held: a second retry finds it closed
        ok, message = retry_undo(ws, snap_id)
        if not ok:
            raise RestoreRefused(message)
        return
    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is not None and journal.status == COMMITTED:
        if why := complete_receipt(snap_dir):  # the rollback refuses an in_progress receipt: it is completed first
            raise RestoreRefused(f"the apply of {snap_id} is committed, but {why}; rollback refuses it until that is written")
        if refused := rollback_refusal(ws, snap_id):  # a reply names rollback only when it runs
            raise RestoreRefused(f"the apply of {snap_id} is committed; rollback refuses it: {refused}")
        raise RestoreRefused(f"the apply of {snap_id} is committed; undo it with rollback (all or nothing, per record)")
    if journal is not None:  # its undo or rollback completed: nothing is pending
        raise RestoreRefused(f"the journal of {snap_id} is closed with status {journal.status}; no undo is pending")
    raise RestoreRefused(f"{why}; for an explicit rewind of the whole snapshot call apply_engine.rewind_snapshot")


def _pending_of(ws: str, snap_id: str) -> tuple[str, Journal] | None:
    """The readable pending journal of *snap_id* (its whole id) with its path, or ``None``."""
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is not None and journal.snap_id == snap_id:
            return path, journal
    return None


def retry_undo(ws: str, snap_id: str) -> tuple[bool, str]:
    """``mm apply-undo <snap_id>``: settle the pending journal of a failed apply or a crashed rollback (the caller holds the apply locks).

    Every journal of *snap_id* in the WAL folder is settled here, whatever its status: ``undo_pending`` and ``running``
    (the close of a failed apply raised before its status line) are undone and closed, ``undone`` and ``committed`` are
    closed. "No pending undo" is said only when no journal of *snap_id* is pending."""
    found = _pending_of(ws, snap_id)
    if found is None:
        if snap_id in undo_journal.held_snapshots(ws):  # a pending journal named by its file whose header cannot be read
            return False, f"the undo journal of snapshot {snap_id} is unreadable; `mm wal-status {ws}` names it"
        written, why = heal_one(ws, snap_id)  # a sealed committed journal whose receipt never said applied
        if why:
            again = f"once that file can be read and written, `mm apply-undo {ws} {snap_id}` completes it"  # heal_one again
            return False, f"no pending undo for snapshot {snap_id}; {why}, so rollback refuses it until it reads applied; {again}"
        if written:
            advice = rollback_advice(ws, snap_id)
            return False, f"no pending undo for snapshot {snap_id}; its receipt was completed from its sealed journal ({advice})"
        return False, f"no pending undo for snapshot {snap_id}"
    path, journal = found
    if journal.status == UNDONE:
        return _finish(ws, path, journal, None)  # the undo ran; a write of its close (receipt, status, seal) did not
    if journal.status in (RUNNING, COMMITTED):
        return _settle_open(ws, path, journal)
    if journal.status != UNDO_PENDING:
        return False, f"the undo journal of {snap_id} has the status {journal.status}; `mm wal-status {ws}` names it"
    try:
        result, refused = _undo_pending(ws, path, journal, "apply_undo.retry")
    except UndoWindowBusy as busy:
        return False, f"the undo of {snap_id} is still pending: {busy}"
    if result is None:  # a crashed rollback refused and closed: nothing changed
        return False, refused
    return _finish(ws, path, journal, result)


def _settle_open(ws: str, path: str, journal: Journal) -> tuple[bool, str]:
    """A journal that never left ``running`` (or ``committed``, its seal not written): the replay's rule, by the operator's command.

    The proposal's status line decides, as in the replay (:func:`_replay_one`): ``applied`` closes the journal with no
    undo and is reported as a refusal (nothing was undone); anything else undoes the apply."""
    snap_id, notes = journal.snap_id, list[str]()
    committed = journal.status == COMMITTED or commit_point(journal.header)[0] == APPLIED
    why = _replay_one(ws, path, journal, notes)
    if why is not None:
        return False, why
    failed = [note[len(FAILED) :] for note in notes if note.startswith(FAILED)]
    if failed:
        return False, "; ".join(failed)
    if committed:
        # the receipt may be missing or a symlink: no completion can make rollback accept it
        return False, f"the apply of {snap_id} is committed; its journal is closed and nothing was undone ({rollback_advice(ws, snap_id)})"
    return True, "; ".join(notes)  # the finished close always adds its note: "undo of S done", and the kept records


def _finish(ws: str, path: str, journal: Journal, result: UndoResult | None) -> tuple[bool, str]:
    """:func:`finish_undone`; a raise keeps the journal pending and named (never sealed), and never blocks the other journals."""
    try:
        return finish_undone(ws, path, journal, result)
    except Exception as exc:  # each write before the close is repeatable: the next retry or replay completes it
        reason = f"{exc.__class__.__name__}: {exc}"
        _log.error("undo_journal_close_failed", journal=os.path.basename(path), reason=reason)
        if not os.path.isfile(path):  # the seal moved it: nothing is pending, the raise is reported once
            return False, f"the close of {journal.snap_id} raised after its journal was closed ({reason})"
        again = f"`mm apply-undo {ws} {journal.snap_id}` or `mm wal-replay {ws}`"  # both close it (retry_undo, _replay_one)
        return False, f"the close of {journal.snap_id} failed ({reason}); its journal stays pending: run {again} again"


def _undo_pending(ws: str, path: str, journal: Journal, actor: str) -> tuple[UndoResult | None, str]:
    """The undo of a pending journal: a crashed rollback by its rule (:mod:`mind_mem.rollback_undo`), else best effort."""
    from .rollback_undo import undo_crashed_rollback

    snap_dir = _snap_dir(ws, journal.snap_id)
    if journal.header.get("door") == "rollback":
        return undo_crashed_rollback(ws, path, journal, snap_dir)
    return _undo(ws, journal, snap_dir, BEST_EFFORT, "RESTORE", actor), ""


def _settled(path: str, finished: tuple[bool, str], notes: list[str]) -> str | None:
    """``None`` when the journal closed (its note goes to *notes*), else why it stays pending.

    A journal that closed with a failure (a proposal that is not on file) gets a :data:`FAILED` note: reported once."""
    ok, message = finished
    if ok:
        notes.append(message)
        return None
    if os.path.isfile(path):
        return message
    notes.append(FAILED + message)
    return None


def _seal_committed(ws: str, path: str, journal: Journal) -> str | None:
    """Close a committed journal into its snapshot: ``None``, or why it stays pending (one close that raises never blocks the others).

    Its receipt is completed first (``applied``): the rollback that a reply names refuses an ``in_progress`` receipt."""
    snap_dir = _snap_dir(ws, journal.snap_id)
    if why := complete_receipt(snap_dir) if os.path.isdir(snap_dir) else "":
        return why
    try:
        _close(path, snap_dir, COMMITTED)
    except Exception as exc:
        _log.error("undo_journal_close_failed", journal=os.path.basename(path), reason=f"{exc.__class__.__name__}: {exc}")
        return f"the close failed ({exc.__class__.__name__}: {exc})"
    return None


def _replay_one(ws: str, path: str, journal: Journal, notes: list[str]) -> str | None:
    """Settle one journal of a dead apply or a crashed rollback; ``None`` when settled, else why it stays pending."""
    if journal.header.get("ws") and os.path.realpath(str(journal.header["ws"])) != os.path.realpath(ws):
        return "journal of another workspace folder"
    if journal.status == UNDONE:  # its undo ran; a write of its close did not (a crash, or a close that raised)
        return _settled(path, _finish(ws, path, journal, None), notes)
    if journal.status == COMMITTED:
        return _seal_committed(ws, path, journal)
    point, why = commit_point(journal.header)
    if journal.status == RUNNING and point == APPLIED:
        return _seal_committed(ws, path, journal)
    if journal.status == RUNNING and point == UNKNOWN:
        return why  # kept pending, named; settle with mm wal-resolve --keep-live after a check
    try:
        result, refused = _undo_pending(ws, path, journal, "apply_undo.replay")
    except UndoWindowBusy as busy:
        undo_journal.set_status(path, UNDO_PENDING)
        return str(busy)
    except Exception as exc:  # one journal that cannot be undone is named and kept; it never blocks the others
        _log.error("undo_journal_failed", journal=os.path.basename(path), reason=f"{exc.__class__.__name__}: {exc}")
        if journal.status != UNDO_PENDING:
            undo_journal.set_status(path, UNDO_PENDING, reason=str(exc))
        return f"the undo failed ({exc.__class__.__name__}: {exc})"
    if result is None:  # a crashed rollback refused and closed: settled, and the reply names the moved records
        notes.append(FAILED + refused)
        return None
    return _settled(path, _finish(ws, path, journal, result), notes)  # the note names each record the undo kept


def replay_pending(ws: str, notes: list[str] | None = None) -> tuple[int, list[str]]:
    """Under the apply locks: settle every journal left by a dead apply. Returns ``(settled, still pending with why)``.

    *notes*, when given, gets one line per undone journal naming the records its undo kept.
    """
    notes = [] if notes is None else notes
    settled, pending = 0, []
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is None:
            pending.append(f"{os.path.basename(path)}: unreadable header")
            continue
        why = _replay_one(ws, path, journal, notes)
        if why is None:
            settled += 1
        else:
            pending.append(f"{journal.snap_id}: {why}")
    return settled, pending
