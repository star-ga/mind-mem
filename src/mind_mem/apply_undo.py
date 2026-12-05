# Copyright 2026 STARGA, Inc.
"""The four doors of the one undo: the failed apply, the busy retry, the crash replay and the operator rollback.

Each door loads the apply's undo journal (:mod:`mind_mem.undo_journal`, with
its Postgres rows from :mod:`mind_mem.undo_journal_pg`) and calls
:func:`mind_mem.record_undo.undo_records`. The order is always: window, plan,
RESTORE admission scope with the plan's ids, execute, close.

* :func:`undo_failed_apply` (``best_effort``): an op, post-check or status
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
* :func:`rollback_applied` (``all_or_none``): an operator rollback. If any
  record the apply wrote changed since, also to the same content, it is
  refused, names the records and changes nothing.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from . import undo_journal
from .observability import get_logger
from .record_undo import ALL_OR_NONE, BEST_EFFORT, UndoResult, UndoWindowBusy, undo_records
from .undo_journal import COMMITTED, RUNNING, UNDO_PENDING, UNDONE, Journal

_log = get_logger("apply_undo")
_MAX_NAMED = 20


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
    ws: str, journal: Journal, snap_dir: str, mode: str, action: str, actor: str, metadata: dict[str, Any] | None = None
) -> UndoResult:
    from .apply_writes import note_kept

    result = undo_records(ws, _with_rows(ws, journal), mode, target=_target(ws), scope=_scope(ws, snap_dir, action, actor, metadata))
    note_kept(result.kept)  # the failed apply's reply names them (apply_writes.with_kept_note)
    return result


def busy_reply(snap_dir: str, busy: Exception) -> str:
    snap = os.path.basename(os.path.normpath(snap_dir))
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(snap_dir))))  # <ws>/intelligence/applied/<snap>
    return (
        f"Apply failed and its undo did NOT run: {busy}. The apply's writes are still in place; the undo is pending and"
        f" runs at the next apply in this workspace, or now with `mm apply-undo {ws} {snap}`"
    )


def _close(journal_path: str, snap_dir: str, status: str) -> None:
    from .undo_journal_pg import set_status

    undo_journal.set_status(journal_path, status)
    target = _target(os.path.dirname(os.path.dirname(journal_path)))
    if target is not None:
        set_status(target, os.path.basename(os.path.normpath(snap_dir)), status)
    if status in (UNDONE, COMMITTED) and os.path.isdir(snap_dir):
        undo_journal.seal(journal_path, snap_dir)


class RestoreRefused(ValueError):
    """``restore_snapshot`` refused: the snapshot records no pending undo (its apply is committed, or it has no journal)."""


def commit_apply(snap_dir: str) -> None:
    """At the commit point (the proposal's ``applied`` status line was written): journal ``committed``, sealed into the snapshot."""
    from .rollback_rows import _APPLY

    path = str((_APPLY.get() or {}).get("journal") or "")
    if path and os.path.isfile(path):
        _close(path, snap_dir, COMMITTED)


def restore_snapshot_journal(ws: str, snap_dir: str) -> None:
    """``restore_snapshot``: retry a pending undo of *snap_dir*; otherwise refuse and name the right door."""
    snap_id = os.path.basename(os.path.normpath(snap_dir))
    if _journal_of(ws, snap_id) is not None:
        ok, message = retry_undo(ws, snap_id)
        if not ok:
            raise RestoreRefused(message)
        return
    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is not None and journal.status == COMMITTED:
        raise RestoreRefused(f"the apply of {snap_id} is committed; undo it with rollback (all or nothing, per record)")
    raise RestoreRefused(f"{why}; for an explicit rewind of the whole snapshot call apply_engine.rewind_snapshot")


def undo_failed_apply(
    ws: str, snap_dir: str, receipt_path: str | None, report: list[str], delta: dict[str, Any], message: str
) -> tuple[bool, str]:
    """Undo the running apply after a failure: ``(True, message)``, or ``(False, busy reply)`` when the undo stays pending."""
    from .apply_engine import update_receipt
    from .proposal_status import _mark_proposal_status
    from .rollback_rows import _APPLY

    state = _APPLY.get() or {}
    path = str(state.get("journal") or "")
    journal = undo_journal.load(path) if path else None
    if journal is None:
        return True, message
    try:
        _undo(ws, journal, snap_dir, BEST_EFFORT, "RESTORE", "apply_engine")
    except UndoWindowBusy as busy:
        _close(path, snap_dir, UNDO_PENDING)
        if receipt_path:
            update_receipt(receipt_path, [f"RESTORE NOT RUN: {busy}"], delta, "restore_pending")
        why = f"its failed apply's undo is pending; run mm apply-undo <workspace> {os.path.basename(snap_dir)}"
        _mark_proposal_status(str(state.get("source_file") or ""), str(state.get("proposal_id") or ""), "deferred", reason=why)
        return False, busy_reply(snap_dir, busy)
    _close(path, snap_dir, UNDONE)
    if receipt_path:
        update_receipt(receipt_path, report, delta, "rolled_back")
    return True, message


def _journal_of(ws: str, snap_id: str) -> str | None:
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is not None and journal.snap_id == snap_id:
            return path
    return None


def retry_undo(ws: str, snap_id: str) -> tuple[bool, str]:
    """``mm apply-undo <snap_id>``: retry the pending undo of a failed apply (the caller holds the apply locks)."""
    from .apply_engine import update_receipt
    from .proposal_status import _mark_proposal_status

    path = _journal_of(ws, snap_id)
    journal = undo_journal.load(path) if path else None
    if journal is None or journal.status != UNDO_PENDING:
        return False, f"no pending undo for snapshot {snap_id}"
    snap_dir = os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)
    try:
        result = _undo(ws, journal, snap_dir, BEST_EFFORT, "RESTORE", "apply_undo.retry")
    except UndoWindowBusy as busy:
        return False, f"the undo of {snap_id} is still pending: {busy}"
    assert path is not None
    _close(path, snap_dir, UNDONE)
    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if os.path.isfile(receipt):
        update_receipt(receipt, [f"UNDO RETRIED: {len(result.ids)} record(s)"], {}, "rolled_back")
    header = journal.header
    if header.get("source_file") and header.get("proposal_id"):
        _mark_proposal_status(str(header["source_file"]), str(header["proposal_id"]), "rolled_back", reason="failed apply undone by retry")
    kept = sorted(result.kept)
    return True, f"undo of {snap_id} done" + (f"; kept, because another writer wrote them: {_named(kept)}" if kept else "")


def _proposal_applied(header: dict[str, Any]) -> bool:
    """The commit point: the proposal's ``Status: applied`` line in its source file."""
    from .block_parser import get_by_id, parse_file

    source, pid = str(header.get("source_file") or ""), str(header.get("proposal_id") or "")
    if not source or not pid or not os.path.isfile(source):
        return False
    block = get_by_id(parse_file(source), pid)
    return block is not None and str(block.get("Status", "")).strip() == "applied"


def replay_pending(ws: str) -> tuple[int, list[str]]:
    """Under the apply locks: settle every journal left by a dead apply. Returns ``(settled, still pending with why)``."""
    settled, pending = 0, []
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is None:
            pending.append(f"{os.path.basename(path)}: unreadable header")
            continue
        snap_dir = os.path.join(os.path.realpath(ws), "intelligence", "applied", journal.snap_id)
        if journal.header.get("ws") and os.path.realpath(str(journal.header["ws"])) != os.path.realpath(ws):
            pending.append(f"{journal.snap_id}: journal of another workspace folder")
            continue
        if journal.status in (COMMITTED, UNDONE) or (journal.status == RUNNING and _proposal_applied(journal.header)):
            _close(path, snap_dir, COMMITTED if journal.status != UNDONE else UNDONE)
            settled += 1
            continue
        try:
            _undo(ws, journal, snap_dir, BEST_EFFORT, "RESTORE", "apply_undo.replay")
        except UndoWindowBusy as busy:
            undo_journal.set_status(path, UNDO_PENDING)
            pending.append(f"{journal.snap_id}: {busy}")
            continue
        _close(path, snap_dir, UNDONE)
        settled += 1
    return settled, pending


def rollback_applied(ws: str, snap_dir: str, metadata: dict[str, Any]) -> str | None:
    """The operator rollback of the applied apply of *snap_dir*: ``None`` when done, else the refusal (nothing changed)."""
    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is None:
        return why + "; restore by hand with store.restore under a RESTORE admission"
    if journal.status != COMMITTED:
        return f"the apply of this snapshot is {journal.status}, not committed; nothing to roll back"
    journal = _with_rows(ws, journal)
    if not journal.records:
        return "the apply changed no record, so a rollback would change nothing"
    try:
        result = _undo(ws, journal, snap_dir, ALL_OR_NONE, "ROLLBACK", "rollback", metadata)
    except UndoWindowBusy as busy:
        return f"another door holds a lock on what the rollback restores ({busy})"
    if result.refused:
        named = _named([f"{bid} ({reason})" for bid, reason in sorted(result.kept.items())])
        return f"records changed after this apply (later writes); a rollback would undo them: {named}"
    undo_journal.mark_sealed(snap_dir, "rolled_back")
    return None
