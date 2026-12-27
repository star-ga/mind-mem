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
* :func:`mind_mem.apply_rollback.rollback_applied` (``all_or_none``): an operator rollback. If any
  record the apply wrote changed since, also to the same content, it is
  refused, names the records and changes nothing. Its journal stays pending
  until :mod:`mind_mem.rollback_finish` has written the receipt and the proposal.

``restore_snapshot`` retries a pending undo through :mod:`mind_mem.apply_restore`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from . import undo_journal
from ._fault_points import fire
from .admission import GovernanceBypassError, current_admission
from .journal_check import close_hint, why_refused
from .landed_text import note_settled
from .observability import get_logger
from .path_redact import public_cause
from .record_undo import BEST_EFFORT, UndoResult, UndoWindowBusy, undo_records
from .undo_journal import COMMITTED, RUNNING, UNDO_PENDING, UNDONE, Journal, Record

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
    from .apply_writes import digest_of, note_kept

    if refused := why_refused(ws, journal):
        raise UndoWindowBusy(f"{refused}; {close_hint(journal.path)}")
    full, base = _with_rows(ws, journal), _scope(ws, snap_dir, action, actor, metadata)

    @contextmanager
    def scope(plan: UndoResult) -> Iterator[None]:
        with base(plan):
            if journal.status == UNDO_PENDING:  # an undo that ran before and ended before its record: what it put back is named now
                note_settled(ws, [(r.where, r.block_id, digest_of(r.block_id, r.before), None) for r in _records(full, plan.done)])
            yield

    result = undo_records(ws, full, mode, target=_target(ws), scope=scope)
    note_kept(result.kept)  # the failed apply's reply names them (apply_writes.with_kept_note)
    return result


def _records(journal: Journal, ids: Iterable[str]) -> list[Record]:
    """The Markdown records of *journal* under *ids*."""
    wanted = set(ids)
    return [rec for rec in journal.records.values() if rec.where and rec.block_id in wanted]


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
        if status == UNDONE or current_admission() is None:  # a commit inside its scope is shelved when the scope has closed
            undo_journal.shelve(journal_path, snap_dir)


def _snap_dir(ws: str, snap_id: str) -> str:
    return os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)


def _finish(ws: str, path: str, journal: Journal, result: UndoResult | None) -> str:
    """The one close step of an undone pending journal: receipt and proposal ``rolled_back`` first, the journal last.

    The proposal of a crashed apply (journal ``running``) stays staged: only its receipt says that it was undone."""
    from .apply_engine import update_receipt
    from .proposal_status import _mark_proposal_status
    from .rollback_finish import AFTER_CRASH, finish

    snap_dir = _snap_dir(ws, journal.snap_id)
    kept = sorted(result.kept) if result is not None else []
    named = f"; kept, because another writer wrote them: {_named(kept)}" if kept else ""
    if journal.header.get("door") == "rollback":
        if journal.status != UNDONE:
            undo_journal.set_status(path, UNDONE)  # the undo ran; finish writes receipt and proposal, then closes it
        given = str(journal.header.get("reason") or "").strip()
        ok = finish(ws, snap_dir, AFTER_CRASH + named + (f"\nThe reason given: {given}" if given else ""))
        return f"rollback of {journal.snap_id} completed{named}" + ("" if ok else "; its receipt or proposal is not written yet")
    retried = journal.status == UNDO_PENDING
    why = "failed apply undone by retry" if retried else "the apply ended before its commit"
    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if result is not None and os.path.isfile(receipt):
        update_receipt(receipt, [f"UNDO COMPLETED ({why}): {len(result.ids)} record(s){named}"], {}, "rolled_back")
    if retried and result is not None:
        header = journal.header
        if header.get("source_file") and header.get("proposal_id"):
            if not _mark_proposal_status(str(header["source_file"]), str(header["proposal_id"]), "rolled_back", reason=why):
                named += "; the status of its proposal is not written"
    _close(path, snap_dir, UNDONE)
    return f"undo of {journal.snap_id} done{named}"


class RestoreRefused(ValueError):
    """``restore_snapshot`` refused: the snapshot records no pending undo (its apply is committed, or it has no journal)."""


def commit_apply(snap_dir: str) -> None:
    """At the commit point (the proposal's ``applied`` status line was written): journal ``committed``, sealed into the snapshot."""
    if path := _running_journal():
        _close(path, snap_dir, COMMITTED)


def _running_journal() -> str:
    from .rollback_rows import _APPLY

    path = str((_APPLY.get() or {}).get("journal") or "")
    return path if path and os.path.isfile(path) else ""


def shelve_committed(snap_dir: str) -> None:
    """After the scope of the apply closed: the evidence names what it left, so its journal leaves the WAL folder."""
    try:
        if path := _running_journal():
            undo_journal.shelve(path, snap_dir)
    except OSError as exc:  # the apply stands: the next settling step takes the journal
        _log.warning("journal_not_shelved", reason=public_cause(exc))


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
    fire("undo_receipt")
    if receipt_path:
        update_receipt(receipt_path, report, delta, "rolled_back")
    _close(path, snap_dir, UNDONE)  # last: until here a replay writes the receipt
    return True, message


def _journal_of(ws: str, snap_id: str) -> tuple[str, Journal, str] | None:
    """``(path, journal, why it is refused)`` of the pending journal of *snap_id*; one that is not refused comes first."""
    found = [(path, journal) for path in undo_journal.pending(ws) if (journal := undo_journal.load(path)) and journal.snap_id == snap_id]
    named = sorted(((path, journal, why_refused(ws, journal)) for path, journal in found), key=lambda row: bool(row[2]))
    return named[0] if named else None


def retry_undo(ws: str, snap_id: str) -> tuple[bool, str]:
    """``mm apply-undo <snap_id>``: retry the pending undo of a failed apply or a crashed rollback (the caller holds the apply locks)."""
    found = _journal_of(ws, snap_id)
    if found is None:
        return False, f"no pending undo for snapshot {snap_id}"
    path, journal, refused = found
    if refused:
        return False, f"{refused}; {close_hint(path)}"
    if journal.header.get("door") == "rollback" and journal.status == UNDONE:
        return True, _finish(ws, path, journal, None)  # the rollback's undo ran, its receipt or proposal did not
    if journal.status != UNDO_PENDING:
        return False, f"no pending undo for snapshot {snap_id}"
    action, actor = ("ROLLBACK", "rollback") if journal.header.get("door") == "rollback" else ("RESTORE", "apply_undo.retry")
    try:
        result = _undo(ws, journal, _snap_dir(ws, snap_id), BEST_EFFORT, action, actor)
    except UndoWindowBusy as busy:
        return False, f"the undo of {snap_id} is still pending: {busy}"
    return True, _finish(ws, path, journal, result)


APPLIED, NOT_APPLIED, UNKNOWN = "applied", "not_applied", "unknown"


def _commit_point(header: dict[str, Any], ws: str) -> tuple[str, str]:
    """The commit point, the proposal's ``Status: applied`` line: ``(applied | not_applied | unknown, why)`` (never guessed)."""
    from .block_parser import get_by_id
    from .storage.corpus_files import start_reader

    source, pid = str(header.get("source_file") or ""), str(header.get("proposal_id") or "")
    if not source or not pid:
        return UNKNOWN, "the journal names no proposal, so its commit point cannot be read"
    if not os.path.isfile(source):
        return UNKNOWN, f"the proposal source {source} is missing, so the commit point cannot be read"
    read = start_reader(ws)  # a failed encrypted start refuses here, outside the handler below
    try:
        block = get_by_id(read(source), pid)
    except (OSError, ValueError) as exc:
        return UNKNOWN, f"the proposal source {source} cannot be read ({public_cause(exc)})"
    if block is None:
        return UNKNOWN, f"proposal {pid} is not in {source}, so the commit point cannot be read"
    return (APPLIED, "") if str(block.get("Status", "")).strip() == "applied" else (NOT_APPLIED, "")


def _close_committed(ws: str, path: str, journal: Journal) -> str | None:
    """Close the journal of an apply that died after its commit point, and record what it landed: its own scope never closed."""
    from .admission import require_admission
    from .enums import IngestTier
    from .governance_gate import get_gate
    from .record_gaps import is_gap
    from .rollback_finish import receipt_applied

    full, snap_dir = _with_rows(ws, journal), _snap_dir(ws, journal.snap_id)
    records = [rec for rec in full.records.values() if not is_gap(rec.block_id)]
    ids = sorted({rec.block_id for rec in records})
    if not ids:
        receipt_applied(ws, snap_dir)
        _close(path, snap_dir, COMMITTED)
        return None
    try:
        with get_gate(ws).admit_batch(
            action="WRITE",
            batch_id=f"replay:{journal.snap_id}",
            block_ids=ids,
            content="\n".join(ids),
            tier=IngestTier.RESTAMP,
            actor="apply_undo.replay",
            target_file=_snapshot_target(ws, snap_dir),
            metadata={"door": "apply_undo.replay", "snapshot": journal.snap_id},
        ):
            for bid in ids:
                require_admission(bid)
            note_settled(ws, [(rec.where, rec.block_id, rec.wrote, rec.wrote_wid) for rec in records if rec.where])
            receipt_applied(ws, snap_dir)
            _close(path, snap_dir, COMMITTED)
    except GovernanceBypassError as exc:  # the gate refuses now: the journal stays, and the next replay records it
        return f"its commit cannot be recorded ({public_cause(exc)})"
    if os.path.isdir(snap_dir):
        undo_journal.shelve(path, snap_dir)
    return None


def _snapshot_target(ws: str, snap_dir: str) -> str:
    from .apply_engine import _snapshot_target_file

    return str(_snapshot_target_file(ws, snap_dir))


def _replay_one(ws: str, path: str, journal: Journal, notes: list[str]) -> str | None:
    """Settle one journal of a dead apply or a crashed rollback; ``None`` when settled, else why it stays pending."""
    if journal.header.get("door") == "rollback" and journal.status == UNDONE:  # crashed after its undo, before its close
        notes.append(_finish(ws, path, journal, None))
        return None
    point, why = (APPLIED, "") if journal.status == COMMITTED else _commit_point(journal.header, ws)
    if journal.status in (COMMITTED, UNDONE) or (journal.status == RUNNING and point == APPLIED):
        if journal.status == UNDONE:
            _close(path, _snap_dir(ws, journal.snap_id), UNDONE)
            return None
        return _close_committed(ws, path, journal)
    if journal.status == RUNNING and point == UNKNOWN:
        return why  # kept pending, named; settle with mm wal-resolve --keep-live after a check
    rollback = journal.header.get("door") == "rollback"
    action, actor = ("ROLLBACK", "rollback") if rollback else ("RESTORE", "apply_undo.replay")
    try:
        result = _undo(ws, journal, _snap_dir(ws, journal.snap_id), BEST_EFFORT, action, actor)
    except UndoWindowBusy as busy:
        undo_journal.set_status(path, UNDO_PENDING)
        return str(busy)
    except Exception as exc:  # one journal that cannot be undone is named and kept; it never blocks the others
        _log.error("undo_journal_failed", journal=os.path.basename(path), reason=f"{exc.__class__.__name__}: {exc}")
        if journal.status != UNDO_PENDING:
            undo_journal.set_status(path, UNDO_PENDING, reason=public_cause(exc))
        return f"the undo failed ({public_cause(exc)})"
    notes.append(_finish(ws, path, journal, result))  # names each record the undo kept
    return None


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
        if refused := why_refused(ws, journal):  # data from disk: nothing is written on its word, not even its own status
            pending.append(f"{os.path.basename(path)}: {refused}")
            continue
        why = _replay_one(ws, path, journal, notes)
        if why is None:
            settled += 1
        else:
            pending.append(f"{journal.snap_id}: {why}")
    return settled, pending
